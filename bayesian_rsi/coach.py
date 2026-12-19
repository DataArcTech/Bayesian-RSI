"""LLM coach: structured FT-Agent / Bayesian-RSI proposals from the current model M_t."""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from .data import FACTOR_SPACE, MOPEN_MECHANISMS, apply_factor, clamp_data_plan, clamp_train_plan
from .inference import generate_batch
from .utils import clip, extract_json_array_or_object, extract_json_object, seeded_rng


def _format_history(history: list[dict], max_items: int = 10) -> str:
    if not history:
        return "(no experiments yet; this is the first proposal)"
    lines = []
    for h in history[-max_items:]:
        tags = h.get("error_tags") or {}
        tag_str = ", ".join(f"{k}:{v}" for k, v in sorted(tags.items(), key=lambda kv: -kv[1])[:5])
        changes = h.get("changes") or h.get("factor_change") or {}
        lines.append(
            f"- exp#{h.get('index')} [{h.get('kind', 'full')}] change={json.dumps(changes, ensure_ascii=False)} "
            f"score={h.get('score', 0):.2f} delta={h.get('delta', 0):+.2f} "
            f"tags={{{tag_str}}} note={h.get('note', '')[:120]}"
        )
    return "\n".join(lines)


TASK_DISABLED_FACTORS = {
    "aime25": {"data.subtask_balanced", "data.require_valid_json"},
    "aime24": {"data.subtask_balanced", "data.require_valid_json"},
    "panorama_pi4pc": {"data.subtask_balanced", "data.cot_mode"},
    "panorama_par4pc": {"data.subtask_balanced", "data.cot_mode"},
    "panorama_noc4pc": {"data.subtask_balanced", "data.cot_mode"},
    "chemcotbench_mol_edit": set(),
    "chemcotbench_mol_und": set(),
    "chemcotbench_mol_opt": set(),
    "chemcotbench_reaction": set(),
    "tablebench_data_analysis": {"data.cot_mode", "data.require_valid_json"},
    "tablebench_fact_checking": {"data.cot_mode", "data.require_valid_json"},
    "tablebench_numerical_reasoning": {"data.cot_mode", "data.require_valid_json"},
    "tablebench_visualization": {"data.cot_mode", "data.require_valid_json"},
    "FinanceIQ_gen": {"data.cot_mode", "data.require_valid_json", "data.subtask_balanced"},
}


def _allowed_values(factor: str, task_name: str, base_data: dict | None = None, base_train: dict | None = None) -> list:
    # For full-data runs the baseline plan is much larger than the original
    # pilot menu; expose values around the current baseline scale.
    if factor == "data.max_samples" and base_data is not None:
        b = int(base_data.get("max_samples", 0) or 0)
        if b >= 1500:
            # FT-Dojo aligned runs cap each experiment at <= b (default upper_data_size_limit=2000).
            return sorted(set([max(128, b // 4), max(256, b // 2), b]))
    if factor == "train.num_steps" and base_train is not None:
        b = int(base_train.get("num_steps", 0) or 0)
        if b >= 60:
            return sorted(set([max(4, b // 4), max(4, b // 2), b, min(8000, b * 2)]))
    vals = list(FACTOR_SPACE[factor]["values"])
    if factor == "data.cot_mode" and task_name in ("aime25", "aime24"):
        vals = [v for v in vals if v in ("none", "raw_cot")]
    return vals


def _factor_allowed(factor: str, task_name: str) -> bool:
    if factor not in FACTOR_SPACE:
        return False
    if factor in TASK_DISABLED_FACTORS.get(task_name, set()):
        return False
    return True


def _format_factor_menu(task_name: str = "", base_data: dict | None = None, base_train: dict | None = None) -> str:
    parts = []
    for factor in FACTOR_SPACE:
        if not _factor_allowed(factor, task_name):
            continue
        parts.append(
            f"  - {factor}: allowed values = {json.dumps(_allowed_values(factor, task_name, base_data, base_train))}"
        )
    return "\n".join(parts)


def _base_context(task, summary: dict, base_data: dict, base_train: dict) -> str:
    sample_p = (summary.get("sample_prompt") or "").replace("\n", " ")[:500]
    sample_r = (summary.get("sample_response") or "").replace("\n", " ")[:200]
    return f"""Task: {task.name} (domain: {task.domain})
Scenario: {task.scenario}
Benchmark description: {task.benchmark_description}
Training dataset summary: {summary.get('raw_examples_scanned')} raw examples scanned; subtasks={json.dumps(summary.get('subtasks', {}))}
Sample prompt (truncated): {sample_p}
Sample expected response: {sample_r}

Current baseline plan (validated ranges: max_samples 16-50000, lr 1e-5..1e-3, lora_rank 2-64, num_steps 4-8000, max_seq_len 128-4096):
  data_plan  = {json.dumps(base_data, ensure_ascii=False)}
  train_plan = {json.dumps(base_train, ensure_ascii=False)}
"""


class LLMCoach:
    def __init__(self, model, tokenizer, device: str = "cuda:0"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def _gen(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.5, seed: int = 42) -> str:
        # deterministic-ish sampling seed handled at process level; use greedy if temp==0
        outs = generate_batch(
            self.model,
            self.tokenizer,
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            top_k=20,
            batch_size=1,
            device=self.device,
            verbose=False,
        )
        return outs[0] if outs else ""

    # ----------------------------------------------------------- heuristic RSI
    def propose_heuristic(
        self,
        task,
        summary: dict,
        history: list[dict],
        base_data: dict,
        base_train: dict,
        *,
        seed: int = 42,
        temperature: float = 0.6,
    ) -> dict:
        prompt = f"""You are FT-Agent, an expert in LLM data processing and fine-tuning. You will improve the model on the task below by proposing BOTH data processing changes and training configuration changes in one shot, based on observed results.

{_base_context(task, summary, base_data, base_train)}

Experiment history (scores are 0-100; delta is vs previous best):
{_format_history(history)}

Allowed adjustment keys and values:
{_format_factor_menu(task.name, base_data, base_train)}

Rules:
- Pick 1 to 4 changes that are most likely to improve the validation score.
- Use only keys from the allowed list and only values from the listed sets (floats must be copied exactly; booleans true/false).
- If history shows an approach failed, do not repeat it.
- Output your reasoning first as one short sentence, then a JSON object with this exact schema:
{{"hypothesis": "one sentence hypothesis", "reason": "brief evidence from errors/history", "changes": {{"data.<key>": value, "train.<key>": value}}}}
Return ONLY the JSON object at the end."""
        raw = self._gen(prompt, max_new_tokens=384, temperature=temperature, seed=seed)
        parsed = extract_json_object(raw) or {}
        changes = parsed.get("changes") if isinstance(parsed.get("changes"), dict) else {}
        dp, tp = deepcopy(base_data), deepcopy(base_train)
        applied = {}
        for k, v in changes.items():
            if not _factor_allowed(k, task.name):
                continue
            vv = self._coerce_menu_value(k, v, task.name, dp, tp)
            if vv is None:
                continue
            try:
                dp, tp = apply_factor(dp, tp, k, vv)
                applied[k] = vv
            except Exception:
                continue
        if not applied:
            # fallback to a deterministic heuristic change
            cand = self._fallback_changes(task.name, dp, tp, history)
            for k, v in cand.items():
                dp, tp = apply_factor(dp, tp, k, v)
                applied[k] = v
        return {
            "hypothesis": str(parsed.get("hypothesis") or "heuristic adjustment"),
            "reason": str(parsed.get("reason") or ""),
            "changes": applied,
            "data_plan": clamp_data_plan(dp, task.name),
            "train_plan": clamp_train_plan(tp, task.name),
            "raw_output": raw,
            "prompt": prompt,
        }

    # -------------------------------------------------------------- Bayesian
    def propose_suspects(
        self,
        task,
        summary: dict,
        history: list[dict],
        base_data: dict,
        base_train: dict,
        ledger_summary: dict,
        *,
        seed: int = 42,
        temperature: float = 0.5,
    ) -> dict:
        prompt = f"""You are the hypothesis-generation module of Bayesian-RSI. Diagnose the current fine-tuning bottleneck and list 3 or 4 MUTUALLY EXCLUSIVE single-factor suspects. Each suspect changes exactly ONE factor (never bundle changes).

{_base_context(task, summary, base_data, base_train)}

Experiment history:
{_format_history(history)}
Recent validation error-tag distribution (aggregate over history): {json.dumps(task_error_summary(history), ensure_ascii=False)}
Probability ledger summary (posterior success probability of each intervention category):
{json.dumps(ledger_summary, ensure_ascii=False)}

Allowed single-factor menu (factor -> allowed values):
{_format_factor_menu(task.name, base_data, base_train)}

Rules:
- Each suspect must choose one factor and one allowed value that is DIFFERENT from its current value in the baseline plan.
- Suspects must use different factors (mutually exclusive single-factor interventions).
- prior_confidence values must sum to about 1.
- Output ONLY a JSON object with this exact schema:
{{"suspects": [{{"fault_type": "short_tag e.g. format_error|missing_reasoning|subtask_imbalance|underfitting|optimization|data_coverage", "hypothesis": "one sentence", "factor": "data.<key> or train.<key>", "value": <allowed value>, "rationale": "evidence from errors/history", "prior_confidence": 0.3}}]}}"""
        raw = self._gen(prompt, max_new_tokens=512, temperature=temperature, seed=seed)
        obj = extract_json_array_or_object(raw)
        items = None
        if isinstance(obj, dict) and isinstance(obj.get("suspects"), list):
            items = obj["suspects"]
        elif isinstance(obj, list):
            items = obj
        suspects = self._validate_suspects(items or [], task.name, base_data, base_train)
        if len(suspects) < 2:
            suspects = self._fallback_suspects(task.name, base_data, base_train)
        # normalize prior confidences
        s = sum(max(1e-3, float(x.get("prior_confidence", 1.0 / len(suspects)))) for x in suspects)
        for x in suspects:
            x["prior_confidence"] = round(max(1e-3, float(x.get("prior_confidence", 1.0 / len(suspects)))) / s, 4)
        return {"suspects": suspects, "raw_output": raw, "prompt": prompt}

    def propose_mopen(
        self,
        task,
        history: list[dict],
        tried: list[str],
        base_data: dict,
        base_train: dict,
        *,
        seed: int = 42,
        temperature: float = 0.7,
    ) -> dict:
        menu = {
            k: v["description"]
            for k, v in MOPEN_MECHANISMS.items()
            if k not in tried
        }
        prompt = f"""You are the M-open mechanism designer of Bayesian-RSI. Local single-factor tuning has plateaued on task {task.name}.
Choose ONE novel mechanism from the candidate menu below that goes beyond the current single-factor search space.

Candidate mechanisms:
{json.dumps(menu, ensure_ascii=False, indent=1)}

Experiment history:
{_format_history(history)}

Baseline plan: data={json.dumps(base_data)} train={json.dumps(base_train)}

Output ONLY JSON: {{"mechanism": "<one key from candidate mechanisms>", "reason": "why this new mechanism should break the plateau"}}"""
        raw = self._gen(prompt, max_new_tokens=256, temperature=temperature, seed=seed)
        parsed = extract_json_object(raw) or {}
        mech = str(parsed.get("mechanism", "")).strip()
        if mech not in menu:
            mech = next(iter(menu), None)
        if mech is None:
            return {"mechanism": None, "reason": "no remaining mechanisms", "apply": {}, "raw_output": raw, "prompt": prompt}
        spec = MOPEN_MECHANISMS[mech]
        dp, tp = deepcopy(base_data), deepcopy(base_train)
        applied = {}
        for k, v in spec.get("apply", {}).items():
            if k.startswith("crossgen."):
                applied[k] = v
            else:
                dp, tp = apply_factor(dp, tp, k, v)
                applied[k] = v
        return {
            "mechanism": mech,
            "reason": str(parsed.get("reason") or spec["description"]),
            "apply": applied,
            "data_plan": clamp_data_plan(dp, task.name),
            "train_plan": clamp_train_plan(tp, task.name),
            "raw_output": raw,
            "prompt": prompt,
        }

    # ------------------------------------------------------------- validation
    def _coerce_menu_value(
        self,
        factor: str,
        v: Any,
        task_name: str = "",
        base_data: dict | None = None,
        base_train: dict | None = None,
    ) -> Any:
        allowed = _allowed_values(factor, task_name, base_data, base_train)
        kind = FACTOR_SPACE[factor]["kind"]
        if kind == "bool":
            v = bool(v)
            return v if v in allowed else allowed[0]
        if kind == "int":
            try:
                return int(min(allowed, key=lambda x: abs(int(x) - int(v))))
            except Exception:
                return None
        if kind == "float":
            try:
                return float(min(allowed, key=lambda x: abs(float(x) - float(v))))
            except Exception:
                return None
        # categorical
        return v if v in allowed else None

    def _validate_suspects(self, items: list, task_name: str, base_data: dict, base_train: dict) -> list[dict]:
        out = []
        used_factors = set()
        for it in items:
            if not isinstance(it, dict):
                continue
            factor = str(it.get("factor", ""))
            if not _factor_allowed(factor, task_name) or factor in used_factors:
                continue
            val = self._coerce_menu_value(factor, it.get("value"), task_name, base_data, base_train)
            if val is None:
                continue
            cur = base_data.get(factor.split(".", 1)[1]) if factor.startswith("data.") else base_train.get(factor.split(".", 1)[1])
            if cur == val:
                continue
            used_factors.add(factor)
            out.append(
                {
                    "id": f"H{len(out) + 1}",
                    "fault_type": str(it.get("fault_type", "unknown"))[:40],
                    "hypothesis": str(it.get("hypothesis", ""))[:300],
                    "factor": factor,
                    "value": val,
                    "rationale": str(it.get("rationale", ""))[:300],
                    "prior_confidence": float(it.get("prior_confidence", 0.25)),
                }
            )
            if len(out) >= 4:
                break
        return out

    def _fallback_changes(self, task_name: str, base_data: dict, base_train: dict, history: list[dict]) -> dict:
        t = task_name
        if t == "chemcotbench_mol_edit":
            opts = [
                ("data.format_contract", True),
                ("data.subtask_balanced", True),
                ("data.cot_mode", "struct_cot"),
                ("train.learning_rate", 2e-4),
            ]
        elif t in ("aime25", "aime24"):
            opts = [
                ("data.cot_mode", "raw_cot"),
                ("data.format_contract", True),
                ("train.learning_rate", 2e-4),
                ("train.num_steps", 60),
            ]
        else:
            opts = [
                ("data.format_contract", True),
                ("data.max_samples", 512),
                ("train.learning_rate", 2e-4),
                ("train.lora_rank", 16),
            ]
        # Prefer options not already in history
        used = set()
        for h in history:
            for k, v in (h.get("changes") or {}).items():
                used.add((k, json.dumps(v)))
        for f, v in opts:
            cur = base_data.get(f.split(".", 1)[1]) if f.startswith("data.") else base_train.get(f.split(".", 1)[1])
            if cur == v:
                continue
            if (f, json.dumps(v)) in used:
                continue
            return {f: v}
        return {opts[0][0]: opts[0][1]}

    def _fallback_suspects(self, task_name: str, base_data: dict, base_train: dict) -> list[dict]:
        if task_name == "chemcotbench_mol_edit":
            cands = [
                ("format_error", "data.format_contract", True, "Output format may be inconsistent with the required JSON contract."),
                ("subtask_imbalance", "data.subtask_balanced", True, "Subtask mix may be imbalanced across add/delete/sub."),
                ("missing_reasoning", "data.cot_mode", "struct_cot", "Supervising with structured chemistry reasoning may improve edits."),
                ("optimization", "train.learning_rate", 2e-4, "Optimization may be under-stepped for the LoRA adapter."),
            ]
        elif task_name in ("aime25", "aime24"):
            cands = [
                ("missing_reasoning", "data.cot_mode", "raw_cot", "DeepScaleR solutions contain reasoning traces currently unused."),
                ("format_error", "data.format_contract", True, "Final answers must be boxed consistently."),
                ("optimization", "train.learning_rate", 2e-4, "Learning rate may be too small for quick adaptation."),
                ("underfitting", "train.num_steps", 60, "More optimization steps may be needed."),
            ]
        else:
            cands = [
                ("format_error", "data.format_contract", True, "JSON answer format contract may be violated."),
                ("data_coverage", "data.max_samples", 512, "More training examples may improve coverage."),
                ("optimization", "train.learning_rate", 2e-4, "Learning rate may be suboptimal."),
                ("underfitting", "train.lora_rank", 16, "LoRA capacity may be too small."),
            ]
        out = []
        for i, (ft, f, v, why) in enumerate(cands):
            cur = base_data.get(f.split(".", 1)[1]) if f.startswith("data.") else base_train.get(f.split(".", 1)[1])
            if cur == v:
                continue
            out.append(
                {
                    "id": f"H{len(out) + 1}",
                    "fault_type": ft,
                    "hypothesis": why,
                    "factor": f,
                    "value": v,
                    "rationale": "fallback prior from task error patterns",
                    "prior_confidence": 0.25,
                }
            )
            if len(out) >= 4:
                break
        return out


def task_error_summary(history: list[dict]) -> dict:
    agg: dict[str, int] = {}
    for h in history:
        for k, v in (h.get("error_tags") or {}).items():
            agg[k] = agg.get(k, 0) + int(v)
    return agg
