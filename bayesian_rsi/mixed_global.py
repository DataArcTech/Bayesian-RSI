"""Global mixed-dataset Heuristic-RSI / Bayesian-RSI.

Search is performed on the pooled mixed dataset as a single object (global
data-processing and mixed-training recipe), not per task.  Each generation uses
4 cards in parallel to train/evaluate 4 candidate recipes from M_t:

  candidate 0: incumbent (best recipe so far)
  candidates 1..3:
      heuristic: FT-Dojo/FT-Agent style bundled global changes proposed by the LLM
      bayesian:  posterior/BED-selected single-factor global suspects + ledger updates

Each candidate is one mixed LoRA SFT trained from M_t on ~9*per_task_records
task records + anchors, and evaluated on a fixed validation subset of each of
the 9 train tasks.  The best validation candidate becomes M_{t+1} via adapter
merge.  Only the final M_G is evaluated on the full 13-task val/test splits.

Usage:
    python3 -m bayesian_rsi.mixed_global --config configs/ftdojo_global_heuristic.json
    python3 -m bayesian_rsi.mixed_global --config configs/ftdojo_global_bayesian.json
"""
from __future__ import annotations

import argparse
import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

from .bayes import HypothesisBelief, select_probe
from .crossgen import DEFAULT_CROSSGEN_TRAIN_PLAN
from .data import DEFAULT_DATA_PLAN, clamp_data_plan, clamp_train_plan
from .loop import RSIOrchestrator, load_config
from .utils import ensure_dir, extract_json_array_or_object, load_json, now_iso, save_json

MIXED_SCOPE = "__global_mixed__"

# Global search menu (single global recipe applied to the pooled mixed dataset).
MIX_MENU: dict[str, list[Any]] = {
    "data.dedup": [True, False],
    "data.cot_mode": ["none", "raw_cot", "struct_cot"],
    "data.subtask_balanced": [True, False],
    "data.format_contract": [True, False],
    "data.require_valid_json": [True, False],
    "mix.per_task_records": [128, 192, 256, 384],
    "mix.anchor_ratio": [0.05, 0.1, 0.2],
    "train.lora_rank": [8, 16, 32],
    "train.learning_rate": [3e-5, 5e-5, 8e-5, 1.5e-4, 2e-4],
    "train.num_steps": [200, 300, 400, 600],
    "train.max_seq_len": [512, 768, 1024, 1536],
}

FALLBACK_TEMPLATES: list[dict[str, Any]] = [
    {"data.format_contract": True},
    {"train.max_seq_len": 1024},
    {"data.dedup": False},
    {"train.learning_rate": 1.5e-4},
    {"train.num_steps": 600},
    {"data.cot_mode": "raw_cot"},
    {"mix.per_task_records": 256},
    {"mix.anchor_ratio": 0.2},
    {"data.subtask_balanced": True},
    {"train.lora_rank": 32},
    {"data.require_valid_json": True},
    {"train.num_steps": 200},
]


def _coerce_menu_value(key: str, value: Any) -> Any | None:
    allowed = MIX_MENU.get(key)
    if allowed is None:
        return None
    if all(isinstance(x, bool) for x in allowed):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("true", "yes", "1"):
                return True
            if v in ("false", "no", "0"):
                return False
        return None
    if all(isinstance(x, int) and not isinstance(x, bool) for x in allowed):
        try:
            iv = int(round(float(value)))
        except Exception:
            return None
        return iv if iv in allowed else None
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in allowed):
        try:
            fv = float(value)
        except Exception:
            return None
        for a in allowed:
            if abs(float(a) - fv) <= max(1e-9, abs(float(a)) * 1e-3):
                return float(a)
        return None
    if isinstance(value, str):
        s = value.strip()
        for a in allowed:
            if isinstance(a, str) and a.lower() == s.lower():
                return a
    return None


def _get_recipe_value(recipe: dict, key: str) -> Any:
    if key.startswith("data."):
        return recipe.get("data_plan", {}).get(key[5:])
    if key.startswith("mix."):
        return recipe.get("mix", {}).get(key[4:])
    if key.startswith("train."):
        return recipe.get("train_plan", {}).get(key[6:])
    return None


def _apply_changes(recipe: dict, changes: dict[str, Any]) -> dict:
    r = deepcopy(recipe)
    for key, raw_val in (changes or {}).items():
        if key not in MIX_MENU:
            continue
        val = _coerce_menu_value(key, raw_val)
        if val is None:
            continue
        if key.startswith("data."):
            r.setdefault("data_plan", {})[key[5:]] = val
        elif key.startswith("mix."):
            r.setdefault("mix", {})[key[4:]] = val
        elif key.startswith("train."):
            k = key[6:]
            r.setdefault("train_plan", {})[k] = val
            if k == "lora_rank":
                r["train_plan"]["lora_alpha"] = int(val) * 2
    r["data_plan"] = clamp_data_plan(r.get("data_plan") or {})
    r["train_plan"] = clamp_train_plan(r.get("train_plan") or {})
    # keep per-task_records <= materialized max_samples (base data plan caps at 384)
    mx = int(r.get("data_plan", {}).get("max_samples", 384))
    r.setdefault("mix", {})["per_task_records"] = int(min(int(r["mix"].get("per_task_records", 384)), mx))
    return r


def _recipe_key(recipe: dict) -> str:
    return json.dumps(
        {
            "data_plan": recipe.get("data_plan", {}),
            "mix": recipe.get("mix", {}),
            "train_plan": recipe.get("train_plan", {}),
        },
        sort_keys=True,
        ensure_ascii=False,
    )


class MixedGlobalOrchestrator(RSIOrchestrator):
    def __init__(self, cfg: dict, method: str):
        super().__init__(cfg, method)
        self.val_subset_size = int(cfg.get("mixed_val_subset_size", 32))
        self.n_candidates = int(cfg.get("mixed_num_candidates", 4))
        self.state_path = self.run_root / "state.json"
        self._proposal_lock = threading.Lock()

    # ------------------------------------------------------------- recipes
    def base_recipe(self) -> dict:
        first_dp = self.task_cfg(self.train_tasks[0]).get("data_plan", {})
        dp = {**DEFAULT_DATA_PLAN, **first_dp}
        dp["max_samples"] = 384  # pooled cap is 384/task; first 384 of materialized shuffle == baseline pool
        dp["dedup"] = bool(dp.get("dedup", True))
        dp["cot_mode"] = str(dp.get("cot_mode", "none"))
        dp["subtask_balanced"] = bool(dp.get("subtask_balanced", False))
        dp["format_contract"] = bool(dp.get("format_contract", False))
        dp["require_valid_json"] = bool(dp.get("require_valid_json", False))
        dp = clamp_data_plan(dp)
        tp = {**DEFAULT_CROSSGEN_TRAIN_PLAN, **self.cfg.get("crossgen_train_plan", {})}
        tp = clamp_train_plan(tp)
        mix = {
            "per_task_records": int(min(int(self.cfg.get("crossgen_max_task_records", 384)), int(dp.get("max_samples", 384)))),
            "anchor_ratio": float(self.budget.get("anchor_ratio", 0.1)),
            "anchor_count": int(self.budget.get("anchor_count", 64)),
        }
        return {"data_plan": dp, "mix": mix, "train_plan": tp}

    def _eval_configs(self) -> dict[str, dict]:
        out = {}
        for task_name in self.train_tasks:
            tcfg = self.task_cfg(task_name)
            ev = tcfg.get("eval_sizes", {})
            val_size = int(ev.get("eval_val_size", self.budget.get("eval_val_size", 12)))
            out[task_name] = {
                "val_size": val_size,
                "loader_kwargs": tcfg.get("eval_loader_kwargs", {}),
                "gen_overrides": {k: v for k, v in tcfg.get("gen_overrides", {}).items() if k != "timeout"},
            }
        return out

    # -------------------------------------------------------- LLM proposals
    def _menu_text(self) -> str:
        return "\n".join(f"  - {k}: allowed values = {json.dumps(v)}" for k, v in MIX_MENU.items())

    def _history_text(self, history: list[dict], max_items: int = 14) -> str:
        if not history:
            return "(no candidate trials yet; this is generation 0)"
        lines = []
        for h in history[-max_items:]:
            lines.append(
                f"- gen{h.get('gen')} cand{h.get('cand_id')} [{h.get('origin','')}] "
                f"change={json.dumps(h.get('changes', {}), ensure_ascii=False)} "
                f"val_avg={float(h.get('val_avg', 0.0)):.2f} delta_vs_incumbent={float(h.get('delta_vs_incumbent', 0.0)):+.2f} "
                f"chosen={bool(h.get('chosen', False))} hyp={str(h.get('hypothesis',''))[:100]}"
            )
        return "\n".join(lines)

    def _dataset_summary(self, recipe: dict) -> str:
        mix = recipe.get("mix", {})
        per = int(mix.get("per_task_records", 384))
        n_tasks = len(self.train_tasks)
        total = n_tasks * per
        ratio = float(mix.get("anchor_ratio", 0.1))
        n_anchor = max(int(mix.get("anchor_count", 64)), int(total * ratio / max(1e-6, 1.0 - ratio)))
        return (
            f"One pooled mixed dataset covering {n_tasks} tasks: {', '.join(self.train_tasks)}. "
            f"Each task contributes up to {per} training examples; total task records={total}, anchors≈{n_anchor}."
        )

    def propose_heuristic_mixed(self, recipe: dict, history: list[dict], last_tags: dict, gen: int) -> list[dict]:
        assert self.coach is not None
        prompt = f"""You are FT-Agent, an expert in LLM data processing and fine-tuning. You are optimizing ONE pooled mixed dataset covering 9 LLM tasks and its mixed training recipe (changes apply globally, NOT per task).

{self._dataset_summary(recipe)}

Current best global recipe:
  data_plan = {json.dumps(recipe.get('data_plan', {}), ensure_ascii=False)}
  mix = {json.dumps(recipe.get('mix', {}), ensure_ascii=False)}
  train_plan = {json.dumps(recipe.get('train_plan', {}), ensure_ascii=False)}

Candidate trial history (validation average over the 9 task subsets, 0-100; delta vs incumbent):
{self._history_text(history)}

Recent aggregate validation error tags (incumbent/last candidate):
{json.dumps(last_tags, ensure_ascii=False)}

Allowed global adjustment keys and values:
{self._menu_text()}

Rules:
- Propose exactly 3 DIFFERENT candidate recipes to try in parallel this generation.
- Each candidate bundles 1 to 4 global changes; use only keys from the allowed list and values from the listed sets.
- Changes apply to the whole pooled mixed dataset and mixed training recipe.
- Avoid repeating a previously tested recipe; prefer combinations likely to improve the 9-task validation average.
- Output ONLY a JSON object with this exact schema:
{{"candidates": [{{"hypothesis": "one sentence", "reason": "brief evidence", "changes": {{"factor": "value"}}}}, ...]}}
Return ONLY the JSON object at the end."""
        raw = self.coach._gen(prompt, max_new_tokens=768, temperature=0.6)
        parsed = extract_json_array_or_object(raw)
        items = []
        if isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list):
            items = parsed["candidates"]
        elif isinstance(parsed, list):
            items = parsed
        incumbent_key = _recipe_key(recipe)
        seen = {incumbent_key}
        out = []
        for item in items:
            if not isinstance(item, dict):
                continue
            changes = item.get("changes") if isinstance(item.get("changes"), dict) else {}
            clean = {}
            for k, v in changes.items():
                if k not in MIX_MENU:
                    continue
                vv = _coerce_menu_value(k, v)
                if vv is None:
                    continue
                if _get_recipe_value(recipe, k) == vv:
                    continue
                clean[k] = vv
            if not clean:
                continue
            cand_recipe = _apply_changes(recipe, clean)
            key = _recipe_key(cand_recipe)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "changes": clean,
                    "recipe": cand_recipe,
                    "hypothesis": str(item.get("hypothesis") or ""),
                    "reason": str(item.get("reason") or ""),
                    "origin": "heuristic_llm",
                }
            )
            if len(out) >= self.n_candidates - 1:
                break
        # deterministic fallback fill if LLM output is missing/duplicated
        for tpl in FALLBACK_TEMPLATES:
            if len(out) >= self.n_candidates - 1:
                break
            clean = {}
            for k, v in tpl.items():
                vv = _coerce_menu_value(k, v)
                if vv is not None and _get_recipe_value(recipe, k) != vv:
                    clean[k] = vv
            if not clean:
                continue
            cand_recipe = _apply_changes(recipe, clean)
            key = _recipe_key(cand_recipe)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "changes": clean,
                    "recipe": cand_recipe,
                    "hypothesis": "deterministic fallback recipe perturbation",
                    "reason": "LLM did not return enough valid distinct candidates",
                    "origin": "fallback",
                }
            )
        if len(out) < self.n_candidates - 1:
            raise RuntimeError("failed to construct enough heuristic candidates")
        save_json({"prompt": prompt, "raw_output": raw, "candidates": out}, self.run_root / f"gen{gen}" / "heuristic_proposals.json")
        return out

    def propose_bayesian_mixed(self, recipe: dict, history: list[dict], last_tags: dict, gen: int) -> tuple[list[dict], dict]:
        assert self.coach is not None
        ledger_summary = self.ledger.summary(task=MIXED_SCOPE)
        prompt = f"""You are the hypothesis-generation module of Bayesian-RSI. Diagnose the current bottleneck of ONE pooled mixed dataset covering 9 LLM tasks and list 4 MUTUALLY EXCLUSIVE single-factor global suspects. Each suspect changes exactly ONE factor of the global mixed-data/training recipe (never bundle changes, never per-task changes).

{self._dataset_summary(recipe)}

Current best global recipe:
  data_plan = {json.dumps(recipe.get('data_plan', {}), ensure_ascii=False)}
  mix = {json.dumps(recipe.get('mix', {}), ensure_ascii=False)}
  train_plan = {json.dumps(recipe.get('train_plan', {}), ensure_ascii=False)}

Candidate trial history (validation average over the 9 task subsets, 0-100; delta vs incumbent):
{self._history_text(history)}

Recent aggregate validation error tags:
{json.dumps(last_tags, ensure_ascii=False)}

Probability ledger summary (Beta/Normal posterior over global factor interventions):
{json.dumps(ledger_summary, ensure_ascii=False)}

Allowed global single-factor menu (factor -> allowed values):
{self._menu_text()}

Rules:
- Each suspect chooses ONE factor and ONE allowed value that is DIFFERENT from the current recipe's value.
- Suspects must use different factors (mutually exclusive single-factor interventions).
- prior_confidence values must sum to about 1.
- Output ONLY JSON object with this exact schema:
{{"suspects": [{{"fault_type": "short_tag", "hypothesis": "one sentence", "factor": "data.<key>|mix.<key>|train.<key>", "value": <allowed value>, "rationale": "evidence from history/errors/ledger", "prior_confidence": 0.25}}, ...]}}
Return ONLY the JSON object at the end."""
        raw = self.coach._gen(prompt, max_new_tokens=768, temperature=0.5)
        parsed = extract_json_array_or_object(raw)
        items = []
        if isinstance(parsed, dict) and isinstance(parsed.get("suspects"), list):
            items = parsed["suspects"]
        elif isinstance(parsed, list):
            items = parsed
        suspects = []
        used_factors = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            factor = str(item.get("factor") or "")
            if factor not in MIX_MENU or factor in used_factors:
                continue
            val = _coerce_menu_value(factor, item.get("value"))
            if val is None or _get_recipe_value(recipe, factor) == val:
                continue
            try:
                prior = max(1e-3, float(item.get("prior_confidence", 0.25)))
            except Exception:
                prior = 0.25
            cleaned = dict(item)
            cleaned["factor"] = factor
            cleaned["value"] = val
            cleaned["prior_confidence"] = prior
            suspects.append(cleaned)
            used_factors.add(factor)
            if len(suspects) >= 4:
                break
        # fallback fill for missing suspects
        for tpl in FALLBACK_TEMPLATES:
            if len(suspects) >= 4:
                break
            for factor, raw_val in tpl.items():
                if factor in used_factors or factor not in MIX_MENU:
                    continue
                val = _coerce_menu_value(factor, raw_val)
                if val is None or _get_recipe_value(recipe, factor) == val:
                    continue
                suspects.append(
                    {
                        "fault_type": "fallback",
                        "hypothesis": "deterministic fallback suspect",
                        "factor": factor,
                        "value": val,
                        "rationale": "LLM returned too few valid distinct suspects",
                        "prior_confidence": 0.25,
                    }
                )
                used_factors.add(factor)
                break
        if len(suspects) < 3:
            raise RuntimeError("failed to construct enough Bayesian suspects")
        s = sum(max(1e-3, float(x.get("prior_confidence", 0.25))) for x in suspects)
        for x in suspects:
            x["prior_confidence"] = round(max(1e-3, float(x.get("prior_confidence", 0.25))) / s, 4)
        belief = HypothesisBelief(suspects, self.ledger, task=MIXED_SCOPE)
        # Select top 3 distinct suspects via the BED/utility selector.
        chosen = []
        probed: set[int] = set()
        for _ in range(min(3, len(suspects))):
            idx, info = select_probe(belief, self.ledger, MIXED_SCOPE, probed_indices=probed)
            if idx in probed:
                break
            probed.add(idx)
            sus = deepcopy(suspects[idx])
            sus["posterior"] = round(float(belief.probs[idx]), 4)
            sus["bed_info"] = info
            chosen.append(sus)
        # Fill from remaining suspects if selector returned fewer (should not happen)
        if len(chosen) < 3:
            for idx, sus in enumerate(suspects):
                if idx in probed:
                    continue
                s2 = deepcopy(sus)
                s2["posterior"] = round(float(belief.probs[idx]), 4)
                s2["bed_info"] = {}
                chosen.append(s2)
                probed.add(idx)
                if len(chosen) >= 3:
                    break
        out = []
        for sus in chosen:
            changes = {sus["factor"]: sus["value"]}
            out.append(
                {
                    "changes": changes,
                    "recipe": _apply_changes(recipe, changes),
                    "hypothesis": str(sus.get("hypothesis", "")),
                    "reason": str(sus.get("rationale", "")),
                    "origin": "bayesian_suspect",
                    "suspect": sus,
                }
            )
        meta = {
            "suspects": suspects,
            "posterior": {str(i): round(float(p), 4) for i, p in enumerate(belief.probs)},
            "selected": chosen,
            "prompt": prompt,
            "raw_output": raw,
        }
        save_json(meta, self.run_root / f"gen{gen}" / "bayesian_proposals.json")
        return out, meta

    # ---------------------------------------------------------- candidates
    def _run_candidate_job(self, gen: int, model_path: str, cand: dict) -> dict:
        cand_id = cand["cand_id"]
        out_dir = ensure_dir(self.run_root / f"gen{gen}" / "candidates" / f"cand{cand_id}")
        recipe = cand["recipe"]
        spec = {
            "mode": "candidate",
            "output_dir": str(out_dir),
            "gen": gen,
            "cand_id": cand_id,
            "origin": cand.get("origin", ""),
            "changes": cand.get("changes", {}),
            "hypothesis": cand.get("hypothesis", ""),
            "base_model": model_path,
            "data_root": self.data_root,
            "train_tasks": self.train_tasks,
            "recipe": recipe,
            "eval_configs": self._eval_configs(),
            "val_subset_size": self.val_subset_size,
            "eval_seed": self.seed,
            "train_seed": self.seed + 1000 * (gen + 1),
            "anchor_count": int(recipe.get("mix", {}).get("anchor_count", 64)),
            "anchor_ratio": float(recipe.get("mix", {}).get("anchor_ratio", 0.1)),
            "max_task_records_per_task": int(recipe.get("mix", {}).get("per_task_records", 384)),
            "max_total_records": int(self.cfg.get("crossgen_max_total_records", 4000)),
            "seed": self.seed,
            "prompt_max_chars": int(self.cfg.get("crossgen_prompt_max_chars", 6000)),
            "device": "cuda:0",
        }
        return self.run_job("bayesian_rsi.mixed_candidate", spec, out_dir, result_key="candidate_result.json")

    def _merge_winner(self, gen: int, model_path: str, winner: dict) -> dict:
        merge_dir = ensure_dir(self.run_root / f"gen{gen}" / "merge")
        spec = {
            "mode": "merge",
            "output_dir": str(merge_dir),
            "base_model": model_path,
            "adapter_path": winner["adapter_path"],
            "model_output_dir": str(self.run_root / "models" / f"M{gen + 1}"),
            "device": "cuda:0",
        }
        return self.run_job("bayesian_rsi.mixed_candidate", spec, merge_dir, result_key="merge_result.json")

    def _run_generation(self, gen: int, model_path: str, state: dict) -> dict:
        print(f"\n===== [{self.method}] mixed-global generation {gen} model=M{gen} =====", flush=True)
        ensure_dir(self.run_root / f"gen{gen}")
        self.load_coach(model_path, f"M{gen}")
        recipe = deepcopy(state["best_recipe"])
        candidates = [
            {
                "cand_id": 0,
                "changes": {},
                "recipe": recipe,
                "hypothesis": "incumbent best global recipe",
                "reason": "safe incumbent candidate",
                "origin": "incumbent",
            }
        ]
        history = state.get("candidate_history", [])
        last_tags = state.get("last_error_tags", {})
        bayes_meta = None
        if self.method == "heuristic":
            proposals = self.propose_heuristic_mixed(recipe, history, last_tags, gen)
            for i, p in enumerate(proposals[: self.n_candidates - 1], start=1):
                c = dict(p)
                c["cand_id"] = i
                candidates.append(c)
        else:
            proposals, bayes_meta = self.propose_bayesian_mixed(recipe, history, last_tags, gen)
            for i, p in enumerate(proposals[: self.n_candidates - 1], start=1):
                c = dict(p)
                c["cand_id"] = i
                candidates.append(c)
        print(
            f"[{self.method}][gen{gen}] candidates: "
            + "; ".join(
                f"cand{c['cand_id']} {c['origin']} {json.dumps(c.get('changes', {}), ensure_ascii=False)}"
                for c in candidates
            ),
            flush=True,
        )
        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=len(candidates)) as ex:
            futs = [ex.submit(self._run_candidate_job, gen, model_path, c) for c in candidates]
            for c, fut in zip(candidates, futs):
                try:
                    res = fut.result()
                    res["cand_id"] = c["cand_id"]
                    res["origin"] = c["origin"]
                    res["changes"] = c.get("changes", {})
                    res["hypothesis"] = c.get("hypothesis", "")
                    results.append(res)
                except Exception as e:
                    print(f"[{self.method}][gen{gen}] candidate {c['cand_id']} FAILED: {e}\n{traceback.format_exc()}", flush=True)
                    results.append(
                        {
                            "cand_id": c["cand_id"],
                            "origin": c["origin"],
                            "changes": c.get("changes", {}),
                            "hypothesis": c.get("hypothesis", ""),
                            "error": str(e),
                            "val_avg": float("-inf"),
                        }
                    )
        ok = [r for r in results if "error" not in r and r.get("val_avg") is not None]
        if not ok:
            raise RuntimeError(f"[{self.method}][gen{gen}] all candidate jobs failed")
        winner = max(ok, key=lambda r: (float(r["val_avg"]), -int(r["cand_id"])))
        incumbent_res = next((r for r in results if int(r["cand_id"]) == 0 and "error" not in r), None)
        inc_score = float(incumbent_res["val_avg"]) if incumbent_res else float(winner["val_avg"])

        # Update Bayesian ledger from observed single-factor outcomes (vs incumbent).
        if self.method == "bayesian":
            for r in results:
                if int(r.get("cand_id", 0)) == 0 or "error" in r:
                    continue
                changes = r.get("changes") or {}
                if len(changes) != 1:
                    continue
                factor, val = next(iter(changes.items()))
                delta = float(r["val_avg"]) - inc_score
                improved = delta > 1e-6
                self.ledger.update(
                    factor,
                    MIXED_SCOPE,
                    improved=improved,
                    delta=delta,
                    source="mixed_candidate",
                    meta={"value": str(val), "gen": gen},
                )
            self.ledger.save(str(self.ledger_path))
            print(f"[{self.method}][gen{gen}] ledger summary: {json.dumps(self.ledger.summary(task=MIXED_SCOPE), ensure_ascii=False)}", flush=True)

        # Merge winning candidate adapter into M_{gen+1}.
        print(
            f"[{self.method}][gen{gen}] winner cand{winner['cand_id']} ({winner['origin']}) "
            f"val_avg={float(winner['val_avg']):.2f} changes={json.dumps(winner.get('changes', {}), ensure_ascii=False)}",
            flush=True,
        )
        merge_res = self._merge_winner(gen, model_path, winner)
        next_model = merge_res["next_model"]
        gen_summary = {
            "gen": gen,
            "model_tag": f"M{gen}",
            "model_path": model_path,
            "candidates": results,
            "winner": {
                "cand_id": winner["cand_id"],
                "origin": winner["origin"],
                "changes": winner.get("changes", {}),
                "hypothesis": winner.get("hypothesis", ""),
                "val_avg": winner["val_avg"],
                "recipe": winner.get("recipe"),
                "adapter_path": winner.get("adapter_path"),
            },
            "incumbent_val_avg": inc_score,
            "merge": merge_res,
            "bayesian_meta": {
                k: v for k, v in (bayes_meta or {}).items() if k not in ("prompt", "raw_output", "suspects", "selected")
            },
        }
        gen_dir = ensure_dir(self.run_root / f"gen{gen}")
        save_json(gen_summary, gen_dir / "gen_summary.json")
        save_json(results, gen_dir / "candidates_results.json")

        # Append history for next generation and persist state.
        for r in results:
            if "error" in r:
                continue
            state.setdefault("candidate_history", []).append(
                {
                    "gen": gen,
                    "cand_id": r["cand_id"],
                    "origin": r["origin"],
                    "changes": r.get("changes", {}),
                    "hypothesis": r.get("hypothesis", ""),
                    "val_avg": float(r["val_avg"]),
                    "delta_vs_incumbent": float(r["val_avg"]) - inc_score,
                    "chosen": int(r["cand_id"]) == int(winner["cand_id"]),
                    "error_tags": r.get("error_tags", {}),
                }
            )
        state["last_error_tags"] = winner.get("error_tags", {}) or {}
        state["best_recipe"] = winner.get("recipe") or recipe
        if bayes_meta is not None:
            state.setdefault("bayesian_history", []).append(
                {"gen": gen, "posterior": bayes_meta.get("posterior", {})}
            )
        state["generations"] = state.get("generations", []) + [gen_summary]
        state["model_paths"] = state.get("model_paths", [self.base_model])
        if next_model not in state["model_paths"]:
            state["model_paths"].append(next_model)
        save_json(state, self.state_path)
        print(
            f"[{self.method}][gen{gen}] candidate val_avg: "
            + ", ".join(
                f"cand{r['cand_id']}={float(r['val_avg']):.2f}" if "error" not in r else f"cand{r['cand_id']}=ERR"
                for r in sorted(results, key=lambda x: int(x["cand_id"]))
            )
            + f" | winner=cand{winner['cand_id']} -> {next_model}",
            flush=True,
        )
        return gen_summary

    # ---------------------------------------------------------------- run
    def _unload_coach(self) -> None:
        if self.coach is None:
            return
        self.coach = None
        self.coach_model_tag = None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    def run(self) -> dict:  # type: ignore[override]
        ensure_dir(self.run_root)
        n_gens = int(self.generations)
        start_gen = int(self.cfg.get("resume_from_gen", 0) or 0)
        if start_gen > 0:
            if start_gen >= n_gens:
                raise ValueError(f"resume_from_gen={start_gen} must be < generations={n_gens}")
            state = load_json(self.state_path)
            if not isinstance(state, dict):
                raise FileNotFoundError(f"resume_from_gen={start_gen}: missing state {self.state_path}")
            for i in range(1, start_gen + 1):
                p = self.run_root / "models" / f"M{i}"
                if not p.exists():
                    raise FileNotFoundError(f"resume_from_gen={start_gen}: missing model {p}")
            print(f"[{self.method}] resuming mixed-global search at generation {start_gen}", flush=True)
        else:
            state = {
                "method": self.method,
                "started": now_iso(),
                "best_recipe": self.base_recipe(),
                "candidate_history": [],
                "generations": [],
                "model_paths": [self.base_model],
            }
            save_json(state, self.state_path)
        # trim incomplete future generations on resume
        state["generations"] = [g for g in state.get("generations", []) if int(g.get("gen", -1)) < start_gen]
        state["candidate_history"] = [h for h in state.get("candidate_history", []) if int(h.get("gen", -1)) < start_gen]

        for t in range(start_gen, n_gens):
            model_path = self.base_model if t == 0 else str(self.run_root / "models" / f"M{t}")
            if not Path(model_path).exists():
                raise FileNotFoundError(f"missing model for generation {t}: {model_path}")
            self._run_generation(t, model_path, state)

        final_t = n_gens
        final_tag = f"M{final_t}"
        final_model = str(self.run_root / "models" / final_tag)
        if not Path(final_model).exists():
            raise FileNotFoundError(f"missing final model {final_model}")
        self._unload_coach()
        print(f"[{self.method}] final full eval {final_tag} ({final_model}) on all val/test splits ...", flush=True)
        eval_summary = self.eval_model_stage(final_model, final_tag, final_t, include_probe=False)
        final_summary = {
            "gen": final_t,
            "model_tag": final_tag,
            "model_path": final_model,
            "eval": eval_summary,
            "final_eval_only": True,
        }
        save_json(final_summary, self.run_root / f"gen{final_t}" / "gen_summary.json")
        log = {
            "method": self.method,
            "run_name": self.cfg.get("run_name"),
            "backbone": "direct_mixed_baseline",
            "search_scope": "global_pooled_mixed_dataset",
            "started": state.get("started", now_iso()),
            "finished": now_iso(),
            "generations": state.get("generations", []) + [final_summary],
            "model_paths": [self.base_model] + [str(self.run_root / "models" / f"M{i}") for i in range(1, final_t + 1)],
        }
        save_json(log, self.run_root / "run_summary.json")
        self._write_mixed_report(log)
        print(f"[{self.method}] done; report written to {self.run_root / 'REPORT.md'}", flush=True)
        return log

    def _write_mixed_report(self, log: dict) -> None:
        lines = [
            f"# {self.cfg.get('run_name')} - {self.method} (global mixed-dataset search)",
            "",
            f"Generated: {now_iso()}",
            f"Finished: {log.get('finished')}",
            "",
            "Search scope: ONE pooled mixed dataset (global recipe), NOT per-task search.",
            "",
            "## Generations",
            "",
            "| gen | incumbent val | cand0 | cand1 | cand2 | cand3 | winner | winner changes |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for gs in log.get("generations", []):
            if gs.get("final_eval_only"):
                continue
            res = gs.get("candidates", [])
            vals = {}
            for r in res:
                vals[int(r.get("cand_id", 0))] = "ERR" if "error" in r else f"{float(r.get('val_avg', 0.0)):.2f}"
            win = gs.get("winner", {})
            lines.append(
                f"| {gs.get('gen')} | {float(gs.get('incumbent_val_avg', 0.0)):.2f} | "
                f"{vals.get(0, '-')} | {vals.get(1, '-')} | {vals.get(2, '-')} | {vals.get(3, '-')} | "
                f"cand{win.get('cand_id')} ({win.get('origin')}) | {json.dumps(win.get('changes', {}), ensure_ascii=False)} |"
            )
        final_gs = next((g for g in log.get("generations", []) if g.get("final_eval_only")), None)
        if final_gs is not None:
            ev = final_gs.get("eval", {}).get("evals", {})
            items = []
            for task in self.train_tasks + self.blind_tasks:
                val = next((v for k, v in ev.items() if k.startswith(f"{task}|validation|")), {})
                test = next((v for k, v in ev.items() if k.startswith(f"{task}|test|")), {})
                items.append(f"| {task} | {val.get('score', float('nan')):.2f} | {test.get('score', float('nan')):.2f} |")
            tv = [next((v for k, v in ev.items() if k.startswith(f"{t}|validation|")), {}).get("score", 0.0) for t in self.train_tasks]
            tt = [next((v for k, v in ev.items() if k.startswith(f"{t}|test|")), {}).get("score", 0.0) for t in self.train_tasks]
            bv = [next((v for k, v in ev.items() if k.startswith(f"{t}|validation|")), {}).get("score", 0.0) for t in self.blind_tasks]
            bt = [next((v for k, v in ev.items() if k.startswith(f"{t}|test|")), {}).get("score", 0.0) for t in self.blind_tasks]
            lines += [
                "",
                f"## Final M{final_gs.get('gen')} evaluation (val/test)",
                "",
                "| Task | val | test |",
                "|---|---:|---:|",
                *items,
                "",
                "| Aggregate | val | test |",
                "|---|---:|---:|",
                f"| 9 train tasks | {sum(tv)/len(tv):.2f} | {sum(tt)/len(tt):.2f} |",
                f"| 4 blind tasks | {sum(bv)/len(bv):.2f} | {sum(bt)/len(bt):.2f} |",
                f"| 13 tasks | {sum(tv+bv)/13:.2f} | {sum(tt+bt)/13:.2f} |",
            ]
        (self.run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default=None, help="heuristic | bayesian (overrides config)")
    ap.add_argument("--resume-from-gen", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.resume_from_gen is not None:
        cfg["resume_from_gen"] = int(args.resume_from_gen)
    methods = [args.method] if args.method else cfg.get("methods", ["heuristic"])
    for method in methods:
        if method not in ("heuristic", "bayesian"):
            raise SystemExit(f"mixed_global supports heuristic/bayesian, got {method!r}")
        orch = MixedGlobalOrchestrator(cfg, method)
        orch.run()


if __name__ == "__main__":
    main()
