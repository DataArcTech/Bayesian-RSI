"""Data-plan / train-plan definitions and materialization for FT-Dojo tasks."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .tasks import TrainExample, get_task
from .utils import clip, ensure_dir, seeded_rng, write_jsonl

DEFAULT_DATA_PLAN: dict[str, Any] = {
    "max_samples": 384,
    "min_prompt_chars": 0,
    "max_prompt_chars": 200000,
    "dedup": True,
    "cot_mode": "none",          # none | raw_cot | struct_cot
    "subtask_balanced": False,
    "format_contract": False,
    "require_valid_json": False,
    "pool_limit": 256,
    "seed": 42,
}

DEFAULT_TRAIN_PLAN: dict[str, Any] = {
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "learning_rate": 1e-4,
    "num_steps": 36,
    "batch_size": 2,
    "grad_accum": 4,
    "max_seq_len": 512,
    "warmup_ratio": 0.05,
    "weight_decay": 0.0,
    "grad_clip": 1.0,
}

PROBE_TRAIN_OVERRIDES: dict[str, Any] = {
    "lora_rank": 8,
    "lora_alpha": 16,
    "num_steps": 10,
    "batch_size": 2,
    "grad_accum": 2,
    "max_seq_len": 384,
}

PROBE_DATA_OVERRIDES: dict[str, Any] = {
    "max_samples": 64,
}

# Single-factor hypothesis menu used by the Bayesian outer loop.
FACTOR_SPACE: dict[str, dict[str, Any]] = {
    "data.max_samples": {"values": [128, 256, 512, 1024], "kind": "int"},
    "data.cot_mode": {"values": ["none", "raw_cot", "struct_cot"], "kind": "cat"},
    "data.dedup": {"values": [True, False], "kind": "bool"},
    "data.subtask_balanced": {"values": [True], "kind": "bool"},
    "data.format_contract": {"values": [True], "kind": "bool"},
    "data.require_valid_json": {"values": [True], "kind": "bool"},
    "train.lora_rank": {"values": [4, 8, 16, 32], "kind": "int"},
    "train.learning_rate": {"values": [3e-5, 5e-5, 1e-4, 2e-4], "kind": "float"},
    "train.num_steps": {"values": [20, 36, 60, 90], "kind": "int"},
    "train.max_seq_len": {"values": [384, 512, 768, 1024], "kind": "int"},
}

# Mechanism menu for M-open (novel outside-current-space proposals)
MOPEN_MECHANISMS: dict[str, dict[str, Any]] = {
    "cot_plus_contract": {
        "description": "Add chain-of-thought supervision AND an explicit output-format contract.",
        "apply": {"data.cot_mode": "raw_cot", "data.format_contract": True},
    },
    "clean_json_plus_balanced": {
        "description": "Keep only valid JSON target responses and balance subtasks evenly.",
        "apply": {"data.require_valid_json": True, "data.subtask_balanced": True},
    },
    "contract_plus_clean_json": {
        "description": "Enforce an explicit output contract AND filter to strictly valid JSON targets.",
        "apply": {"data.format_contract": True, "data.require_valid_json": True},
    },
}


def apply_factor(data_plan: dict, train_plan: dict, factor: str, value: Any) -> tuple[dict, dict]:
    """Return copies of the plans with exactly one factor changed."""
    dp, tp = deepcopy(data_plan), deepcopy(train_plan)
    if factor.startswith("data."):
        key = factor.split(".", 1)[1]
        if key not in dp:
            raise KeyError(f"Unknown data factor {factor}")
        dp[key] = value
    elif factor.startswith("train."):
        key = factor.split(".", 1)[1]
        if key not in tp:
            raise KeyError(f"Unknown train factor {factor}")
        tp[key] = value
    else:
        raise KeyError(f"Unknown factor namespace: {factor}")
    return dp, tp


def clamp_data_plan(dp: dict, task_name: str | None = None) -> dict:
    dp = deepcopy(DEFAULT_DATA_PLAN) | deepcopy(dp)
    dp["max_samples"] = int(clip(int(dp["max_samples"]), 16, 50000))
    dp["min_prompt_chars"] = int(max(0, dp["min_prompt_chars"]))
    dp["max_prompt_chars"] = int(max(200, dp["max_prompt_chars"]))
    if dp["cot_mode"] not in ("none", "raw_cot", "struct_cot"):
        dp["cot_mode"] = "none"
    dp["seed"] = int(dp["seed"])
    dp["pool_limit"] = int(clip(int(dp.get("pool_limit", 256)), 16, 50000))
    for k in ("dedup", "subtask_balanced", "format_contract", "require_valid_json"):
        dp[k] = bool(dp.get(k, False))
    return dp


def clamp_train_plan(tp: dict, task_name: str | None = None) -> dict:
    tp = deepcopy(DEFAULT_TRAIN_PLAN) | deepcopy(tp)
    tp["lora_rank"] = int(clip(int(tp["lora_rank"]), 2, 64))
    tp["lora_alpha"] = int(clip(int(tp.get("lora_alpha", tp["lora_rank"] * 2)), 2, 128))
    tp["learning_rate"] = float(clip(float(tp["learning_rate"]), 1e-5, 1e-3))
    tp["num_steps"] = int(clip(int(tp["num_steps"]), 4, 8000))
    tp["batch_size"] = int(clip(int(tp["batch_size"]), 1, 16))
    tp["grad_accum"] = int(clip(int(tp["grad_accum"]), 1, 64))
    tp["max_seq_len"] = int(clip(int(tp["max_seq_len"]), 128, 4096))
    tp["lora_dropout"] = float(clip(float(tp.get("lora_dropout", 0.05)), 0.0, 0.5))
    tp["warmup_ratio"] = float(clip(float(tp.get("warmup_ratio", 0.05)), 0.0, 0.5))
    tp["weight_decay"] = float(max(0.0, tp.get("weight_decay", 0.0)))
    tp["grad_clip"] = float(max(0.0, tp.get("grad_clip", 1.0)))
    return tp


def _valid_json_text(s: str) -> bool:
    try:
        json.loads(s.strip())
        return True
    except Exception:
        return False


def materialize_training_examples(
    task_name: str,
    data_root: str | Path,
    data_plan: dict | None = None,
    *,
    pool_limit: int | None = None,
) -> list[dict]:
    """Load raw task data and apply a DataPlan, returning prompt/response pairs."""
    task = get_task(task_name)
    plan = clamp_data_plan(data_plan or {}, task.name)
    loader_kwargs: dict[str, Any] = {}
    if task.name.startswith("panorama_") or task.name == "pi4pc":
        loader_kwargs["max_prompt_chars"] = plan["max_prompt_chars"]
        loader_kwargs["pool_limit"] = pool_limit or plan["pool_limit"]
    else:
        loader_kwargs["max_prompt_chars"] = plan["max_prompt_chars"]

    raw: list[TrainExample] = task.load_train_examples(str(data_root), **loader_kwargs)

    # Filter stage
    filtered: list[TrainExample] = []
    for ex in raw:
        if not ex.prompt or not ex.response:
            continue
        if len(ex.prompt) < plan["min_prompt_chars"] or len(ex.prompt) > plan["max_prompt_chars"]:
            continue
        if plan["require_valid_json"] and (task.name.startswith("chemcotbench_") or task.name.startswith("panorama_")):
            if not _valid_json_text(ex.meta.get("struct_cot") or ex.response):
                continue
        filtered.append(ex)

    # Dedup
    if plan["dedup"]:
        seen = set()
        deduped = []
        for ex in filtered:
            key = ex.prompt.strip()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(ex)
        filtered = deduped

    # Subtask balancing
    if plan["subtask_balanced"]:
        groups: dict[str, list[TrainExample]] = {}
        for ex in filtered:
            groups.setdefault(ex.subtask or "default", []).append(ex)
        if len(groups) > 1:
            per = max(1, plan["max_samples"] // len(groups))
            balanced: list[TrainExample] = []
            for g in sorted(groups):
                arr = groups[g]
                rng = seeded_rng("balance", task.name, g, plan["seed"])
                idx = list(range(len(arr)))
                rng.shuffle(idx)
                balanced.extend(arr[i] for i in idx[:per])
            filtered = balanced

    # Deterministic permutation independent of max_samples (nested sampling)
    rng = seeded_rng("sample", task.name, plan["seed"])
    idx = list(range(len(filtered)))
    rng.shuffle(idx)
    selected = [filtered[i] for i in idx[: plan["max_samples"]]]

    out: list[dict] = []
    for ex in selected:
        prompt = ex.prompt
        response = ex.response
        cot_mode = plan["cot_mode"]
        if cot_mode == "raw_cot":
            if ex.cot.strip():
                if task.name.startswith("chemcotbench_") or task.name.startswith("panorama_"):
                    response = ex.cot.strip() + "\n\n" + ex.response
                else:
                    response = ex.cot.strip() + "\n\nFinal answer: " + ex.response
        elif cot_mode == "struct_cot":
            sc = str(ex.meta.get("struct_cot") or "").strip()
            if sc:
                try:
                    json.loads(sc)
                    response = sc
                except Exception:
                    response = ex.response
        if plan["format_contract"]:
            prompt = prompt.rstrip() + "\n\nOutput requirement: " + task.answer_instruction
        out.append(
            {
                "id": ex.id,
                "prompt": prompt,
                "response": response,
                "subtask": ex.subtask,
            }
        )
    return out


def to_chat_records(examples: list[dict], *, source: str = "", group: str = "") -> list[dict]:
    records = []
    for ex in examples:
        records.append(
            {
                "id": ex.get("id", ""),
                "source": source or ex.get("source", ""),
                "group": group or ex.get("group", ""),
                "messages": [
                    {"role": "user", "content": ex["prompt"]},
                    {"role": "assistant", "content": ex["response"]},
                ],
            }
        )
    return records


def write_task_train_jsonl(
    task_name: str,
    data_root: str | Path,
    data_plan: dict,
    out_path: str | Path,
    *,
    pool_limit: int | None = None,
) -> dict:
    examples = materialize_training_examples(task_name, data_root, data_plan, pool_limit=pool_limit)
    records = to_chat_records(examples, source=task_name, group="task_data")
    write_jsonl(records, out_path)
    stats = {
        "task": task_name,
        "n_examples": len(examples),
        "avg_prompt_chars": sum(len(e["prompt"]) for e in examples) / max(1, len(examples)),
        "avg_response_chars": sum(len(e["response"]) for e in examples) / max(1, len(examples)),
        "subtasks": {},
    }
    for ex in examples:
        st = ex.get("subtask") or "default"
        stats["subtasks"][st] = stats["subtasks"].get(st, 0) + 1
    return stats


_ANCHOR_CACHE: dict[tuple, list[dict]] = {}


def load_anchor_examples(data_root: str | Path, n: int = 128, seed: int = 42) -> list[dict]:
    key = (str(data_root), n, seed)
    if key in _ANCHOR_CACHE:
        return _ANCHOR_CACHE[key]
    path = Path(data_root) / "alpaca_cleaned" / "alpaca_data_cleaned.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rng = seeded_rng("anchor", seed)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    out = []
    for i in idx[:n]:
        item = data[i]
        prompt = str(item.get("instruction", "")).strip()
        inp = str(item.get("input", "")).strip()
        if inp:
            prompt += "\n\n" + inp
        resp = str(item.get("output", "")).strip()
        if not prompt or not resp:
            continue
        out.append({"id": f"anchor-{i}", "prompt": prompt, "response": resp, "subtask": "anchor"})
    _ANCHOR_CACHE[key] = out
    return out


def dataset_summary(task_name: str, data_root: str | Path, **kwargs) -> dict:
    """Small raw-data descriptor injected into the coach prompt."""
    task = get_task(task_name)
    if task.name.startswith("chemcotbench_"):
        raw = task.load_train_examples(str(data_root))
    elif task.name.startswith("panorama_"):
        raw = task.load_train_examples(
            str(data_root),
            max_prompt_chars=int(kwargs.get("max_prompt_chars", 24000)),
            pool_limit=int(kwargs.get("pool_limit", 32)),
        )
    elif task.name == "FinanceIQ_gen":
        raw = task.load_train_examples(
            str(data_root), max_prompt_chars=int(kwargs.get("max_prompt_chars", 8000))
        )
        raw = raw[:2000]
    else:
        raw = task.load_train_examples(
            str(data_root), max_prompt_chars=int(kwargs.get("max_prompt_chars", 8000))
        )
        raw = raw[:2000]
    n = len(raw)
    subtasks: dict[str, int] = {}
    for ex in raw:
        subtasks[ex.subtask or "default"] = subtasks.get(ex.subtask or "default", 0) + 1
    return {
        "task": task.name,
        "raw_examples_scanned": n,
        "subtasks": subtasks,
        "sample_prompt": raw[0].prompt[:1500] if raw else "",
        "sample_response": raw[0].response[:500] if raw else "",
    }
