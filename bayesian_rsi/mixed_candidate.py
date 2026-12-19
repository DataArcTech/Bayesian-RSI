"""Candidate worker for global mixed-dataset RSI search.

Modes:
  candidate: build one mixed dataset from a global recipe, train a LoRA adapter
             from the current M_t, evaluate on a fixed validation subset of the
             9 train tasks *with the adapter still loaded*, write candidate_result.json.
  merge:     merge the winning candidate adapter into models/M_{t+1}.

Usage:
    python3 -m bayesian_rsi.mixed_candidate --spec <spec.json>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .crossgen import build_crossgen_records
from .data import clamp_data_plan, clamp_train_plan, write_task_train_jsonl
from .experiment import TASK_GEN_DEFAULTS, _make_eval_examples
from .inference import generate_batch
from .tasks import get_task
from .training import merge_lora_to_model, train_lora
from .utils import ensure_dir, load_json, now_iso, save_json, write_jsonl


def _run_candidate(spec: dict) -> dict:
    t0 = time.time()
    out_dir = ensure_dir(spec["output_dir"])
    data_root = spec["data_root"]
    train_tasks = spec["train_tasks"]
    recipe = spec["recipe"]
    data_plan_global = clamp_data_plan(recipe.get("data_plan") or {})
    train_plan = clamp_train_plan(recipe.get("train_plan") or {})
    mix = recipe.get("mix") or {}
    per_task_records = int(mix.get("per_task_records", 384))
    anchor_ratio = float(mix.get("anchor_ratio", 0.1))
    anchor_count = int(mix.get("anchor_count", 64))
    max_total = int(spec.get("max_total_records", 4000))

    # 1) Materialize task data with the global data plan (per-task cap applied by build_crossgen_records).
    task_data_dir = ensure_dir(out_dir / "task_data")
    task_data_paths = []
    for task_name in train_tasks:
        p = task_data_dir / f"{task_name}.jsonl"
        write_task_train_jsonl(task_name, data_root, data_plan_global, p)
        task_data_paths.append({"task": task_name, "path": str(p)})

    records, stats = build_crossgen_records(
        data_root,
        [(x["task"], x["path"]) for x in task_data_paths],
        [],
        anchor_count=anchor_count,
        anchor_ratio=anchor_ratio,
        seed=int(spec.get("seed", 42)),
        max_task_records_per_task=per_task_records,
        max_total_records=max_total,
    )
    data_path = out_dir / "mixed_data.jsonl"
    write_jsonl(records, data_path)
    print(
        f"[candidate {spec.get('cand_id')}] mixed data: total={stats['total']} counts={stats['counts']}",
        flush=True,
    )

    # 2) Train LoRA from current M_t on the mixed dataset.
    train_dir = ensure_dir(out_dir / "train")
    model, tokenizer, train_stats = train_lora(
        spec["base_model"],
        str(data_path),
        train_plan,
        train_dir,
        device=spec.get("device", "cuda:0"),
        seed=int(spec.get("train_seed", 42)),
        prompt_max_chars=spec.get("prompt_max_chars", 6000),
    )

    # 3) Evaluate on fixed validation subset for all 9 train tasks (using adapter already loaded).
    eval_configs = spec.get("eval_configs") or {}
    subset_cap = int(spec.get("val_subset_size", 32))
    eval_seed = int(spec.get("eval_seed", 42))
    task_results: dict[str, Any] = {}
    agg_tags: dict[str, int] = {}
    for task_name in train_tasks:
        cfg = eval_configs.get(task_name, {})
        val_size = int(cfg.get("val_size", subset_cap))
        n = min(val_size, subset_cap)
        task = get_task(task_name)
        examples = _make_eval_examples(
            task,
            data_root,
            "validation",
            n,
            eval_seed,
            cfg.get("loader_kwargs", {}),
        )
        gen_cfg = TASK_GEN_DEFAULTS.get(task.name, {"max_new_tokens": 256, "eval_batch_size": 4})
        overrides = {k: v for k, v in (cfg.get("gen_overrides") or {}).items() if k != "timeout"}
        max_new_tokens = int(overrides.get("max_new_tokens", gen_cfg["max_new_tokens"]))
        batch_size = int(overrides.get("batch_size", gen_cfg["eval_batch_size"]))
        t_eval = time.time()
        preds = generate_batch(
            model,
            tokenizer,
            [ex.prompt for ex in examples],
            max_new_tokens=max_new_tokens,
            temperature=float(overrides.get("temperature", 0.0)),
            batch_size=batch_size,
            device=spec.get("device", "cuda:0"),
            verbose=False,
        )
        metrics = task.evaluate(preds, examples)
        wall = round(time.time() - t_eval, 1)
        tags = metrics.get("error_tags", {}) or {}
        for k, v in tags.items():
            agg_tags[k] = agg_tags.get(k, 0) + int(v)
        task_results[task_name] = {
            "score": float(metrics["score"]),
            "metric": metrics.get("metric_name"),
            "error_tags": tags,
            "n": len(examples),
            "wall_s": wall,
        }
        print(
            f"[candidate {spec.get('cand_id')}] eval {task_name} n={len(examples)} "
            f"score={float(metrics['score']):.2f} wall={wall}s",
            flush=True,
        )
    val_avg = sum(v["score"] for v in task_results.values()) / max(1, len(task_results))
    result = {
        "mode": "candidate",
        "gen": spec.get("gen"),
        "cand_id": spec.get("cand_id"),
        "origin": spec.get("origin", ""),
        "changes": spec.get("changes", {}),
        "hypothesis": spec.get("hypothesis", ""),
        "recipe": {"data_plan": data_plan_global, "mix": mix, "train_plan": train_plan},
        "base_model": spec["base_model"],
        "adapter_path": train_stats.get("adapter_path"),
        "val_avg": round(float(val_avg), 4),
        "task_results": task_results,
        "error_tags": agg_tags,
        "dataset_stats": stats,
        "train_stats": train_stats,
        "total_wall_s": round(time.time() - t0, 1),
        "timestamp": now_iso(),
    }
    save_json(result, out_dir / "candidate_result.json")
    print(
        json.dumps(
            {
                "cand_id": spec.get("cand_id"),
                "changes": spec.get("changes", {}),
                "val_avg": result["val_avg"],
                "wall_s": result["total_wall_s"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


def _run_merge(spec: dict) -> dict:
    out_dir = ensure_dir(spec["output_dir"])
    stats = merge_lora_to_model(
        spec["base_model"],
        spec["adapter_path"],
        spec["model_output_dir"],
        device=spec.get("device", "cuda:0"),
    )
    result = {
        "mode": "merge",
        "base_model": spec["base_model"],
        "adapter_path": spec["adapter_path"],
        "next_model": spec["model_output_dir"],
        "merge_stats": stats,
        "timestamp": now_iso(),
    }
    save_json(result, out_dir / "merge_result.json")
    print(json.dumps({"merge": spec["model_output_dir"], "wall_s": stats.get("merge_wall_s")}), flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec = load_json(args.spec)
    if not isinstance(spec, dict):
        raise SystemExit(f"spec not found: {args.spec}")
    if spec.get("mode") == "merge":
        _run_merge(spec)
    else:
        _run_candidate(spec)


if __name__ == "__main__":
    main()
