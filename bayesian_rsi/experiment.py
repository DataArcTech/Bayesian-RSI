"""Single-experiment runner: data materialization -> LoRA SFT -> validation eval.

Can be invoked as a subprocess on a dedicated accelerator:

    CUDA_VISIBLE_DEVICES=3 python -m bayesian_rsi.experiment --spec job.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from .data import (
    clamp_data_plan,
    clamp_train_plan,
    materialize_training_examples,
    to_chat_records,
)
from .inference import generate_batch
from .tasks import get_task, select_examples
from .training import train_lora
from .utils import ensure_dir, load_json, save_json, write_jsonl


TASK_GEN_DEFAULTS = {
    "chemcotbench_mol_edit": {"max_new_tokens": 128, "eval_batch_size": 8},
    "chemcotbench_mol_und": {"max_new_tokens": 128, "eval_batch_size": 8},
    "chemcotbench_mol_opt": {"max_new_tokens": 160, "eval_batch_size": 4},
    "chemcotbench_reaction": {"max_new_tokens": 256, "eval_batch_size": 4},
    "aime25": {"max_new_tokens": 320, "eval_batch_size": 4},
    "aime24": {"max_new_tokens": 320, "eval_batch_size": 4},
    "tablebench_data_analysis": {"max_new_tokens": 384, "eval_batch_size": 2},
    "tablebench_fact_checking": {"max_new_tokens": 256, "eval_batch_size": 4},
    "tablebench_numerical_reasoning": {"max_new_tokens": 256, "eval_batch_size": 4},
    "tablebench_visualization": {"max_new_tokens": 768, "eval_batch_size": 2},
    "panorama_pi4pc": {"max_new_tokens": 64, "eval_batch_size": 2},
    "panorama_par4pc": {"max_new_tokens": 96, "eval_batch_size": 2},
    "panorama_noc4pc": {"max_new_tokens": 64, "eval_batch_size": 2},
    "FinanceIQ_gen": {"max_new_tokens": 16, "eval_batch_size": 8},
}


def _make_eval_examples(task, data_root: str, split: str, size: int, seed: int, loader_kwargs: dict | None = None) -> list:
    kwargs: dict[str, Any] = dict(loader_kwargs or {})
    if task.name.startswith("panorama_"):
        kwargs.setdefault("max_prompt_chars", 1000000)
        kwargs.setdefault("pool_limit", 50000)
    examples = task.load_eval_examples(data_root, split=split, **kwargs)
    return select_examples(examples, size, seed)


def run_eval_only(spec: dict) -> dict:
    """Evaluate an existing (merged or base) model on one task split."""
    from .inference import load_model, load_tokenizer

    t0 = time.time()
    out_dir = ensure_dir(spec["output_dir"])
    task = get_task(spec["task"])
    tokenizer = load_tokenizer(spec["model_path"], padding_side="left")
    if spec.get("distributed_eval"):
        _local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = f"cuda:{_local_rank}"
    else:
        device = spec.get("device", "cuda:0")
    model = load_model(spec["model_path"], device=device, adapter_path=spec.get("adapter_path"))
    gen_cfg = TASK_GEN_DEFAULTS.get(task.name, {"max_new_tokens": 256, "eval_batch_size": 4})
    examples = _make_eval_examples(
        task,
        spec["data_root"],
        spec.get("eval_split", "validation"),
        int(spec.get("eval_size", 24)),
        int(spec.get("eval_seed", 42)),
        spec.get("eval_loader_kwargs"),
    )

    # Distributed (torchrun) data-parallel generation path: each rank evaluates a
    # strided shard on its own accelerator; rank 0 gathers predictions and scores.
    if spec.get("distributed_eval"):
        rank = int(os.environ.get("RANK", "0"))
        world = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        run_id = str(spec.get("dist_run_id", "run"))
        if world > 1:
            indices = list(range(rank, len(examples), world))
            shard_examples = [examples[i] for i in indices]
            preds_shard = generate_batch(
                model,
                tokenizer,
                [ex.prompt for ex in shard_examples],
                max_new_tokens=int(spec.get("max_new_tokens", gen_cfg["max_new_tokens"])),
                temperature=float(spec.get("temperature", 0.0)),
                batch_size=int(spec.get("batch_size", gen_cfg["eval_batch_size"])),
                device=device,
                verbose=bool(spec.get("verbose_shards", False)),
            )
            shard_path = out_dir / f"shard_{run_id}_{rank}.json"
            tmp = shard_path.with_suffix(".tmp")
            save_json(
                {
                    "rank": rank,
                    "world": world,
                    "total": len(examples),
                    "pairs": [[int(i), p] for i, p in zip(indices, preds_shard)],
                },
                tmp,
            )
            os.replace(tmp, shard_path)
            (out_dir / f"shard_{run_id}_{rank}.done").write_text("ok", encoding="utf-8")
            print(f"[dist_eval] rank {rank}/{world} done ({len(shard_examples)} samples)", flush=True)
            if rank != 0:
                # stay alive until rank 0 has merged and written result.json
                deadline = time.time() + 6 * 3600
                while time.time() < deadline and not (out_dir / "result.json").exists():
                    time.sleep(1.0)
                return {"mode": "eval_only", "shard": rank, "world": world}
            # rank 0 gathers
            deadline = time.time() + 6 * 3600
            while time.time() < deadline:
                if all((out_dir / f"shard_{run_id}_{r}.done").exists() for r in range(world)):
                    break
                time.sleep(1.5)
            else:
                raise RuntimeError(f"distributed eval timed out waiting for shards in {out_dir}")
            preds = [""] * len(examples)
            for r in range(world):
                data = load_json(out_dir / f"shard_{run_id}_{r}.json")
                for idx, p in data["pairs"]:
                    preds[int(idx)] = p
        else:
            preds = generate_batch(
                model,
                tokenizer,
                [ex.prompt for ex in examples],
                max_new_tokens=int(spec.get("max_new_tokens", gen_cfg["max_new_tokens"])),
                temperature=float(spec.get("temperature", 0.0)),
                batch_size=int(spec.get("batch_size", gen_cfg["eval_batch_size"])),
                device=device,
                verbose=True,
            )
    else:
        preds = generate_batch(
            model,
            tokenizer,
            [ex.prompt for ex in examples],
            max_new_tokens=int(spec.get("max_new_tokens", gen_cfg["max_new_tokens"])),
            temperature=float(spec.get("temperature", 0.0)),
            batch_size=int(spec.get("batch_size", gen_cfg["eval_batch_size"])),
            verbose=True,
        )
    metrics = task.evaluate(preds, examples)
    details = metrics.get("details", [])
    result = {
        "mode": "eval_only",
        "task": task.name,
        "model_path": spec["model_path"],
        "eval_split": spec.get("eval_split", "validation"),
        "eval_size": len(examples),
        "metrics": {k: v for k, v in metrics.items() if k != "details"},
        "wall_s": round(time.time() - t0, 1),
    }
    write_jsonl(
        [{"id": ex.id, "prompt": ex.prompt, "prediction": p, "detail": d} for ex, p, d in zip(examples, preds, details)],
        out_dir / "predictions.jsonl",
    )
    save_json(result, out_dir / "result.json")
    print(json.dumps({"job": spec.get("job_id"), "task": task.name, "score": metrics["score"], "metric": metrics["metric_name"]}, ensure_ascii=False), flush=True)
    return result


def run_full_or_probe(spec: dict) -> dict:
    from .inference import load_tokenizer

    t0 = time.time()
    mode = spec.get("mode", "full")
    out_dir = ensure_dir(spec["output_dir"])
    task = get_task(spec["task"])
    data_root = spec["data_root"]
    data_plan = clamp_data_plan(spec.get("data_plan") or {}, task.name)
    train_plan = clamp_train_plan(spec.get("train_plan") or {}, task.name)
    if mode == "probe":
        # Probe plans are constructed by the outer loop (cheap steps + single factor under test).
        eval_size = int(spec.get("probe_eval_size", 8))
    else:
        eval_size = int(spec.get("eval_size", 24))

    # Materialize training data
    t_data = time.time()
    examples = materialize_training_examples(task.name, data_root, data_plan)
    records = to_chat_records(examples, source=task.name, group="task_data")
    train_jsonl = out_dir / "train_data.jsonl"
    write_jsonl(records, train_jsonl)
    data_stats = {
        "n_examples": len(examples),
        "avg_prompt_chars": sum(len(e["prompt"]) for e in examples) / max(1, len(examples)),
        "avg_response_chars": sum(len(e["response"]) for e in examples) / max(1, len(examples)),
        "subtasks": {},
        "data_wall_s": round(time.time() - t_data, 1),
    }
    for ex in examples:
        st = ex.get("subtask") or "default"
        data_stats["subtasks"][st] = data_stats["subtasks"].get(st, 0) + 1
    save_json({"messages": [{"data_plan": data_plan}, {"train_plan": train_plan}], "data_stats": data_stats}, out_dir / "plan.json")

    # Train
    model, tokenizer, train_stats = train_lora(
        spec["model_path"],
        str(train_jsonl),
        train_plan,
        out_dir,
        device=spec.get("device", "cuda:0"),
        seed=int(spec.get("seed", 42)),
        prompt_max_chars=spec.get("prompt_max_chars"),
    )

    # Validation eval with the trained adapter still loaded
    eval_split = spec.get("eval_split", "validation")
    eval_seed = int(spec.get("eval_seed", 42))
    eval_examples = _make_eval_examples(task, data_root, eval_split, eval_size, eval_seed, spec.get("eval_loader_kwargs"))
    gen_cfg = TASK_GEN_DEFAULTS.get(task.name, {"max_new_tokens": 256, "eval_batch_size": 4})
    t_eval = time.time()
    preds = generate_batch(
        model,
        tokenizer,
        [ex.prompt for ex in eval_examples],
        max_new_tokens=int(spec.get("max_new_tokens", gen_cfg["max_new_tokens"])),
        temperature=float(spec.get("temperature", 0.0)),
        batch_size=int(spec.get("batch_size", gen_cfg["eval_batch_size"])),
        verbose=True,
    )
    metrics = task.evaluate(preds, eval_examples)
    write_jsonl(
        [{"id": ex.id, "prompt": ex.prompt, "prediction": p, "detail": d} for ex, p, d in zip(eval_examples, preds, metrics.get("details", []))],
        out_dir / "predictions.jsonl",
    )
    # Strip bulky details from result.json (kept in predictions.jsonl)
    metrics_for_result = {k: v for k, v in metrics.items() if k != "details"}
    result = {
        "mode": mode,
        "task": task.name,
        "model_path": spec["model_path"],
        "data_plan": data_plan,
        "train_plan": train_plan,
        "data_stats": data_stats,
        "train_stats": train_stats,
        "eval_split": eval_split,
        "eval_size": len(eval_examples),
        "metrics": metrics_for_result,
        "eval_wall_s": round(time.time() - t_eval, 1),
        "total_wall_s": round(time.time() - t0, 1),
        "adapter_path": train_stats["adapter_path"],
        "output_dir": str(out_dir.resolve()),
        "seed": int(spec.get("seed", 42)),
    }
    save_json(result, out_dir / "result.json")
    print(
        json.dumps(
            {
                "job": spec.get("job_id"),
                "task": task.name,
                "mode": mode,
                "score": result["metrics"]["score"],
                "metric": result["metrics"]["metric_name"],
                "n_examples": data_stats["n_examples"],
                "wall_s": result["total_wall_s"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


def run_spec(spec: dict) -> dict:
    if spec.get("mode") == "eval_only":
        return run_eval_only(spec)
    return run_full_or_probe(spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="Path to JSON job spec")
    args = ap.parse_args()
    spec = load_json(args.spec)
    if spec is None:
        raise SystemExit(f"spec not found: {args.spec}")
    run_spec(spec)


if __name__ == "__main__":
    main()
