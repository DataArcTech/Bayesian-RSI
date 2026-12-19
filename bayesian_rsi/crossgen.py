"""Cross-generation upgrade: build pooled SFT data and train M_{t+1} from M_t.

Both Heuristic-RSI and Bayesian-RSI share the exact same merge protocol:
  selected task business data (best dataset per task)
  + selected coaching trajectories
  + fixed generic anchor examples
  -> one LoRA SFT round on M_t -> merged M_{t+1} weights.

Only the *selection* rule differs, which is the scientific contrast.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from .data import DEFAULT_TRAIN_PLAN, clamp_train_plan, load_anchor_examples, to_chat_records
from .inference import load_tokenizer
from .training import load_records, merge_lora_to_model, train_lora
from .utils import ensure_dir, load_json, read_jsonl, save_json, seeded_rng, write_jsonl

DEFAULT_CROSSGEN_TRAIN_PLAN: dict[str, Any] = {
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "learning_rate": 8e-5,
    "num_steps": 40,
    "batch_size": 2,
    "grad_accum": 4,
    "max_seq_len": 768,
    "warmup_ratio": 0.05,
    "weight_decay": 0.0,
    "grad_clip": 1.0,
}


def select_trajectories(method: str, experiments: list[dict], max_per_task: int = 4) -> list[dict]:
    """Select coaching trajectories according to the method's evidence rule."""
    by_task: dict[str, list[dict]] = {}
    for h in experiments:
        if h.get("kind") != "full":
            continue
        prompt = h.get("coach_prompt")
        response = h.get("coach_raw_output") or h.get("coach_response")
        if not prompt or not response:
            continue
        rec = {
            "task": h.get("task", ""),
            "index": h.get("index"),
            "score_after": float(h.get("score", 0.0)),
            "delta": float(h.get("delta", 0.0)),
            "changes": h.get("changes") or {},
            "probe_validated": bool(h.get("probe_validated", False)),
            "posterior_success": float(h.get("posterior_success", 0.0)),
            "prompt": prompt,
            "response": response,
        }
        if method == "heuristic":
            keep = rec["delta"] > 1e-6
        elif method == "bayesian":
            keep = rec["delta"] > 1e-6 and (rec["probe_validated"] or rec["posterior_success"] >= 0.62)
        else:
            keep = False
        if keep:
            by_task.setdefault(rec["task"], []).append(rec)
    selected = []
    for task, recs in by_task.items():
        recs.sort(key=lambda r: (-r["delta"], -r["score_after"]))
        selected.extend(recs[:max_per_task])
    return selected


def build_crossgen_records(
    data_root: str,
    task_data_paths: list[tuple[str, str]],
    trajectories: list[dict],
    *,
    anchor_count: int = 96,
    anchor_ratio: float = 0.1,
    seed: int = 42,
    max_task_records_per_task: int = 384,
    max_total_records: int = 1400,
) -> tuple[list[dict], dict]:
    records: list[dict] = []
    counts = {"task_data": 0, "trajectories": 0, "anchor": 0}
    # task business data
    per_task_cap = min(max_task_records_per_task, max(32, max_total_records // max(1, len(task_data_paths) + 1)))
    for task, path in task_data_paths:
        recs = read_jsonl(path)
        # keep only chat records
        recs = [r for r in recs if "messages" in r]
        for r in recs[:per_task_cap]:
            r = dict(r)
            r["source"] = "task_data"
            r["group"] = task
            records.append(r)
            counts["task_data"] += 1
    # trajectories
    for t in trajectories:
        prompt = str(t.get("prompt", ""))
        response = str(t.get("response", ""))
        if not prompt or not response:
            continue
        records.append(
            {
                "id": f"traj-{t.get('task')}-{t.get('index')}",
                "source": "trajectory",
                "group": t.get("task", ""),
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
            }
        )
        counts["trajectories"] += 1
    # anchor
    n_anchor = int(anchor_count)
    if anchor_ratio and anchor_count:
        base_total = max(1, len(records))
        n_anchor = max(int(anchor_count), int(base_total * anchor_ratio / max(1e-6, 1.0 - anchor_ratio)))
        n_anchor = min(n_anchor, 512)
    anchors = load_anchor_examples(data_root, n=n_anchor, seed=seed)
    for r in to_chat_records(anchors, source="anchor", group="anchor"):
        r["source"] = "anchor"
        records.append(r)
        counts["anchor"] += 1
    # deterministic shuffle
    rng = seeded_rng("crossgen", seed, counts)
    order = list(range(len(records)))
    rng.shuffle(order)
    records = [records[i] for i in order]
    stats = {"counts": counts, "total": len(records), "anchor_ratio": round(counts["anchor"] / max(1, len(records)), 3)}
    return records, stats


def run_crossgen_spec(spec: dict) -> dict:
    t0 = time.time()
    out_dir = ensure_dir(spec["output_root"])
    data_dir = ensure_dir(Path(out_dir) / "data")
    model_out = Path(spec.get("model_output_dir") or (Path(out_dir) / "models" / f"M{spec['gen']}"))
    records, stats = build_crossgen_records(
        spec["data_root"],
        [(x["task"], x["path"]) for x in spec.get("task_data", [])],
        spec.get("trajectories", []),
        anchor_count=int(spec.get("anchor_count", 96)),
        anchor_ratio=float(spec.get("anchor_ratio", 0.1)),
        seed=int(spec.get("seed", 42)),
        max_task_records_per_task=int(spec.get("max_task_records_per_task", 384)),
        max_total_records=int(spec.get("max_total_records", 1400)),
    )
    data_path = data_dir / "crossgen_data.jsonl"
    write_jsonl(records, data_path)
    train_plan = clamp_train_plan({**DEFAULT_CROSSGEN_TRAIN_PLAN, **(spec.get("train_plan") or {})})
    adapter_dir = Path(out_dir) / "adapters" / f"M{spec['gen']}"
    model, tokenizer, train_stats = train_lora(
        spec["base_model"],
        str(data_path),
        train_plan,
        adapter_dir,
        device=spec.get("device", "cuda:0"),
        seed=int(spec.get("seed", 42)) + 1000 * int(spec.get("gen", 1)),
        prompt_max_chars=spec.get("prompt_max_chars", 6000),
    )
    merge_stats = merge_lora_to_model(
        spec["base_model"],
        str(adapter_dir / "adapter"),
        model_out,
        device=spec.get("device", "cuda:0"),
    )
    result = {
        "method": spec.get("method"),
        "gen": spec.get("gen"),
        "base_model": spec["base_model"],
        "next_model": str(model_out.resolve()),
        "adapter_path": str((adapter_dir / "adapter").resolve()),
        "dataset_path": str(data_path.resolve()),
        "dataset_stats": stats,
        "train_plan": train_plan,
        "train_stats": train_stats,
        "merge_stats": merge_stats,
        "total_wall_s": round(time.time() - t0, 1),
    }
    save_json(result, Path(out_dir) / "crossgen_result.json")
    print(json.dumps({"crossgen_gen": spec.get("gen"), "next_model": result["next_model"], "total": stats["total"], "wall_s": result["total_wall_s"]}), flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec = load_json(args.spec)
    if spec is None:
        raise SystemExit("missing spec")
    run_crossgen_spec(spec)


if __name__ == "__main__":
    main()
