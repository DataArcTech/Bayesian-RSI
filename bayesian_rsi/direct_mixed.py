"""Direct mixed-training baseline (no search).

This is the simplest pooled mixed-training baseline:
  * every training task uses its fixed base data plan from the config;
  * all task training data (capped at 384 records/task) + anchors are pooled;
  * one unified LoRA SFT step is applied to M_t per generation using the same
    crossgen training recipe as the main runs, producing M_{t+1};
  * no probes, no BO, no M-open, no coaching trajectories;
  * only the final M_G is evaluated on all val/test splits (test is the final
    comparison metric).

Usage:
    python3 -m bayesian_rsi.direct_mixed --config configs/ftdojo_baseline.json
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from .crossgen import DEFAULT_CROSSGEN_TRAIN_PLAN
from .data import write_task_train_jsonl
from .loop import RSIOrchestrator, load_config
from .utils import ensure_dir, load_json, now_iso, save_json

METHOD = "direct_mixed"


def prepare_fixed_task_data(orch: RSIOrchestrator) -> tuple[list[dict], dict[str, dict]]:
    """Materialize each task's base-plan data once and reuse it for every generation."""
    fixed_root = ensure_dir(orch.run_root / "fixed_task_data")
    task_data: list[dict] = []
    stats: dict[str, dict] = {}
    for task_name in orch.train_tasks:
        base_dp, _base_tp = orch.base_plans(task_name)
        task_dir = ensure_dir(fixed_root / task_name)
        data_path = task_dir / "train_data.jsonl"
        if not data_path.exists():
            t0 = time.time()
            st = write_task_train_jsonl(task_name, orch.data_root, base_dp, data_path)
            st["data_plan"] = base_dp
            st["materialize_wall_s"] = round(time.time() - t0, 1)
        else:
            st = load_json(task_dir / "plan.json") or {"task": task_name, "data_plan": base_dp}
        save_json(st, task_dir / "plan.json")
        stats[task_name] = st
        task_data.append({"task": task_name, "path": str(data_path)})
        print(
            f"[{METHOD}] fixed data ready: {task_name} ({st.get('n_examples')} examples -> crossgen cap 384)",
            flush=True,
        )
    save_json({"tasks": stats, "created": now_iso()}, fixed_root / "prepare_summary.json")
    return task_data, stats


def _score_for(evals: dict[str, Any], task: str, split: str) -> dict[str, Any] | None:
    for key, val in evals.items():
        if key.startswith(f"{task}|{split}|"):
            return val
    return None


def _avg_scores(evals: dict[str, Any], tasks: list[str], split: str) -> float:
    vals = []
    for task in tasks:
        rec = _score_for(evals, task, split)
        if rec is not None and rec.get("score") is not None:
            vals.append(float(rec["score"]))
    return sum(vals) / len(vals) if vals else float("nan")


def _write_report(orch: RSIOrchestrator, log: dict, cfg: dict) -> None:
    lines = [
        f"# {cfg.get('run_name')} - {METHOD} (direct mixed-training ablation)",
        "",
        f"Generated: {now_iso()}",
        f"Finished: {log.get('finished')}",
        "",
        "## Ablation definition",
        "",
        "- No per-task probe/BO/M-open search and no coaching trajectories.",
        "- Every training task uses its configured base data plan; pooled data capped at 384 records/task + anchors.",
        "- Each generation trains one unified LoRA SFT model on the pooled data using the standard crossgen recipe.",
        "- Only the final model M_G is evaluated (all 13 tasks, val/test).",
        "",
        "## Generation merges",
        "",
        "| gen | base -> next | total records | task_data | anchor | trajectories | wall_s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for gs in log.get("generations", []):
        if gs.get("final_eval_only"):
            continue
        cg = gs.get("crossgen", {})
        st = cg.get("dataset_stats", {})
        counts = st.get("counts", {})
        lines.append(
            f"| {gs.get('gen')} | M{gs.get('gen')} -> M{int(gs.get('gen', 0)) + 1} | "
            f"{st.get('total', float('nan'))} | {counts.get('task_data', 0)} | "
            f"{counts.get('anchor', 0)} | {counts.get('trajectories', 0)} | {cg.get('total_wall_s', float('nan'))} |"
        )
    final_gs = next((g for g in log.get("generations", []) if g.get("final_eval_only")), None)
    if final_gs is not None:
        ev = final_gs.get("eval", {}).get("evals", {})
        items = []
        for task in orch.train_tasks + orch.blind_tasks:
            val = _score_for(ev, task, "validation") or {}
            test = _score_for(ev, task, "test") or {}
            items.append(
                f"| {task} | {val.get('score', float('nan')):.2f} | {test.get('score', float('nan')):.2f} |"
            )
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
            f"| 9 train tasks | {_avg_scores(ev, orch.train_tasks, 'validation'):.2f} | {_avg_scores(ev, orch.train_tasks, 'test'):.2f} |",
            f"| 4 blind tasks | {_avg_scores(ev, orch.blind_tasks, 'validation'):.2f} | {_avg_scores(ev, orch.blind_tasks, 'test'):.2f} |",
            f"| 13 tasks | {_avg_scores(ev, orch.train_tasks + orch.blind_tasks, 'validation'):.2f} | {_avg_scores(ev, orch.train_tasks + orch.blind_tasks, 'test'):.2f} |",
        ]
    (orch.run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_direct_mixed(cfg: dict, method: str = METHOD, *, start_gen: int = 0, prepare_only: bool = False, config_path: str = "") -> dict:
    orch = RSIOrchestrator(cfg, method)
    ensure_dir(orch.run_root)
    save_json(cfg, orch.run_root / "config.json")
    task_data, _data_stats = prepare_fixed_task_data(orch)
    if prepare_only:
        print(f"[{METHOD}] prepare-only complete; fixed data under {orch.run_root / 'fixed_task_data'}", flush=True)
        return {"prepared": True, "task_data": task_data}

    n_gens = int(orch.generations if cfg.get("crossgen_enabled", True) else 1)
    if start_gen > 0:
        existing = load_json(orch.run_root / "run_summary.json")
        if not isinstance(existing, dict):
            raise FileNotFoundError(f"start_gen={start_gen}: missing existing run_summary.json")
        log = existing
        log["generations"] = [g for g in log.get("generations", []) if int(g.get("gen", -1)) < int(start_gen)]
        log.pop("finished", None)
        for i in range(1, int(start_gen) + 1):
            p = orch.run_root / "models" / f"M{i}"
            if not p.exists():
                raise FileNotFoundError(f"start_gen={start_gen}: missing model {p}")
        print(f"[{METHOD}] resuming direct-mixed training from generation {start_gen} (M{start_gen})", flush=True)
    else:
        log = {
            "method": method,
            "ablation": "direct_mixed_no_per_task_search",
            "started": now_iso(),
            "generations": [],
        }

    anchor_count = int(orch.budget.get("anchor_count", 96))
    anchor_ratio = float(orch.budget.get("anchor_ratio", 0.1))
    max_task_records = int(cfg.get("crossgen_max_task_records", 384))
    max_total_records = int(cfg.get("crossgen_max_total_records", 1400))
    train_plan = {**DEFAULT_CROSSGEN_TRAIN_PLAN, **cfg.get("crossgen_train_plan", {})}

    for t in range(int(start_gen), n_gens):
        base_model = orch.base_model if t == 0 else str(orch.run_root / "models" / f"M{t}")
        if t > 0 and not Path(base_model).exists():
            raise FileNotFoundError(f"missing base model for gen{t}: {base_model}")
        cg_dir = ensure_dir(orch.run_root / f"gen{t}" / "crossgen")
        model_out = orch.run_root / "models" / f"M{t + 1}"
        spec = {
            "method": method,
            "gen": t + 1,
            "base_model": base_model,
            "data_root": orch.data_root,
            "output_root": str(cg_dir),
            "model_output_dir": str(model_out),
            "task_data": task_data,
            "trajectories": [],
            "anchor_count": anchor_count,
            "anchor_ratio": anchor_ratio,
            "max_task_records_per_task": max_task_records,
            "max_total_records": max_total_records,
            "seed": orch.seed,
            "train_plan": train_plan,
            "device": "cuda:0",
        }
        print(f"[{METHOD}] gen{t}: direct mixed crossgen M{t} -> M{t + 1} ({len(task_data)} tasks, no trajectories)", flush=True)
        cg_res = orch.run_job("bayesian_rsi.crossgen", spec, cg_dir, result_key="crossgen_result.json")
        gen_summary = {
            "gen": t,
            "model_tag": f"M{t}",
            "model_path": base_model,
            "mode": "direct_mixed",
            "crossgen": cg_res,
        }
        save_json(gen_summary, orch.run_root / f"gen{t}" / "gen_summary.json")
        log["generations"].append(gen_summary)
        print(
            f"[{METHOD}][gen{t}] crossgen(sft) -> {cg_res['next_model']} "
            f"(total records={cg_res['dataset_stats']['total']}, "
            f"traj={cg_res['dataset_stats']['counts']['trajectories']}, wall={cg_res.get('total_wall_s')}s)",
            flush=True,
        )

    final_t = n_gens
    final_model = str(orch.run_root / "models" / f"M{final_t}")
    if not Path(final_model).exists():
        raise FileNotFoundError(f"missing final model M{final_t}: {final_model}")
    print(f"[{METHOD}] final eval M{final_t} ({final_model}) on all val/test splits ...", flush=True)
    eval_summary = orch.eval_model_stage(final_model, f"M{final_t}", final_t, include_probe=False)
    final_summary = {
        "gen": final_t,
        "model_tag": f"M{final_t}",
        "model_path": final_model,
        "eval": eval_summary,
        "final_eval_only": True,
    }
    save_json(final_summary, orch.run_root / f"gen{final_t}" / "gen_summary.json")
    log["generations"].append(final_summary)
    log["method"] = method
    log["config_path"] = config_path
    log["model_paths"] = [orch.base_model] + [
        str(orch.run_root / "models" / f"M{i}") for i in range(1, final_t + 1)
    ]
    log["finished"] = now_iso()
    save_json(log, orch.run_root / "run_summary.json")
    _write_report(orch, log, cfg)
    print(f"[{METHOD}] done; report written to {orch.run_root / 'REPORT.md'}", flush=True)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--start-gen", type=int, default=0)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_direct_mixed(
        cfg,
        args.method,
        start_gen=args.start_gen,
        prepare_only=args.prepare_only,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
