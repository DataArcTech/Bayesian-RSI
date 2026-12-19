"""Multi-generation FT-Dojo RSI loop: Static / Heuristic-RSI / Bayesian-RSI.

Architecture
------------
* The orchestrator holds the current coach model M_t on one accelerator
  (CUDA_VISIBLE_DEVICES is set by the launch script; coach on cuda:0).
* Every fine-tuning / evaluation job runs in a subprocess assigned its own
  physical accelerator card from a card pool.
* Per training task and generation:
    - Heuristic-RSI: repeated FT-Agent style bundled proposals -> full runs.
    - Bayesian-RSI: single-factor suspects -> probability ledger -> BED probes
      -> hypothesis selection -> GP-BO full runs -> M-open trigger.
* End of generation: identical cross-generation merge protocol trains M_{t+1}
  from M_t for both methods; only trajectory/data selection differs.
* After each generation the model is evaluated on the blind domain (direct +
  blind coaching probe) and on held-out train-domain test splits.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

from .bayes import HypothesisBelief, encode_point, propose_bo_point, select_probe
from .coach import LLMCoach, task_error_summary
from .crossgen import DEFAULT_CROSSGEN_TRAIN_PLAN, select_trajectories
from .data import (
    DEFAULT_DATA_PLAN,
    DEFAULT_TRAIN_PLAN,
    FACTOR_SPACE,
    PROBE_DATA_OVERRIDES,
    PROBE_TRAIN_OVERRIDES,
    apply_factor,
    clamp_data_plan,
    clamp_train_plan,
    dataset_summary,
)
from .ledger import BayesianLedger
from .mopd import DEFAULT_MOPD_CONFIG
from .tasks import get_task
from .utils import ensure_dir, load_json, now_iso, save_json

REPO_ROOT = Path(__file__).resolve().parent.parent


def diff_plans(base_dp: dict, base_tp: dict, new_dp: dict, new_tp: dict) -> dict:
    out = {}
    for k in new_dp:
        if base_dp.get(k) != new_dp.get(k):
            out[f"data.{k}"] = new_dp[k]
    for k in new_tp:
        if base_tp.get(k) != new_tp.get(k):
            out[f"train.{k}"] = new_tp[k]
    return out


def apply_changes(base_dp: dict, base_tp: dict, changes: dict) -> tuple[dict, dict]:
    dp, tp = deepcopy(base_dp), deepcopy(base_tp)
    for k, v in changes.items():
        if k in FACTOR_SPACE:
            dp, tp = apply_factor(dp, tp, k, v)
        elif k.startswith("crossgen."):
            continue
    return dp, tp


def make_probe_plan(base_dp: dict, base_tp: dict, factor: str, value: Any) -> tuple[dict, dict]:
    dp, tp = apply_factor(base_dp, base_tp, factor, value)
    # cheap probe budget, preserving the factor under test where it is a training knob
    dp_base = {**PROBE_DATA_OVERRIDES}
    if factor != "data.max_samples":
        dp["max_samples"] = min(int(dp["max_samples"]), int(PROBE_DATA_OVERRIDES["max_samples"]))
    tp["num_steps"] = int(PROBE_TRAIN_OVERRIDES["num_steps"])
    tp["grad_accum"] = int(PROBE_TRAIN_OVERRIDES["grad_accum"])
    tp["batch_size"] = min(int(tp["batch_size"]), int(PROBE_TRAIN_OVERRIDES["batch_size"]))
    if factor != "train.max_seq_len":
        tp["max_seq_len"] = min(int(tp["max_seq_len"]), int(PROBE_TRAIN_OVERRIDES["max_seq_len"]))
    if factor != "train.lora_rank":
        tp["lora_rank"] = min(int(tp["lora_rank"]), int(PROBE_TRAIN_OVERRIDES["lora_rank"]))
        tp["lora_alpha"] = min(int(tp.get("lora_alpha", tp["lora_rank"] * 2)), int(tp["lora_rank"]) * 2)
    return clamp_data_plan(dp), clamp_train_plan(tp)


class CardPool:
    def __init__(self, cards: list[int]):
        self._q: queue.Queue[int] = queue.Queue()
        for c in cards:
            self._q.put(int(c))

    def acquire(self) -> int:
        return self._q.get()

    def release(self, card: int) -> None:
        self._q.put(card)


class RSIOrchestrator:
    def __init__(self, cfg: dict, method: str):
        self.cfg = cfg
        self.method = method
        self.data_root = cfg["data_root"]
        self.run_root = Path(cfg["output_root"]) / cfg["run_name"] / method
        ensure_dir(self.run_root)
        self.cards = cfg.get("cards_by_method", {}).get(method, cfg.get("cards", list(range(1, 16))))
        self.eval_cards = cfg.get("eval_cards_by_method", {}).get(method, cfg.get("eval_cards", self.cards))
        self.card_pool = CardPool(self.cards)
        self.base_model = cfg["base_model"]
        self.train_tasks = cfg.get("train_tasks", ["chemcotbench_mol_edit", "aime25"])
        self.blind_tasks = cfg.get("blind_tasks", ["panorama_pi4pc"])
        self.seed = int(cfg.get("seed", 42))
        self.generations = int(cfg.get("generations", 2))
        self.crossgen_enabled = bool(cfg.get("crossgen_enabled", True))
        self.budget = cfg.get("budget", {})
        self.task_cfgs = cfg.get("tasks", {})
        self.ledger_path = self.run_root / "ledger.json"
        self.ledger = BayesianLedger.load(str(self.ledger_path))
        self.ledger_lock = threading.Lock()
        self.coach_lock = threading.Lock()
        self.coach: LLMCoach | None = None
        self.coach_model_tag: str | None = None
        self._summary_cache: dict[str, dict] = {}
        self._eval_cache: dict[str, dict] = {}

    # ------------------------------------------------------------- helpers
    def task_cfg(self, task_name: str) -> dict:
        return self.task_cfgs.get(task_name, {})

    def eval_size_for(self, task_name: str, key: str, default: int) -> int:
        ecfg = self.task_cfg(task_name).get("eval_sizes", {})
        if key in ecfg:
            return int(ecfg[key])
        return int(self.budget.get(key, default))

    def base_plans(self, task_name: str) -> tuple[dict, dict]:
        tcfg = self.task_cfg(task_name)
        dp = clamp_data_plan({**DEFAULT_DATA_PLAN, **tcfg.get("data_plan", {})}, task_name)
        tp = clamp_train_plan({**DEFAULT_TRAIN_PLAN, **tcfg.get("train_plan", {})}, task_name)
        return dp, tp

    def task_summary(self, task_name: str) -> dict:
        if task_name not in self._summary_cache:
            tcfg = self.task_cfg(task_name)
            self._summary_cache[task_name] = dataset_summary(task_name, self.data_root, **tcfg.get("summary_kwargs", {}))
        return self._summary_cache[task_name]

    def run_job(self, module: str, spec: dict, out_dir: Path, result_key: str = "result.json") -> dict:
        out_dir = ensure_dir(out_dir)
        spec_path = out_dir / "spec.json"
        save_json(spec, spec_path)
        log_path = out_dir / "job.log"
        card = self.card_pool.acquire()
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(card)
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = str(REPO_ROOT) + ((":" + existing) if existing else "")
            cmd = [sys.executable, "-m", module, "--spec", str(spec_path)]
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                tail = ""
                try:
                    tail = "\n".join(Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()[-40:])
                except Exception:
                    pass
                raise RuntimeError(f"job failed ({module}, exit={proc.returncode}, card={card}): {out_dir}\n{tail}")
            res = load_json(out_dir / result_key)
            if res is None:
                raise RuntimeError(f"job produced no {result_key}: {out_dir}")
            res["_card"] = card
            return res
        finally:
            self.card_pool.release(card)

    def run_dist_eval_job(self, spec: dict, out_dir: Path, result_key: str = "result.json") -> dict:
        """Run one eval job across all eval_cards with torchrun data-parallel shards."""
        out_dir = ensure_dir(out_dir)
        run_id = f"{self.method}_{int(time.time() * 1000)}"
        spec = dict(spec)
        spec["distributed_eval"] = True
        spec["dist_run_id"] = run_id
        spec_path = out_dir / "spec.json"
        save_json(spec, spec_path)
        log_path = out_dir / "job.log"
        cards = [int(c) for c in self.eval_cards]
        with socket.socket() as _s:
            _s.bind(("127.0.0.1", 0))
            port = int(_s.getsockname()[1])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(c) for c in cards)
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(REPO_ROOT) + ((":" + existing) if existing else "")
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(cards)}",
            f"--master_port={port}",
            "-m",
            "bayesian_rsi.experiment",
            "--spec",
            str(spec_path),
        ]
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = ""
            try:
                tail = "\n".join(Path(log_path).read_text(encoding="utf-8", errors="ignore").splitlines()[-60:])
            except Exception:
                pass
            raise RuntimeError(f"dist eval job failed (exit={proc.returncode}, cards={cards}): {out_dir}\n{tail}")
        res = load_json(out_dir / result_key)
        if res is None:
            raise RuntimeError(f"dist eval job produced no {result_key}: {out_dir}")
        res["_cards"] = cards
        return res

    # -------------------------------------------------------- model / eval
    def load_coach(self, model_path: str, tag: str) -> None:
        if self.coach_model_tag == tag and self.coach is not None:
            return
        # unload previous
        if self.coach is not None:
            del self.coach
            self.coach = None
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        from .inference import load_model, load_tokenizer

        t0 = time.time()
        device = self.cfg.get("coach_device", "cuda:0")
        print(f"[{self.method}] loading coach {tag} from {model_path} on {device}", flush=True)
        tok = load_tokenizer(model_path, padding_side="left")
        model = load_model(model_path, device=device, for_training=False)
        self.coach = LLMCoach(model, tok, device=device)
        self.coach_model_tag = tag
        print(f"[{self.method}] coach loaded in {time.time() - t0:.1f}s", flush=True)

    def eval_model_stage(self, model_path: str, model_tag: str, t: int, include_probe: bool) -> dict:
        """Evaluate a model snapshot on validation/test splits for all tasks (parallel jobs)."""
        stage_dir = self.run_root / "eval" / f"gen{t}_{model_tag}"
        ensure_dir(stage_dir)
        cache_path = stage_dir / "eval_summary.json"
        cached = load_json(cache_path)
        if cached:
            return cached
        specs = []
        for task_name in self.train_tasks:
            val_n = self.eval_size_for(task_name, "eval_val_size", 12)
            test_n = self.eval_size_for(task_name, "eval_test_size", 12)
            probe_n = self.eval_size_for(task_name, "probe_eval_size", 6)
            specs.append(
                {
                    "key": f"{task_name}|validation|{val_n}",
                    "task": task_name,
                    "split": "validation",
                    "n": val_n,
                }
            )
            specs.append(
                {
                    "key": f"{task_name}|test|{test_n}",
                    "task": task_name,
                    "split": "test",
                    "n": test_n,
                }
            )
            if include_probe:
                specs.append(
                    {
                        "key": f"{task_name}|validation|{probe_n}",
                        "task": task_name,
                        "split": "validation",
                        "n": probe_n,
                    }
                )
        for task_name in self.blind_tasks:
            blind_val_n = self.eval_size_for(task_name, "blind_val_size", 8)
            blind_test_n = self.eval_size_for(task_name, "blind_test_size", 8)
            specs.append(
                {
                    "key": f"{task_name}|validation|{blind_val_n}",
                    "task": task_name,
                    "split": "validation",
                    "n": blind_val_n,
                }
            )
            specs.append(
                {
                    "key": f"{task_name}|test|{blind_test_n}",
                    "task": task_name,
                    "split": "test",
                    "n": blind_test_n,
                }
            )
            coach_n = self.task_cfg(task_name).get("eval_sizes", {}).get("blind_coach_val_size")
            if coach_n is not None and int(coach_n) != int(blind_val_n):
                specs.append(
                    {
                        "key": f"{task_name}|validation|{int(coach_n)}",
                        "task": task_name,
                        "split": "validation",
                        "n": int(coach_n),
                    }
                )

        def build_spec(s):
            out_dir = stage_dir / s["key"].replace("|", "__")
            spec = {
                "job_id": f"{self.method}_{model_tag}_{s['key']}",
                "mode": "eval_only",
                "task": s["task"],
                "model_path": model_path,
                "data_root": self.data_root,
                "output_dir": str(out_dir),
                "eval_split": s["split"],
                "eval_size": s["n"],
                "eval_seed": self.seed,
                "device": "cuda:0",
                "eval_loader_kwargs": self.task_cfg(s["task"]).get("eval_loader_kwargs", {}),
                **{k: v for k, v in self.task_cfg(s["task"]).get("gen_overrides", {}).items() if k != "batch_size" or True},
            }
            return out_dir, spec

        def run_one(s):
            out_dir, spec = build_spec(s)
            cached_res = load_json(out_dir / "result.json")
            if (
                cached_res
                and cached_res.get("mode") == "eval_only"
                and cached_res.get("task") == spec["task"]
                and cached_res.get("eval_split") == spec.get("eval_split")
                and int(cached_res.get("eval_size", -1)) == int(spec.get("eval_size", -1))
                and cached_res.get("model_path") == spec["model_path"]
            ):
                return s["key"], cached_res
            return s["key"], self.run_job("bayesian_rsi.experiment", spec, out_dir)

        results = {}
        small_specs = []
        dist_specs = []
        for s in specs:
            use_dist = bool(self.task_cfg(s["task"]).get("eval_use_torchrun", False)) and len(self.eval_cards) > 1
            (dist_specs if use_dist else small_specs).append(s)
        if small_specs:
            with ThreadPoolExecutor(max_workers=min(len(small_specs), max(1, len(self.cards)))) as ex:
                for key, res in ex.map(run_one, small_specs):
                    results[key] = {
                        "score": res["metrics"]["score"],
                        "metric": res["metrics"]["metric_name"],
                        "error_tags": res["metrics"].get("error_tags", {}),
                        "n": res["eval_size"],
                        "wall_s": res.get("wall_s"),
                    }
        for s in dist_specs:
            out_dir, spec = build_spec(s)
            res = self.run_dist_eval_job(spec, out_dir)
            results[s["key"]] = {
                "score": res["metrics"]["score"],
                "metric": res["metrics"]["metric_name"],
                "error_tags": res["metrics"].get("error_tags", {}),
                "n": res["eval_size"],
                "wall_s": res.get("wall_s"),
            }
        summary = {
            "model_tag": model_tag,
            "model_path": model_path,
            "gen": t,
            "evals": results,
            "timestamp": now_iso(),
        }
        save_json(summary, cache_path)
        print(f"[{self.method}] eval stage gen{t}_{model_tag} done: { {k: v['score'] for k, v in results.items()} }", flush=True)
        return summary

    # ----------------------------------------------------- experiment runner
    def _experiment_spec(self, job_id: str, task_name: str, model_path: str, dp: dict, tp: dict, out_dir: Path, mode: str, eval_size_override: int | None = None) -> dict:
        tcfg = self.task_cfg(task_name)
        return {
            "job_id": job_id,
            "mode": mode,
            "task": task_name,
            "model_path": model_path,
            "data_root": self.data_root,
            "output_dir": str(out_dir),
            "data_plan": dp,
            "train_plan": tp,
            "eval_split": "validation",
            "eval_size": int(eval_size_override) if eval_size_override is not None else self.eval_size_for(task_name, "eval_val_size", 12),
            "probe_eval_size": self.eval_size_for(task_name, "probe_eval_size", 6),
            "eval_seed": self.seed,
            "seed": self.seed,
            "device": "cuda:0",
            "eval_loader_kwargs": tcfg.get("eval_loader_kwargs", {}),
            **{k: v for k, v in tcfg.get("gen_overrides", {}).items() if k not in ("timeout",)},
        }

    def run_full_experiment(self, task_name: str, model_path: str, dp: dict, tp: dict, out_dir: Path, kind: str = "full", eval_size_override: int | None = None) -> dict:
        spec = self._experiment_spec(f"{task_name}_{out_dir.name}", task_name, model_path, dp, tp, out_dir, "full", eval_size_override=eval_size_override)
        return self.run_job("bayesian_rsi.experiment", spec, out_dir)

    def run_probe_experiment(self, task_name: str, model_path: str, dp: dict, tp: dict, out_dir: Path) -> dict:
        spec = self._experiment_spec(f"{task_name}_{out_dir.name}", task_name, model_path, dp, tp, out_dir, "probe")
        return self.run_job("bayesian_rsi.experiment", spec, out_dir)

    # ------------------------------------------------------- task loops
    def explore_heuristic_task(self, task_name: str, model_path: str, model_tag: str, t: int, baseline_scores: dict) -> dict:
        task = get_task(task_name)
        base_dp, base_tp = self.base_plans(task_name)
        summary = self.task_summary(task_name)
        eval_val_n = self.eval_size_for(task_name, "eval_val_size", 12)
        bkey = f"{task_name}|validation|{eval_val_n}"
        binfo = baseline_scores.get(bkey, {})
        best_score = float(binfo.get("score", 0.0))
        history: list[dict] = [
            {
                "task": task.name,
                "index": "base",
                "kind": "baseline",
                "changes": {},
                "score": best_score,
                "score_before": best_score,
                "delta": 0.0,
                "error_tags": binfo.get("error_tags", {}),
                "metrics": {"score": best_score, "metric_name": binfo.get("metric")},
                "note": "M_t zero-shot baseline (no adaptation yet)",
            }
        ]
        n_full = int(self.budget.get("full_experiments_per_task", 2))
        task_dir = self.run_root / f"gen{t}" / "tasks" / task_name
        ensure_dir(task_dir)
        for i in range(n_full):
            exp_dir = task_dir / f"exp{i:02d}_heuristic"
            with self.coach_lock:
                assert self.coach is not None
                proposal = self.coach.propose_heuristic(task, summary, history, base_dp, base_tp, seed=self.seed + 100 * t + i)
            dp, tp = proposal["data_plan"], proposal["train_plan"]
            res = self.run_full_experiment(task_name, model_path, dp, tp, exp_dir)
            score = float(res["metrics"]["score"])
            delta = score - best_score
            improved = delta > 1e-6
            with self.ledger_lock:
                for factor, value in proposal.get("changes", {}).items():
                    if factor in FACTOR_SPACE:
                        self.ledger.update(factor, task.name, improved=delta > 0, delta=delta, source="full", meta={"value": str(value)})
                self.ledger.save(str(self.ledger_path))
            rec = {
                "task": task.name,
                "index": i,
                "kind": "full",
                "changes": proposal.get("changes", {}),
                "score": score,
                "score_before": best_score,
                "delta": delta,
                "metrics": res["metrics"],
                "error_tags": res["metrics"].get("error_tags", {}),
                "coach_prompt": "",  # filled below if available
                "coach_raw_output": proposal.get("raw_output", ""),
                "hypothesis": proposal.get("hypothesis", ""),
                "reason": proposal.get("reason", ""),
                "plan": {"data_plan": dp, "train_plan": tp},
                "output_dir": str(exp_dir),
                "adapter_path": res.get("adapter_path"),
                "wall_s": res.get("total_wall_s"),
                "probe_validated": bool(improved),
                "posterior_success": 0.0,
                "evidence_level": "heuristic",
                "note": "bundled heuristic changes",
            }
            # Save actual prompt used by re-running prompt construction? Store proposal prompt from coach helper
            rec["coach_prompt"] = proposal.get("prompt", "")
            if improved:
                best_score = score
            history.append(rec)
            save_json(history, task_dir / "history.json")
            print(f"[{self.method}][gen{t}][{task_name}] exp{i} score={score:.2f} delta={delta:+.2f} best={best_score:.2f} changes={rec['changes']}", flush=True)
        return {"task": task.name, "history": history, "best_score": best_score}

    def explore_bayesian_task(self, task_name: str, model_path: str, model_tag: str, t: int, baseline_scores: dict) -> dict:
        task = get_task(task_name)
        base_dp, base_tp = self.base_plans(task_name)
        summary = self.task_summary(task_name)
        val_n = self.eval_size_for(task_name, "eval_val_size", 12)
        probe_n = self.eval_size_for(task_name, "probe_eval_size", 6)
        base_val_score = float(baseline_scores.get(f"{task_name}|validation|{val_n}", {}).get("score", 0.0))
        base_probe_score = float(baseline_scores.get(f"{task_name}|validation|{probe_n}", {}).get("score", base_val_score))
        max_probes = int(self.budget.get("max_probes_per_task", 2))
        n_full = int(self.budget.get("full_experiments_per_task", 2))
        max_mopen = int(self.budget.get("mopen_triggers_per_task", 1))
        task_dir = self.run_root / f"gen{t}" / "tasks" / task_name
        ensure_dir(task_dir)
        bval = baseline_scores.get(f"{task_name}|validation|{val_n}", {})
        history: list[dict] = [
            {
                "task": task.name,
                "index": "base",
                "kind": "baseline",
                "changes": {},
                "score": base_val_score,
                "score_before": base_val_score,
                "delta": 0.0,
                "error_tags": bval.get("error_tags", {}),
                "metrics": {"score": base_val_score, "metric_name": bval.get("metric")},
                "note": "M_t zero-shot baseline (no adaptation yet)",
            }
        ]
        best_score = base_val_score
        # 1. suspect list
        with self.ledger_lock:
            ledger_summary = self.ledger.summary(task.name)
        with self.coach_lock:
            assert self.coach is not None
            suspect_res = self.coach.propose_suspects(
                task, summary, history, base_dp, base_tp, ledger_summary, seed=self.seed + 100 * t + 7
            )
        suspects = suspect_res["suspects"]
        belief = HypothesisBelief(suspects, self.ledger, task=task.name)
        save_json({"suspects": suspects, "raw_output": suspect_res.get("raw_output", "")}, task_dir / "suspects.json")
        # 2. BED probes
        probe_done = 0
        probed: set[int] = set()
        probe_validated_factors: set[str] = set()
        while probe_done < max_probes and len(probed) < len(suspects) and belief.entropy > 0.85:
            idx, info = select_probe(belief, self.ledger, task.name, probed_indices=probed)
            if idx in probed:
                break
            suspect = belief.suspects[idx]
            pd_dp, pd_tp = make_probe_plan(base_dp, base_tp, suspect["factor"], suspect["value"])
            exp_dir = task_dir / f"probe{probe_done:02d}_{suspect['factor'].replace('.', '_')}"
            res = self.run_probe_experiment(task_name, model_path, pd_dp, pd_tp, exp_dir)
            p_score = float(res["metrics"]["score"])
            p_delta = p_score - base_probe_score
            improved = p_delta > 1e-6
            probed.add(idx)
            probe_done += 1
            if improved:
                probe_validated_factors.add(suspect["factor"])
            belief.update_from_outcome(idx, improved)
            with self.ledger_lock:
                self.ledger.update(suspect["factor"], task.name, improved=improved, delta=p_delta, source="probe", meta={"value": str(suspect["value"])})
                self.ledger.save(str(self.ledger_path))
            rec = {
                "task": task.name,
                "index": f"p{probe_done - 1}",
                "kind": "probe",
                "factor": suspect["factor"],
                "value": suspect["value"],
                "changes": {suspect["factor"]: suspect["value"]},
                "score": p_score,
                "score_before": base_probe_score,
                "delta": p_delta,
                "metrics": res["metrics"],
                "error_tags": res["metrics"].get("error_tags", {}),
                "coach_prompt": "",
                "coach_raw_output": suspect_res.get("raw_output", ""),
                "hypothesis": suspect.get("hypothesis", ""),
                "plan": {"data_plan": pd_dp, "train_plan": pd_tp},
                "output_dir": str(exp_dir),
                "adapter_path": res.get("adapter_path"),
                "wall_s": res.get("total_wall_s"),
                "probe_validated": bool(improved),
                "posterior_success": round(float(belief.probs[idx]), 4),
                "evidence_level": "probe",
                "bed_info": info,
                "note": f"BED probe of {suspect['factor']}",
            }
            history.append(rec)
            save_json(history, task_dir / "history.json")
            print(f"[{self.method}][gen{t}][{task_name}] probe{probe_done - 1} {suspect['factor']}={suspect['value']} score={p_score:.2f} delta={p_delta:+.2f} eig={info.get('eig')} belief={[round(p,3) for p in belief.probs]}", flush=True)

        # 3. MAP hypothesis full run
        map_idx = belief.map_index
        winner = belief.suspects[map_idx]
        winner_factor, winner_value = winner["factor"], winner["value"]
        win_dp, win_tp = apply_factor(base_dp, base_tp, winner_factor, winner_value)
        win_dp, win_tp = clamp_data_plan(win_dp), clamp_train_plan(win_tp)
        observations = []
        last_delta = 0.0
        for j in range(n_full):
            if j == 0:
                dp, tp = win_dp, win_tp
                changes = {winner_factor: winner_value}
                evidence_note = f"MAP suspect {winner['id']}: {winner.get('hypothesis', '')[:120]}"
                ev_level = "probe_confirmed" if winner_factor in probe_validated_factors else "posterior_map"
            else:
                observations.append(
                    {
                        "x": encode_point(dp, tp),
                        "score": score,
                        "cost": float(tp["num_steps"]) * float(dp["max_samples"]),
                    }
                )
                bo_dp, bo_tp, bo_info = propose_bo_point(
                    observations,
                    base_data=win_dp,
                    base_train=win_tp,
                    seed=self.seed + 100 * t + j,
                )
                dp, tp = clamp_data_plan(bo_dp), clamp_train_plan(bo_tp)
                changes = diff_plans(win_dp, win_tp, dp, tp)
                evidence_note = f"GP-BO trial {j - 1} EI={bo_info.get('expected_improvement')}"
                ev_level = "bo"
            exp_dir = task_dir / f"exp{j:02d}_{'map' if j == 0 else 'bo'}"
            res = self.run_full_experiment(task_name, model_path, dp, tp, exp_dir)
            score = float(res["metrics"]["score"])
            delta = score - best_score
            improved = delta > 1e-6
            last_delta = delta
            with self.ledger_lock:
                if winner_factor in FACTOR_SPACE and j == 0:
                    self.ledger.update(winner_factor, task.name, improved=delta > 0, delta=delta, source="full", meta={"value": str(winner_value)})
                for f, v in changes.items():
                    if f in FACTOR_SPACE and f != winner_factor:
                        self.ledger.update(f, task.name, improved=delta > 0, delta=delta, source="full", meta={"value": str(v)})
                self.ledger.save(str(self.ledger_path))
            post_mean = None
            with self.ledger_lock:
                if winner_factor in FACTOR_SPACE:
                    post_mean, _ = self.ledger.posterior_effect(winner_factor, task.name)
            # record recorded prompt? Coach suspects prompt stored in suspects.json; use compact prompt for SFT
            rec = {
                "task": task.name,
                "index": j,
                "kind": "full",
                "factor": winner_factor if j == 0 else "bo",
                "value": winner_value if j == 0 else None,
                "changes": changes,
                "score": score,
                "score_before": best_score,
                "delta": delta,
                "metrics": res["metrics"],
                "error_tags": res["metrics"].get("error_tags", {}),
                "coach_prompt": self._build_trajectory_prompt(task_name, winner, history, j),
                "coach_raw_output": json.dumps(
                    {
                        "hypothesis": winner.get("hypothesis", ""),
                        "factor": winner_factor,
                        "value": winner_value,
                        "changes": changes,
                    }
                ),
                "hypothesis": winner.get("hypothesis", ""),
                "plan": {"data_plan": dp, "train_plan": tp},
                "output_dir": str(exp_dir),
                "adapter_path": res.get("adapter_path"),
                "wall_s": res.get("total_wall_s"),
                "probe_validated": winner_factor in probe_validated_factors,
                "posterior_success": round(float(belief.probs[map_idx]), 4),
                "evidence_level": ev_level,
                "note": evidence_note,
            }
            if improved:
                best_score = score
            history.append(rec)
            save_json(history, task_dir / "history.json")
            print(f"[{self.method}][gen{t}][{task_name}] full{j} score={score:.2f} delta={delta:+.2f} best={best_score:.2f} changes={changes}", flush=True)

        # 4. M-open trigger if BO plateaued and residual exists
        tried: list[str] = []
        mopen_done = 0
        while mopen_done < max_mopen and last_delta <= float(self.budget.get("mopen_epsilon", 0.5)):
            with self.coach_lock:
                assert self.coach is not None
                mo = self.coach.propose_mopen(task, history, tried, base_dp, base_tp, seed=self.seed + 300 * t + mopen_done)
            mech = mo.get("mechanism")
            if not mech:
                break
            tried.append(mech)
            mopen_done += 1
            dp, tp = mo["data_plan"], mo["train_plan"]
            changes = {k: v for k, v in mo.get("apply", {}).items() if k != "crossgen.anchor_ratio"}
            exp_dir = task_dir / f"mopen{mopen_done - 1:02d}_{mech}"
            res = self.run_full_experiment(task_name, model_path, dp, tp, exp_dir)
            score = float(res["metrics"]["score"])
            delta = score - best_score
            improved = delta > 1e-6
            with self.ledger_lock:
                for f, v in changes.items():
                    if f in FACTOR_SPACE:
                        self.ledger.update(f, task.name, improved=delta > 0, delta=delta, source="full", meta={"mechanism": mech})
                self.ledger.save(str(self.ledger_path))
            rec = {
                "task": task.name,
                "index": f"m{mopen_done - 1}",
                "kind": "full",
                "factor": "mopen",
                "value": mech,
                "changes": changes,
                "score": score,
                "score_before": best_score,
                "delta": delta,
                "metrics": res["metrics"],
                "error_tags": res["metrics"].get("error_tags", {}),
                "coach_prompt": "",
                "coach_raw_output": mo.get("raw_output", ""),
                "hypothesis": mo.get("reason", ""),
                "plan": {"data_plan": dp, "train_plan": tp},
                "output_dir": str(exp_dir),
                "adapter_path": res.get("adapter_path"),
                "wall_s": res.get("total_wall_s"),
                "probe_validated": bool(improved),
                "posterior_success": 0.0,
                "evidence_level": "mopen",
                "note": f"M-open mechanism {mech}: {mo.get('reason', '')[:120]}",
            }
            if improved:
                best_score = score
                last_delta = delta
            history.append(rec)
            save_json(history, task_dir / "history.json")
            print(f"[{self.method}][gen{t}][{task_name}] mopen {mech} score={score:.2f} delta={delta:+.2f} best={best_score:.2f}", flush=True)
            if improved:
                break
        return {"task": task.name, "history": history, "best_score": best_score}

    def _build_trajectory_prompt(self, task_name: str, winner: dict, history: list[dict], index: int) -> str:
        """Compact prompt+response pair used to distil validated coaching decisions into M_{t+1}."""
        task = get_task(task_name)
        summary = self.task_summary(task_name)
        lines = [
            f"Task: {task.name} | Scenario: {task.scenario}",
            f"Benchmark: {task.benchmark_description}",
            f"Raw data: {summary.get('raw_examples_scanned')} examples, subtasks={json.dumps(summary.get('subtasks', {}))}",
            f"Error-tag summary: {json.dumps(task_error_summary(history), ensure_ascii=False)}",
            f"Recent results: " + " | ".join(
                f"{h.get('factor', h.get('kind'))}->{h.get('score', 0):.1f}" for h in history[-4:]
            ),
            f"You are Bayesian-RSI's coach. Choose a single-factor intervention.",
            f"Decision: apply {winner['factor']} = {json.dumps(winner['value'])}",
            f"Hypothesis: {winner.get('hypothesis', '')}",
            f"Rationale: {winner.get('rationale', '')}",
        ]
        return "\n".join(lines)

    # ------------------------------------------------- blind coaching probe
    def blind_coach_probe(self, t: int, model_path: str, model_tag: str, blind_base: dict) -> dict:
        results = {}
        for task_name in self.blind_tasks:
            try:
                task = get_task(task_name)
                base_dp, base_tp = self.base_plans(task_name)
                summary = self.task_summary(task_name)
                with self.coach_lock:
                    assert self.coach is not None
                    proposal = self.coach.propose_heuristic(task, summary, [], base_dp, base_tp, seed=self.seed + 500 * t)
                dp, tp = proposal["data_plan"], proposal["train_plan"]
                # keep the blind coaching probe affordable on long-context PI4PC prompts
                dp["max_samples"] = min(int(dp["max_samples"]), int(self.budget.get("blind_max_samples_cap", 64)))
                tp["num_steps"] = min(int(tp["num_steps"]), int(self.budget.get("blind_max_steps_cap", 16)))
                tp["max_seq_len"] = min(int(tp["max_seq_len"]), int(self.budget.get("blind_max_seq_len_cap", 1024)))
                tp["batch_size"] = min(int(tp["batch_size"]), 1)
                tp["grad_accum"] = max(int(tp["grad_accum"]), 2)
                exp_dir = self.run_root / f"gen{t}" / "blind_coach" / task_name
                bvn_eval = self.eval_size_for(task_name, "blind_val_size", 8)
                bcv_eval = self.eval_size_for(task_name, "blind_coach_val_size", bvn_eval)
                res = self.run_full_experiment(task_name, model_path, dp, tp, exp_dir, eval_size_override=bcv_eval)
                bvn = bcv_eval
                base_score = blind_base.get(f"{task_name}|validation|{bvn}", {}).get("score", 0.0)
                results[task_name] = {
                    "score": float(res["metrics"]["score"]),
                    "baseline_score": base_score,
                    "delta": float(res["metrics"]["score"]) - float(base_score),
                    "changes": proposal.get("changes", {}),
                    "error_tags": res["metrics"].get("error_tags", {}),
                    "output_dir": str(exp_dir),
                    "wall_s": res.get("total_wall_s"),
                }
                print(f"[{self.method}][gen{t}] blind_coach {task_name} score={results[task_name]['score']:.2f} delta={results[task_name]['delta']:+.2f} changes={proposal.get('changes')}", flush=True)
            except Exception as e:
                results[task_name] = {"error": str(e), "output_dir": str(self.run_root / f"gen{t}" / "blind_coach" / task_name)}
                print(f"[{self.method}][gen{t}] blind_coach {task_name} FAILED: {e}", flush=True)
        return results

    # ------------------------------------------------------------ generation
    def run_generation(self, t: int, model_path: str, model_tag: str) -> dict:
        print(f"\n===== [{self.method}] generation {t} model={model_tag} ({model_path}) =====", flush=True)
        eval_summary = self.eval_model_stage(model_path, model_tag, t, include_probe=(self.method == "bayesian"))
        baseline_scores = eval_summary["evals"]
        # blind coaching probe uses the same coach model
        self.load_coach(model_path, model_tag)
        blind_coach = {}
        if self.cfg.get("run_blind_coach", True) and self.blind_tasks:
            try:
                blind_coach = self.blind_coach_probe(t, model_path, model_tag, baseline_scores)
            except Exception as e:
                print(f"[{self.method}][gen{t}] blind coach probe failed: {e}\n{traceback.format_exc()}", flush=True)
        # explore all train tasks concurrently (coach calls serialized by lock; jobs use different cards)
        task_results: dict[str, dict] = {}

        def worker(task_name: str):
            try:
                if self.method == "bayesian":
                    return task_name, self.explore_bayesian_task(task_name, model_path, model_tag, t, baseline_scores)
                return task_name, self.explore_heuristic_task(task_name, model_path, model_tag, t, baseline_scores)
            except Exception as e:
                print(f"[{self.method}][gen{t}][{task_name}] ERROR: {e}\n{traceback.format_exc()}", flush=True)
                return task_name, {"task": task_name, "error": str(e), "history": [], "best_score": None}

        with ThreadPoolExecutor(max_workers=max(1, len(self.train_tasks))) as ex:
            for task_name, res in ex.map(worker, self.train_tasks):
                task_results[task_name] = res
        all_history: list[dict] = []
        for tr in task_results.values():
            all_history.extend(tr.get("history", []))
        save_json(all_history, self.run_root / f"gen{t}" / "all_history.json")
        gen_summary = {
            "gen": t,
            "model_tag": model_tag,
            "model_path": model_path,
            "eval": eval_summary,
            "blind_coach": blind_coach,
            "task_results": {k: {"best_score": v.get("best_score"), "history": v.get("history", []), "error": v.get("error")} for k, v in task_results.items()},
        }
        save_json(gen_summary, self.run_root / f"gen{t}" / "gen_summary.json")
        return gen_summary

    def _eval_candidate_test(self, task_name: str, model_path: str, adapter_path: str | None, out_dir: Path) -> dict:
        out_dir = ensure_dir(out_dir)
        test_n = self.eval_size_for(task_name, "eval_test_size", 12)
        cached = load_json(out_dir / "result.json")
        if (
            cached
            and cached.get("mode") == "eval_only"
            and cached.get("task") == task_name
            and cached.get("eval_split") == "test"
            and int(cached.get("eval_size", -1)) == int(test_n)
            and cached.get("model_path") == model_path
        ):
            return cached
        tcfg = self.task_cfg(task_name)
        spec = {
            "job_id": f"{self.method}_{task_name}_best_test",
            "mode": "eval_only",
            "task": task_name,
            "model_path": model_path,
            "adapter_path": adapter_path,
            "data_root": self.data_root,
            "output_dir": str(out_dir),
            "eval_split": "test",
            "eval_size": test_n,
            "eval_seed": self.seed,
            "device": "cuda:0",
            "eval_loader_kwargs": tcfg.get("eval_loader_kwargs", {}),
            **{k: v for k, v in tcfg.get("gen_overrides", {}).items() if k != "timeout"},
        }
        return self.run_job("bayesian_rsi.experiment", spec, out_dir)

    def finalize_task_selection(self, gen_summary: dict) -> dict:
        """FT-Dojo style: select each task's best validation model, then evaluate it once on held-out test."""
        evals = gen_summary.get("eval", {}).get("evals", {})
        selected: dict[str, dict] = {}
        for task_name in self.train_tasks:
            val_n = self.eval_size_for(task_name, "eval_val_size", 12)
            test_n = self.eval_size_for(task_name, "eval_test_size", 12)
            base_val = evals.get(f"{task_name}|validation|{val_n}", {})
            base_test = evals.get(f"{task_name}|test|{test_n}", {})
            base_val_s = float(base_val.get("score", float("nan")))
            base_test_s = float(base_test.get("score", float("nan")))
            hist = gen_summary.get("task_results", {}).get(task_name, {}).get("history", [])
            fulls = [h for h in hist if h.get("kind") == "full" and h.get("adapter_path")]
            fulls.sort(key=lambda h: (-float(h.get("score", 0.0)), -float(h.get("delta", 0.0))))
            chosen = None
            if fulls and float(fulls[0].get("score", -1.0)) > base_val_s + 1e-9:
                chosen = fulls[0]
            if chosen is not None:
                out_dir = self.run_root / "final" / "best_test" / task_name
                res = self._eval_candidate_test(task_name, self.base_model, chosen["adapter_path"], out_dir)
                best_test_s = float(res["metrics"]["score"])
                best_test_source = "finetuned"
                artifact = str(out_dir / "result.json")
            else:
                best_test_s = base_test_s
                best_test_source = "baseline"
                artifact = str(self.run_root / "eval" / f"gen{gen_summary.get('gen', 0)}_{gen_summary.get('model_tag', 'M0')}" / f"{task_name}__test__{test_n}" / "result.json")
            rec = {
                "task": task_name,
                "validation_size": val_n,
                "test_size": test_n,
                "metric": (base_test or base_val).get("metric"),
                "baseline_val": base_val_s,
                "baseline_test": base_test_s,
                "best_val": float(chosen["score"]) if chosen else base_val_s,
                "best_test": best_test_s,
                "val_delta": round((float(chosen["score"]) if chosen else base_val_s) - base_val_s, 4),
                "test_delta": round(best_test_s - base_test_s, 4) if best_test_s == best_test_s and base_test_s == base_test_s else None,
                "selected_source": best_test_source,
                "selected_changes": chosen.get("changes", {}) if chosen else {},
                "selected_hypothesis": chosen.get("hypothesis", "") if chosen else "",
                "selected_evidence_level": chosen.get("evidence_level", "") if chosen else "baseline",
                "selected_adapter_path": chosen.get("adapter_path") if chosen else None,
                "selected_experiment_dir": chosen.get("output_dir") if chosen else None,
                "test_result_path": artifact,
            }
            selected[task_name] = rec
            print(
                f"[{self.method}][final] {task_name}: base(val={base_val_s:.2f}, test={base_test_s:.2f}) "
                f"-> best(val={rec['best_val']:.2f}, test={best_test_s:.2f}, source={best_test_source}) "
                f"changes={rec['selected_changes']}",
                flush=True,
            )
        out = {"method": self.method, "timestamp": now_iso(), "tasks": selected}
        save_json(out, self.run_root / "final_selection.json")
        return out

    def run_mopd_crossgen(self, cg_spec: dict, cg_dir: Path) -> dict:
        """Run two-stage MOPD crossgen: parallel rollout/teacher scoring, then student distillation."""
        from .experiment import TASK_GEN_DEFAULTS

        mopd_cfg = {**DEFAULT_MOPD_CONFIG, **self.cfg.get("mopd", {})}
        # merge nested dicts so partial config overrides don't drop defaults
        for k in ("loss_weights", "batch_mix"):
            merged = dict(DEFAULT_MOPD_CONFIG[k])
            merged.update((self.cfg.get("mopd", {}) or {}).get(k, {}) or {})
            mopd_cfg[k] = merged
        if int(mopd_cfg.get("refresh_rounds", 1) or 1) != 1:
            print(
                f"[{self.method}] warning: MOPD refresh_rounds={mopd_cfg.get('refresh_rounds')} is not implemented in v1; using 1 round",
                flush=True,
            )
        task_teachers = cg_spec.get("task_teachers", [])
        if not task_teachers:
            raise RuntimeError(f"MOPD crossgen has no task teachers for {cg_dir}")
        train_plan = cg_spec["train_plan"]
        max_seq_len = int(train_plan.get("max_seq_len", 768))
        prompts_per_task = int(mopd_cfg.get("prompts_per_task", 384))
        shards_per_task = max(1, int(mopd_cfg.get("shards_per_task", 1)))
        top_k = int(mopd_cfg.get("teacher_top_k", 32))
        distill_temperature = float(mopd_cfg.get("distill_temperature", 1.0))
        rollout_specs = []
        for entry in task_teachers:
            task_name = entry["task"]
            tcfg = self.task_cfg(task_name)
            gen_overrides = tcfg.get("gen_overrides", {})
            default_gen = TASK_GEN_DEFAULTS.get(task_name, {"max_new_tokens": 256, "eval_batch_size": 4})
            max_new_tokens = int(mopd_cfg.get("rollout_max_new_tokens") or gen_overrides.get("max_new_tokens") or default_gen.get("max_new_tokens", 256))
            rollout_bs = int(mopd_cfg.get("rollout_batch_size", 4) or 4)
            rollout_bs = max(1, min(rollout_bs, int(gen_overrides.get("batch_size", rollout_bs) or rollout_bs)))
            for shard_idx in range(shards_per_task):
                out_dir = cg_dir / "mopd" / "rollout" / task_name / f"shard_{shard_idx:02d}"
                rollout_specs.append(
                    {
                        "stage": "rollout",
                        "job_id": f"mopd_rollout_{self.method}_g{cg_spec['gen']}_{task_name}_s{shard_idx}",
                        "task": task_name,
                        "student_model": cg_spec["base_model"],
                        "teacher_base_model": cg_spec["base_model"],
                        "teacher_adapter": entry["adapter_path"],
                        "data_path": entry["data_path"],
                        "output_dir": str(out_dir),
                        "max_prompts": prompts_per_task,
                        "shard_index": shard_idx,
                        "num_shards": shards_per_task,
                        "max_seq_len": max_seq_len,
                        "max_new_tokens": max_new_tokens,
                        "rollout_temperature": float(mopd_cfg.get("rollout_temperature", 0.7)),
                        "rollout_top_p": float(mopd_cfg.get("rollout_top_p", 0.9)),
                        "rollout_batch_size": rollout_bs,
                        "teacher_top_k": top_k,
                        "teacher_batch_size": int(mopd_cfg.get("teacher_batch_size", 2)),
                        "distill_temperature": distill_temperature,
                        "seed": int(cg_spec.get("seed", 42)),
                        "device": "cuda:0",
                    }
                )
        print(
            f"[{self.method}][mopd] stage1 rollout: {len(task_teachers)} tasks, "
            f"{len(rollout_specs)} shards, prompts/task={prompts_per_task}",
            flush=True,
        )

        def run_rollout(spec_item: dict) -> dict:
            return self.run_job("bayesian_rsi.mopd", spec_item, Path(spec_item["output_dir"]))

        rollout_results = []
        max_workers = min(len(rollout_specs), max(1, len(self.cards)))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for res in ex.map(run_rollout, rollout_specs):
                rollout_results.append(res)
        trace_paths = [r["trace_path"] for r in rollout_results if int(r.get("n_traces", 0)) > 0]
        if not trace_paths:
            raise RuntimeError(f"MOPD rollout produced no traces in {cg_dir}")
        n_traces = sum(int(r.get("n_traces", 0)) for r in rollout_results)
        print(
            f"[{self.method}][mopd] stage1 done: traces={n_traces}, shards_with_traces={len(trace_paths)}",
            flush=True,
        )

        train_dir = cg_dir / "mopd_train"
        ensure_dir(train_dir)
        train_spec = {
            "stage": "train",
            "job_id": f"mopd_train_{self.method}_g{cg_spec['gen']}",
            "method": self.method,
            "gen": cg_spec["gen"],
            "base_model": cg_spec["base_model"],
            "data_root": cg_spec.get("data_root"),
            "output_root": str(cg_dir),
            "output_dir": str(train_dir),
            "model_output_dir": cg_spec["model_output_dir"],
            "trace_paths": trace_paths,
            "trajectories": cg_spec.get("trajectories", []),
            "gold_paths": cg_spec.get("gold_paths", []),
            "anchor_count": int(cg_spec.get("anchor_count", 64)),
            "anchor_ratio": float(cg_spec.get("anchor_ratio", 0.1)),
            "seed": int(cg_spec.get("seed", 42)),
            "train_plan": train_plan,
            "loss_weights": mopd_cfg["loss_weights"],
            "batch_mix": mopd_cfg["batch_mix"],
            "distill_objective": mopd_cfg.get("distill_objective", "reverse_kl"),
            "distill_temperature": distill_temperature,
            "teacher_top_k": top_k,
            "refresh_rounds": int(mopd_cfg.get("refresh_rounds", 1) or 1),
            "skip_merge": bool(cg_spec.get("skip_merge", False)),
            "device": "cuda:0",
        }
        print(f"[{self.method}][mopd] stage2 train: {n_traces} traces", flush=True)
        cg_res = self.run_job("bayesian_rsi.mopd", train_spec, train_dir, result_key="crossgen_result.json")
        cg_res.setdefault("mopd_stats", {})["rollout"] = [
            {
                "task": r.get("task"),
                "shard_index": r.get("shard_index"),
                "n_traces": r.get("n_traces"),
                "avg_response_tokens": r.get("avg_response_tokens"),
                "wall_s": r.get("wall_s"),
                "teacher_adapter": r.get("teacher_adapter"),
            }
            for r in rollout_results
        ]
        return cg_res

    def run(self) -> dict:
        ensure_dir(self.run_root)
        n_gens = self.generations if self.crossgen_enabled else 1
        start_gen = int(self.cfg.get("resume_from_gen", 0) or 0)
        if start_gen > 0:
            if start_gen >= n_gens:
                raise ValueError(f"resume_from_gen={start_gen} must be < generations={n_gens}")
            existing = load_json(self.run_root / "run_summary.json")
            log = existing if isinstance(existing, dict) else {"method": self.method, "started": now_iso(), "generations": []}
            log.setdefault("method", self.method)
            log.setdefault("started", now_iso())
            log["generations"] = [g for g in log.get("generations", []) if int(g.get("gen", -1)) < start_gen]
            model_paths = [self.base_model] + [str(self.run_root / "models" / f"M{i}") for i in range(1, start_gen + 1)]
            for i in range(1, start_gen + 1):
                if not Path(model_paths[i]).exists():
                    raise FileNotFoundError(f"resume_from_gen={start_gen}: missing model {model_paths[i]}")
            log.pop("finished", None)
            log.pop("stopped_at", None)
            print(f"[{self.method}] resuming from generation {start_gen} ({model_paths[start_gen]})", flush=True)
        else:
            log = {"method": self.method, "started": now_iso(), "generations": []}
            model_paths = [self.base_model]
        # FT-Dojo aligned mode: no cross-generation weight merge; one independent per-task loop.
        for t in range(start_gen, n_gens):
            model_path = model_paths[t]
            model_tag = f"M{t}"
            gen_summary = self.run_generation(t, model_path, model_tag)
            log["generations"].append(gen_summary)
            if self.method == "static":
                model_paths.append(self.base_model)
                continue
            if not self.crossgen_enabled:
                continue
            # cross-generation merge (sft static data merge OR mopd multi-teacher distillation)
            selected_trajectories = select_trajectories(self.method, [
                h for tr in gen_summary["task_results"].values() for h in tr.get("history", [])
            ])
            task_data = []
            task_teachers = []
            for task_name in self.train_tasks:
                hist = gen_summary["task_results"][task_name].get("history", [])
                full = [h for h in hist if h.get("kind") == "full"]
                full.sort(key=lambda h: (-float(h.get("score", 0.0)), -float(h.get("delta", 0.0))))
                if full:
                    best = full[0]
                    p = Path(best["output_dir"]) / "train_data.jsonl"
                    if p.exists():
                        task_data.append({"task": task_name, "path": str(p)})
                        if best.get("adapter_path"):
                            task_teachers.append(
                                {
                                    "task": task_name,
                                    "adapter_path": best["adapter_path"],
                                    "data_path": str(p),
                                    "validation_score": float(best.get("score", 0.0)),
                                    "output_dir": best.get("output_dir"),
                                }
                            )
            cg_dir = self.run_root / f"gen{t}" / "crossgen"
            ensure_dir(cg_dir)
            cg_spec = {
                "method": self.method,
                "gen": t + 1,
                "base_model": model_path,
                "data_root": self.data_root,
                "output_root": str(cg_dir),
                "model_output_dir": str(self.run_root / "models" / f"M{t + 1}"),
                "task_data": task_data,
                "task_teachers": task_teachers,
                "gold_paths": [x["path"] for x in task_data],
                "trajectories": selected_trajectories,
                "anchor_count": int(self.budget.get("anchor_count", 96)),
                "anchor_ratio": float(self.budget.get("anchor_ratio", 0.1)),
                "max_task_records_per_task": int(self.cfg.get("crossgen_max_task_records", 384)),
                "max_total_records": int(self.cfg.get("crossgen_max_total_records", 1400)),
                "seed": self.seed,
                "train_plan": {**DEFAULT_CROSSGEN_TRAIN_PLAN, **self.cfg.get("crossgen_train_plan", {})},
                "device": "cuda:0",
            }
            crossgen_mode = str(self.cfg.get("crossgen_mode", "sft")).lower()
            if crossgen_mode not in ("sft", "mopd"):
                raise ValueError(f"Unknown crossgen_mode: {crossgen_mode!r} (expected 'sft' or 'mopd')")
            if crossgen_mode == "mopd":
                cg_res = self.run_mopd_crossgen(cg_spec, cg_dir)
            else:
                cg_res = self.run_job("bayesian_rsi.crossgen", cg_spec, cg_dir, result_key="crossgen_result.json")
            gen_summary["crossgen"] = cg_res
            save_json(gen_summary, self.run_root / f"gen{t}" / "gen_summary.json")
            print(
                f"[{self.method}][gen{t}] crossgen({crossgen_mode}) -> {cg_res['next_model']} "
                f"(total records={cg_res['dataset_stats']['total']}, traj={cg_res['dataset_stats']['counts']['trajectories']})",
                flush=True,
            )
            model_paths.append(cg_res["next_model"])
        # Evaluate final model M_G (crossgen mode) or select best per-task models (FT-Dojo mode)
        if not self.crossgen_enabled:
            if log["generations"] and self.method != "static":
                log["final_selection"] = self.finalize_task_selection(log["generations"][0])
        elif self.generations >= 1 and self.method != "static":
            final_t = self.generations
            final_tag = f"M{final_t}"
            final_summary = self.run_generation_eval_only(final_t, model_paths[final_t], final_tag)
            log["generations"].append(final_summary)
        log["finished"] = now_iso()
        log["model_paths"] = model_paths
        save_json(log, self.run_root / "run_summary.json")
        self.write_report(log)
        return log

    def run_generation_eval_only(self, t: int, model_path: str, model_tag: str) -> dict:
        eval_summary = self.eval_model_stage(model_path, model_tag, t, include_probe=False)
        baseline_scores = eval_summary["evals"]
        self.load_coach(model_path, model_tag)
        blind_coach = {}
        if self.cfg.get("run_blind_coach", True) and self.blind_tasks:
            try:
                blind_coach = self.blind_coach_probe(t, model_path, model_tag, baseline_scores)
            except Exception as e:
                print(f"[{self.method}][gen{t}] blind coach probe failed: {e}\n{traceback.format_exc()}", flush=True)
        summary = {"gen": t, "model_tag": model_tag, "model_path": model_path, "eval": eval_summary, "blind_coach": blind_coach, "final_eval_only": True}
        save_json(summary, self.run_root / f"gen{t}" / "gen_summary.json")
        return summary

    # -------------------------------------------------------------- report
    def write_report(self, log: dict) -> None:
        lines = [f"# {self.cfg['run_name']} — {self.method}", "", f"Generated: {now_iso()}", ""]
        lines.append("## Per-generation summary")
        lines.append("")
        lines.append("| Gen | Model | " + " | ".join([f"{t} val" for t in self.train_tasks]) + " | " + " | ".join(self.blind_tasks) + " blind val | " + " | ".join(self.blind_tasks) + " blind test |")
        lines.append("|---" * (4 + len(self.train_tasks) + len(self.blind_tasks)))
        for gs in log.get("generations", []):
            if gs.get("final_eval_only"):
                ev = gs.get("eval", {}).get("evals", {})
            else:
                ev = gs.get("eval", {}).get("evals", {})
            val_cells = []
            for t in self.train_tasks:
                k = f"{t}|validation|{self.eval_size_for(t, 'eval_val_size', 12)}"
                val_cells.append(f"{ev.get(k, {}).get('score', float('nan')):.2f}")
            bv = []
            bt = []
            for t in self.blind_tasks:
                k = f"{t}|validation|{self.eval_size_for(t, 'blind_val_size', 8)}"
                bv.append(f"{ev.get(k, {}).get('score', float('nan')):.2f}")
                k2 = f"{t}|test|{self.eval_size_for(t, 'blind_test_size', 8)}"
                bt.append(f"{ev.get(k2, {}).get('score', float('nan')):.2f}")
            lines.append(f"| {gs.get('gen')} | {gs.get('model_tag')} | " + " | ".join(val_cells) + " | " + " | ".join(bv) + " | " + " | ".join(bt) + " |")
        lines.append("")
        for gs in log.get("generations", []):
            bc = gs.get("blind_coach")
            if bc:
                lines.append(f"- Gen {gs.get('gen')} blind coaching probe: " + json.dumps(bc, ensure_ascii=False))
        fs = log.get("final_selection")
        if fs:
            lines.append("")
            lines.append("## FT-Dojo-style final selection (best validation -> held-out test)")
            lines.append("")
            lines.append("| Task | Baseline val | Baseline test | Best val | Best test | Δval | Δtest | Source | Selected changes |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for task_name, rec in fs.get("tasks", {}).items():
                ch = json.dumps(rec.get("selected_changes", {}), ensure_ascii=False)
                lines.append(
                    f"| {task_name} | {rec.get('baseline_val', float('nan')):.2f} | {rec.get('baseline_test', float('nan')):.2f} | "
                    f"{rec.get('best_val', float('nan')):.2f} | {rec.get('best_test', float('nan')):.2f} | "
                    f"{rec.get('val_delta', 0.0):+.2f} | {(rec.get('test_delta') if rec.get('test_delta') is not None else float('nan')):+.2f} | "
                    f"{rec.get('selected_source')} | {ch} |"
                )
        lines.append("")
        lines.append("## Ledger snapshot")
        lines.append("```json")
        lines.append(json.dumps(self.ledger.summary(), ensure_ascii=False, indent=1))
        lines.append("```")
        (self.run_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def load_config(path: str) -> dict:
    cfg = load_json(path)
    if cfg is None:
        raise SystemExit(f"config not found: {path}")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default=None, help="static|heuristic|bayesian (overrides config)")
    ap.add_argument("--crossgen-mode", default=None, choices=["sft", "mopd"], help="override crossgen_mode from config")
    ap.add_argument("--resume-from-gen", type=int, default=None, help="resume exploration at generation N using existing models/MN")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.crossgen_mode:
        cfg["crossgen_mode"] = args.crossgen_mode
    if args.resume_from_gen is not None:
        cfg["resume_from_gen"] = int(args.resume_from_gen)
    methods = [args.method] if args.method else cfg.get("methods", ["heuristic", "bayesian"])
    for method in methods:
        orch = RSIOrchestrator(cfg, method)
        orch.run()


if __name__ == "__main__":
    main()
