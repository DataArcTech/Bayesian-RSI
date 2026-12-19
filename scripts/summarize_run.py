#!/usr/bin/env python3
"""Summarize an RSI run directory (works on the shared filesystem or a pulled copy)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def summarize(method_dir: Path) -> dict:
    out = {"method": method_dir.name, "generations": [], "ledger": load_json(method_dir / "ledger.json", {})}
    for g in sorted(method_dir.glob("gen*")):
        gs = load_json(g / "gen_summary.json")
        if not gs:
            continue
        ev = (gs.get("eval") or {}).get("evals", {})
        item = {
            "gen": gs.get("gen"),
            "model_tag": gs.get("model_tag"),
            "eval": {k: {"score": v.get("score"), "metric": v.get("metric"), "n": v.get("n"), "error_tags": v.get("error_tags", {})} for k, v in ev.items()},
            "blind_coach": gs.get("blind_coach", {}),
            "tasks": {},
            "crossgen": None,
        }
        for task, tr in (gs.get("task_results") or {}).items():
            hist = tr.get("history", []) or []
            full = [h for h in hist if h.get("kind") == "full"]
            probes = [h for h in hist if h.get("kind") == "probe"]
            item["tasks"][task] = {
                "best_score": tr.get("best_score"),
                "n_full": len(full),
                "n_probes": len(probes),
                "error": tr.get("error"),
                "experiments": [
                    {
                        "index": h.get("index"),
                        "kind": h.get("kind"),
                        "factor": h.get("factor"),
                        "value": h.get("value"),
                        "changes": h.get("changes"),
                        "score": h.get("score"),
                        "delta": h.get("delta"),
                        "probe_validated": h.get("probe_validated"),
                        "evidence_level": h.get("evidence_level"),
                        "note": (h.get("note") or "")[:160],
                    }
                    for h in hist
                ],
            }
        cg = gs.get("crossgen")
        if cg:
            item["crossgen"] = {
                "next_model": cg.get("next_model"),
                "dataset_stats": cg.get("dataset_stats"),
                "total_wall_s": cg.get("total_wall_s"),
            }
        out["generations"].append(item)
    report = method_dir / "REPORT.md"
    out["has_report"] = report.exists()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.run_dir)
    res = {}
    for m in ("heuristic", "bayesian", "static"):
        d = root / m
        if d.exists():
            res[m] = summarize(d)
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
