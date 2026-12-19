#!/usr/bin/env python3
"""Download all FT-Dojo raw datasets into data/ftdojo (override with FTDOJO_DATA_ROOT).

Edit FTDOJO_DATA_ROOT or configs/ftdojo_*.json to point at your dataset directory. Optionally set HF_ENDPOINT for a mirror.
Safe to re-run: existing files are skipped by huggingface_hub snapshot_download.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(os.environ.get("FTDOJO_DATA_ROOT", "data/ftdojo"))
LOG = Path(os.environ.get("FTDOJO_DOWNLOAD_LOG", "download_ftdojo.log"))
SUMMARY = Path(os.environ.get("FTDOJO_DOWNLOAD_SUMMARY", "download_ftdojo_summary.json"))

# (local_subdir, repo_id, allow_patterns or None, description)
JOBS = [
    (
        "chemcotbench",
        "mtybilly/ChemCoTBench",
        ["mol_und/*", "mol_opt/*", "reaction/*", "all/*", "README.md", "build_chemcot.py"],
        "ChemCoTBench mirror tasks: mol_und, mol_opt, reaction (mol_edit already present)",
    ),
    (
        "chemcot",
        "OpenMol/ChemCoTDataset",
        None,
        "Official ChemCoT dataset with CoT annotations",
    ),
    (
        "panorama",
        "LG-AI-Research/PANORAMA",
        ["PAR4PC/*", "NOC4PC/*", "panorama.parquet", "README.md"],
        "PANORAMA PAR4PC + NOC4PC + combined parquet (PI4PC already present)",
    ),
    (
        "tableinstruct",
        "Multilingual-Multimodal-NLP/TableInstruct",
        None,
        "TableInstruct training corpus (~10K table QA examples)",
    ),
    (
        "tablebench",
        "Multilingual-Multimodal-NLP/TableBench",
        None,
        "TableBench test set (886 examples) + prompt variants",
    ),
    (
        "financeiq",
        "Duxiaoman-DI/FinanceIQ",
        None,
        "FinanceIQ raw CSVs (dev/test splits)",
    ),
    (
        "bioprobench",
        "bowenxian/BioProBench",
        None,
        "BioProBench raw JSONs (GEN/ORD/ERR/PQA train + test)",
    ),
]

# Already-present verification targets (relative to ROOT)
EXISTING = {
    "aime2024": ["aime2024/aime_2024_problems.parquet"],
    "aime2025": ["aime2025/aime2025-I.jsonl", "aime2025/aime2025-II.jsonl"],
    "deepscaler": ["deepscaler/deepscaler.json"],
    "alpaca_cleaned": ["alpaca_cleaned/alpaca_data_cleaned.json"],
    "chemcotbench/mol_edit": ["chemcotbench/mol_edit/train.parquet", "chemcotbench/mol_edit/test.parquet"],
    "panorama/PI4PC": [
        "panorama/PI4PC/train.parquet",
        "panorama/PI4PC/validation.parquet",
        "panorama/PI4PC/test.parquet",
    ],
}

EXPECTED = {
    "chemcotbench/mol_und": ["chemcotbench/mol_und/train.parquet", "chemcotbench/mol_und/test.parquet"],
    "chemcotbench/mol_opt": ["chemcotbench/mol_opt/train.parquet", "chemcotbench/mol_opt/test.parquet"],
    "chemcotbench/reaction": ["chemcotbench/reaction/train.parquet", "chemcotbench/reaction/test.parquet"],
    "panorama/PAR4PC": [
        "panorama/PAR4PC/train.parquet",
        "panorama/PAR4PC/validation.parquet",
        "panorama/PAR4PC/test.parquet",
    ],
    "panorama/NOC4PC": [
        "panorama/NOC4PC/train.parquet",
        "panorama/NOC4PC/validation.parquet",
        "panorama/NOC4PC/test.parquet",
    ],
    "tableinstruct": ["tableinstruct/TableInstruct_instructions.jsonl"],
    "tablebench": ["tablebench/TableBench.jsonl"],
    "financeiq": ["financeiq/data/test"],
    "bioprobench": [
        "bioprobench/GEN.json",
        "bioprobench/GEN_test.json",
        "bioprobench/ORD.json",
        "bioprobench/ORD_test.json",
        "bioprobench/ERR.json",
        "bioprobench/ERR_test.json",
        "bioprobench/PQA.json",
        "bioprobench/PQA_test.json",
    ],
    "chemcot": ["chemcot/chemcotbench-cot"],
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def dir_stats(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    if path.is_file():
        return 1, path.stat().st_size
    n = 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            n += 1
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return n, total


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    log(f"START root={ROOT} endpoint={os.environ.get('HF_ENDPOINT')} proxy={bool(os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy'))}")
    results = []
    ok = True
    for subdir, repo_id, patterns, desc in JOBS:
        dest = ROOT / subdir
        t0 = time.time()
        log(f"FETCH {repo_id} -> {dest} patterns={patterns} ({desc})")
        entry = {"subdir": subdir, "repo_id": repo_id, "dest": str(dest), "status": "pending"}
        try:
            dest.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(dest),
                allow_patterns=patterns,
                endpoint=os.environ.get("HF_ENDPOINT"),
                max_workers=4,
            )
            files, size = dir_stats(dest)
            entry.update(
                status="ok",
                wall_s=round(time.time() - t0, 1),
                files=files,
                size_gb=round(size / 1e9, 3),
            )
            log(f"DONE {repo_id} wall_s={entry['wall_s']} files={files} size_gb={entry['size_gb']}")
        except Exception as e:  # keep going, report at end
            ok = False
            entry.update(status="error", error=f"{type(e).__name__}: {e}", wall_s=round(time.time() - t0, 1))
            log(f"ERROR {repo_id}: {entry['error']}")
        results.append(entry)

    # Verify layout
    missing = []
    present = {}
    for check in (EXISTING, EXPECTED):
        for name, rels in check.items():
            info = []
            for rel in rels:
                p = ROOT / rel
                exists = p.exists()
                if not exists:
                    missing.append(str(p))
                n, size = dir_stats(p)
                info.append({"path": rel, "exists": exists, "files": n, "size_gb": round(size / 1e9, 4)})
            if name not in present:
                present[name] = info
    total_files = 0
    total_bytes = 0
    for p in ROOT.rglob("*"):
        if p.is_file():
            total_files += 1
            try:
                total_bytes += p.stat().st_size
            except OSError:
                pass
    summary = {
        "root": str(ROOT),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ok": ok and not missing,
        "jobs": results,
        "layout": present,
        "missing": missing,
        "dataset_total_files": total_files,
        "dataset_total_gb": round(total_bytes / 1e9, 2),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"SUMMARY total_files={total_files} total_gb={summary['dataset_total_gb']} missing={len(missing)} ok={summary['ok']}")
    if missing:
        for m in missing:
            log(f"MISSING {m}")
    log("ALL_DOWNLOADS_COMPLETE" if summary["ok"] else "ALL_DOWNLOADS_FINISHED_WITH_ERRORS")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
