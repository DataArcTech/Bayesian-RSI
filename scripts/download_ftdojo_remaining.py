#!/usr/bin/env python3
"""Download the remaining FT-Dojo datasets via direct resolve URLs.

Uses explicit file lists (no Hub API metadata lookups) to avoid the API rate
limit on shared egress IPs. Resumable and safe to re-run.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(os.environ.get("FTDOJO_DATA_ROOT", "data/ftdojo"))
LOG = Path(os.environ.get("FTDOJO_REMAINING_LOG", str(ROOT.parent / "download_ftdojo_remaining.log")))
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

FI_NAMES = [
    "保险从业资格CICE.csv",
    "基金从业资格.csv",
    "期货从业资格.csv",
    "注册会计师（CPA）.csv",
    "理财规划师.csv",
    "税务师.csv",
    "精算师-金融数学.csv",
    "经济师.csv",
    "证券从业资格.csv",
    "银行从业资格.csv",
]

JOBS = {
    "tableinstruct": (
        "Multilingual-Multimodal-NLP/TableInstruct",
        ["README.md", "TableInstruct_instructions.jsonl"],
    ),
    "tablebench": (
        "Multilingual-Multimodal-NLP/TableBench",
        [
            "README.md",
            "TableBench.jsonl",
            "TableBench_DP.jsonl",
            "TableBench_PoT.jsonl",
            "TableBench_SCoT.jsonl",
            "TableBench_TCoT.jsonl",
        ],
    ),
    "financeiq": (
        "Duxiaoman-DI/FinanceIQ",
        ["README.md"]
        + [f"data/dev/{n}" for n in FI_NAMES]
        + [f"data/test/{n}" for n in FI_NAMES],
    ),
    "bioprobench": (
        "bowenxian/BioProBench",
        [
            "README.md",
            "Bio-protocol.json",
            "ERR.json",
            "ERR_test.json",
            "GEN.json",
            "GEN_test.json",
            "ORD.json",
            "ORD_test.json",
            "PQA.json",
            "PQA_test.json",
            "Protocol-exchange.json",
            "Protocol-io.json",
        ],
    ),
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def download_file(sess: requests.Session, repo_id: str, path: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ENDPOINT}/datasets/{repo_id}/resolve/main/{requests.utils.quote(path)}"
    part = dest.with_suffix(dest.suffix + ".part")
    attempt = 0
    while attempt < 12:
        attempt += 1
        try:
            r = sess.get(url, stream=True, timeout=(15, 120), allow_redirects=True)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", "15") or 15)
                log(f"429 {repo_id}/{path}; sleep {wait}s (attempt {attempt})")
                r.close()
                time.sleep(min(wait, 60))
                continue
            r.raise_for_status()
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            with part.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        got += len(chunk)
            part.replace(dest)
            if total and got != total:
                log(f"WARN size mismatch {repo_id}/{path}: got={got} expected={total}")
                return False
            return True
        except Exception as e:
            log(f"ERR {repo_id}/{path} attempt={attempt}: {type(e).__name__}: {str(e)[:160]}")
            time.sleep(min(5 * attempt, 30))
    return False


def main() -> int:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "bayesian-rsi-dataset-downloader/1.0"})
    log(f"START root={ROOT} endpoint={ENDPOINT}")
    failed = []
    for subdir, (repo_id, files) in JOBS.items():
        dest_root = ROOT / subdir
        log(f"FETCH {repo_id} -> {dest_root} ({len(files)} files)")
        for rel in files:
            ok = download_file(sess, repo_id, rel, dest_root / rel)
            if not ok:
                failed.append(f"{repo_id}/{rel}")
        n = sum(1 for _ in dest_root.rglob("*") if _.is_file())
        size = sum(p.stat().st_size for p in dest_root.rglob("*") if p.is_file()) if dest_root.exists() else 0
        log(f"DONE {repo_id} files={n} size_gb={size/1e9:.3f}")
    if failed:
        log(f"FAILED {len(failed)}: {failed[:10]}")
        log("REMAINING_DOWNLOADS_FAILED")
        return 1
    log("REMAINING_DOWNLOADS_COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
