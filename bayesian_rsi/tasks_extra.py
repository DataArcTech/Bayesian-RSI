"""Additional FT-Dojo task adapters (Chemistry / TableQA / Patent / Finance).

Prompts and evaluators follow the FT-Dojo OpenCompass fork
(Jensen246/opencompass) closely.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from collections import namedtuple
from pathlib import Path
from typing import Any, Optional

from .tasks import (
    EvalExample,
    TrainExample,
    _maybe_unfence,
    _parse_json_field,
    _strip_think,
    _tanimoto,
    _valid_smiles,
    extract_smiles_from_response,
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _load_jsonish(raw: Any, default: Any = None):
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    s = str(raw).strip()
    if not s or s.lower() in ("null", "none"):
        return default
    try:
        return json.loads(s)
    except Exception:
        return default


def _to_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, list):
        return list(x)
    if isinstance(x, tuple):
        return list(x)
    if isinstance(x, str):
        parsed = _load_jsonish(x, None)
        if isinstance(parsed, list):
            return parsed
        return [x]
    try:
        return list(x)
    except Exception:
        return [x]


def _ftdojo_slice_grouped(rows: list, split: str, key_fn) -> list:
    """FT-Dojo slices each OpenCompass sub-dataset (subtask/subject) into
    first/last min(100, N//2) rows (non-overlapping), then merges them."""
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(str(key_fn(r)), []).append(r)
    val_rows: list = []
    test_rows: list = []
    for key in sorted(groups):
        arr = groups[key]
        k = min(100, len(arr) // 2)
        if k <= 0:
            continue
        val_rows.extend(arr[:k])
        test_rows.extend(arr[-k:])
    return test_rows if split == "test" else val_rows


def _extract_json_block(text: str) -> dict:
    s = _strip_think((text or "").strip())
    m = re.search(r"```(?:json|JSON)?\s*(.*?)\s*```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    clean = s.replace("\n    ", "").replace("\n", "").replace('\\"', '"')
    try:
        obj = json.loads(clean)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {}


def _canonical_smiles(smiles: str, isomeric: bool = False) -> Optional[str]:
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=isomeric, canonical=True)
    except Exception:
        return None


def _tanimoto_1024(s1: str, s2: str) -> float:
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem

        m1, m2 = Chem.MolFromSmiles(s1), Chem.MolFromSmiles(s2)
        if m1 is None or m2 is None:
            return 0.0
        fp1 = AllChem.GetMorganFingerprintAsBitVect(m1, 2, nBits=1024)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(m2, 2, nBits=1024)
        return float(DataStructs.TanimotoSimilarity(fp1, fp2))
    except Exception:
        return 1.0 if s1 == s2 else 0.0


# ---------------------------------------------------------------------------
# ChemCoTBench Molecule Understanding
# ---------------------------------------------------------------------------

def _extract_molund_answer(response: str, subtask: str) -> Optional[str]:
    if not response:
        return None
    response = _strip_think(response.strip())
    if "```json" in response:
        m = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
        if m:
            response = m.group(1)
    elif "```" in response:
        m = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
        if m:
            response = m.group(1)
    cleaned = response.replace("\n    ", "").replace("\n", "").replace('\\"', '"')
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            if subtask in ("fg_count", "ring_count"):
                ans = data.get("count", data.get("answer"))
            elif subtask == "equivalence":
                ans = data.get("output", data.get("answer"))
            elif subtask == "Murcko_scaffold":
                ans = data.get("Output Scaffold", data.get("output", data.get("answer")))
            elif subtask == "ring_system_scaffold":
                ans = data.get("output", data.get("answer"))
            else:
                ans = data.get("answer", data.get("output", data.get("count")))
            if ans is not None:
                return str(ans).strip()
    except Exception:
        pass
    if subtask in ("fg_count", "ring_count"):
        for pat in (r'"count"\s*:\s*"?(\d+)"?', r'"answer"\s*:\s*"?(\d+)"?'):
            m = re.search(pat, response)
            if m:
                return m.group(1)
        m = re.search(r"\b(\d+)\b", response)
        return m.group(1) if m else None
    if subtask in ("equivalence", "ring_system_scaffold"):
        for pat in (r'"output"\s*:\s*"(Yes|No)"', r'"answer"\s*:\s*"(Yes|No)"'):
            m = re.search(pat, response, re.IGNORECASE)
            if m:
                return m.group(1)
        if re.search(r"\byes\b", response, re.IGNORECASE):
            return "Yes"
        if re.search(r"\bno\b", response, re.IGNORECASE):
            return "No"
    if subtask == "Murcko_scaffold":
        for pat in (r'"Output Scaffold"\s*:\s*"([^"]*)"', r'"output"\s*:\s*"([^"]*)"', r'"answer"\s*:\s*"([^"]*)"'):
            m = re.search(pat, response, re.IGNORECASE)
            if m:
                return m.group(1).strip()
    return response.strip()


class MolUndTask:
    name = "chemcotbench_mol_und"
    domain = "chemistry"
    scenario = (
        "Improve the model's ability to analyze molecular structures and identify structural features "
        "including functional groups, ring systems, and molecular scaffolds."
    )
    benchmark_description = (
        "ChemCoTBench Molecule Understanding - Analyze SMILES strings for structural features: "
        "functional-group/ring counting, SMILES equivalence, Murcko scaffold and ring-system scaffold extraction."
    )
    answer_instruction = "Follow the JSON output format requested in the prompt."
    default_max_samples = 7690
    default_max_seq_len = 512

    def _train_rows(self, data_root: str | Path):
        import pandas as pd

        return pd.read_parquet(Path(data_root) / "chemcotbench" / "mol_und" / "train.parquet")

    def load_train_examples(self, data_root: str | Path, max_prompt_chars: int | None = None, **kwargs) -> list[TrainExample]:
        df = self._train_rows(data_root)
        out: list[TrainExample] = []
        for i, row in df.iterrows():
            prompt = str(row["query"])
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            resp = str(row["response"])
            if not resp:
                continue
            meta = _load_jsonish(row.get("meta"), {}) or {}
            out.append(
                TrainExample(
                    id=str(row.get("id", i)),
                    prompt=prompt,
                    response=resp,
                    cot=str(row.get("raw_cot") or ""),
                    subtask=str(row.get("subtask", "")),
                    meta={
                        "struct_cot": str(row.get("struct_cot") or ""),
                        "ground_truth": str(row.get("ground_truth") or row.get("gt") or ""),
                        "meta": meta,
                    },
                )
            )
        return out

    def load_eval_examples(self, data_root: str | Path, split: str = "validation", **kwargs) -> list[EvalExample]:
        import pandas as pd

        df = pd.read_parquet(Path(data_root) / "chemcotbench" / "mol_und" / "test.parquet")
        rows: list[EvalExample] = []
        for i, row in df.iterrows():
            ref = str(row.get("ground_truth") or row.get("gt") or "")
            rows.append(
                EvalExample(
                    id=str(row.get("id", i)),
                    prompt=str(row["query"]),
                    reference=ref,
                    meta={"subtask": str(row.get("subtask", "")), "gt": str(row.get("gt") or "")},
                )
            )
        return _ftdojo_slice_grouped(rows, split, lambda r: r.meta.get("subtask", ""))

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        correct = 0
        mae_sum = 0.0
        tanimoto_sum = 0.0
        tag_counts: dict[str, int] = {}
        sub_stats: dict[str, dict] = {}
        details = []
        for pred_raw, ex in zip(predictions, examples):
            st = ex.meta.get("subtask", "")
            pred = _extract_molund_answer(pred_raw or "", st)
            ref = str(ex.reference or "").strip()
            tags: list[str] = []
            is_correct = False
            item_score = 0.0
            tanimoto = 0.0
            mae = None
            if not (pred_raw or "").strip():
                tags.append("empty_output")
            elif st in ("fg_count", "ring_count"):
                try:
                    pv = int(re.search(r"-?\d+", str(pred or "")).group())
                except Exception:
                    pv = None
                try:
                    rv = int(float(ref))
                except Exception:
                    rv = None
                if pv is None or rv is None:
                    tags.append("unparseable_output")
                else:
                    mae = abs(pv - rv)
                    mae_sum += mae
                    is_correct = pv == rv
                    item_score = 1.0 if is_correct else 0.0
                    tags.append("correct" if is_correct else "wrong_answer")
            elif st in ("equivalence", "ring_system_scaffold"):
                p = str(pred or "").strip().lower()
                r = ref.strip().lower()
                is_correct = p == r and p in ("yes", "no")
                item_score = 1.0 if is_correct else 0.0
                tags.append("correct" if is_correct else ("unparseable_output" if p not in ("yes", "no") else "wrong_answer"))
            elif st == "Murcko_scaffold":
                ok = bool(pred) and _valid_smiles(str(pred))
                if not ok:
                    tags.append("invalid_smiles")
                else:
                    pc = _canonical_smiles(str(pred))
                    rc = _canonical_smiles(ref) if ref else None
                    tanimoto = _tanimoto_1024(str(pred), ref)
                    tanimoto_sum += tanimoto
                    is_correct = (pc is not None and rc is not None and pc == rc) or str(pred).strip() == ref
                    item_score = 1.0 if is_correct else 0.0
                    tags.append("correct" if is_correct else "wrong_answer")
            else:
                is_correct = str(pred or "").strip().lower() == ref.lower()
                item_score = 1.0 if is_correct else 0.0
                tags.append("correct" if is_correct else "wrong_answer")
            correct += int(is_correct)
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            sb = sub_stats.setdefault(st, {"n": 0, "correct": 0})
            sb["n"] += 1
            sb["correct"] += int(is_correct)
            details.append(
                {
                    "id": ex.id,
                    "subtask": st,
                    "pred": str(pred)[:200],
                    "gold": ref[:200],
                    "correct": is_correct,
                    "mae": mae,
                    "tanimoto": round(tanimoto, 4),
                    "tags": tags,
                }
            )
        total = len(predictions)
        return {
            "metric_name": "accuracy",
            "score": correct / total * 100 if total else 0.0,
            "correct_count": correct,
            "total_count": total,
            "mae": mae_sum / total if total else 0.0,
            "tanimoto_similarity": tanimoto_sum / total * 100 if total else 0.0,
            "subtask_accuracy": {k: round(v["correct"] / max(1, v["n"]) * 100, 2) for k, v in sub_stats.items()},
            "error_tags": tag_counts,
            "details": details,
        }


# ---------------------------------------------------------------------------
# ChemCoTBench Molecule Optimization
# ---------------------------------------------------------------------------

PROP_NAME_MAP = {
    "drd": "drd2",
    "jnk": "jnk3",
    "gsk": "gsk3b",
    "logp": "logp",
    "qed": "qed",
    "solubility": "solubility",
}
_THRESHOLD_DICT = {
    "gsk3b": 0.3, "gsk": 0.3, "qed": 0.3, "drd2": 0.3, "drd": 0.3,
    "jnk3": 0.3, "jnk": 0.3, "logp": 0.5, "solubility": 0.5,
}
_TDC_ORACLES: dict[str, Any] = {}


def _esol_value(mol) -> Optional[float]:
    try:
        from rdkit.Chem import Crippen, Descriptors, Lipinski

        arom = mol.GetSubstructMatches(__import__("rdkit").Chem.MolFromSmarts("a"))
        ap = len(arom) / mol.GetNumAtoms() if mol.GetNumAtoms() > 0 else 0.0
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)
        rotors = Lipinski.NumRotatableBonds(mol)
        intercept = 0.26121066137801696
        return intercept - 0.0066138847738667125 * mw - 0.7416739523408995 * logp + 0.003451545565957996 * rotors - 0.42624840441316975 * ap
    except Exception:
        return None


def _molopt_oracle(subtask: str, smiles: str) -> Optional[float]:
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        st = subtask.lower()
        if st == "logp":
            from rdkit.Chem import Crippen

            return float(Crippen.MolLogP(mol))
        if st == "qed":
            from rdkit.Chem import QED

            return float(QED.qed(mol))
        if st == "solubility":
            return _esol_value(mol)
        # drug-target oracles via TDC if available
        prop = PROP_NAME_MAP.get(st, st)
        if prop not in _TDC_ORACLES:
            try:
                from tdc import Oracle

                _TDC_ORACLES[prop] = Oracle(name=prop)
            except Exception:
                _TDC_ORACLES[prop] = None
        oracle = _TDC_ORACLES[prop]
        if oracle is None:
            return None
        return float(oracle(smiles))
    except Exception:
        return None


def _extract_molopt_smiles(response: str) -> Optional[str]:
    if not response:
        return None
    s = _strip_think(response.strip())
    if "```json" in s:
        m = re.search(r"```json\s*(.*?)\s*```", s, re.DOTALL)
        if m:
            s = m.group(1)
    elif "```" in s:
        m = re.search(r"```\s*(.*?)\s*```", s, re.DOTALL)
        if m:
            s = m.group(1)
    obj = _extract_json_block(s)
    if obj:
        ans = obj.get("Final Target Molecule") or obj.get("Final_Target_Molecule") or obj.get("output") or obj.get("answer")
        if ans is not None:
            return str(ans).strip()
    for pat in (
        r'"Final Target Molecule"\s*:\s*"([^"]*)"',
        r'"Final_Target_Molecule"\s*:\s*"([^"]*)"',
        r'"output"\s*:\s*"([^"]*)"',
        r'"answer"\s*:\s*"([^"]*)"',
    ):
        m = re.search(pat, s, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    matches = re.findall(r"[A-Za-z][A-Za-z0-9@\[\]\(\)=#\-\+\.\\\/]{4,}", s)
    if matches:
        return max(matches, key=len)
    return s.strip() or None


def _extract_source_smiles(query: str) -> Optional[str]:
    m = re.search(r"Source Molecule:\s*([^\s.]+)", query or "")
    return m.group(1).strip() if m else None


class MolOptTask:
    name = "chemcotbench_mol_opt"
    domain = "chemistry"
    scenario = (
        "Improve the model's ability to modify molecular structures to achieve target properties such as improved "
        "solubility, drug-likeness, or binding affinity to specific biological targets."
    )
    benchmark_description = (
        "ChemCoTBench Molecule Optimization - Modify a source molecule to improve a target property "
        "(drd, gsk, jnk, logp, qed, solubility). Output a JSON object with 'Final Target Molecule'."
    )
    answer_instruction = "Follow the JSON output format requested in the prompt."
    default_max_samples = 5025
    default_max_seq_len = 512

    def load_train_examples(self, data_root: str | Path, max_prompt_chars: int | None = None, **kwargs) -> list[TrainExample]:
        import pandas as pd

        df = pd.read_parquet(Path(data_root) / "chemcotbench" / "mol_opt" / "train.parquet")
        out: list[TrainExample] = []
        for i, row in df.iterrows():
            prompt = str(row["query"])
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            meta = _load_jsonish(row.get("meta"), {}) or {}
            src = meta.get("molecule") or _extract_source_smiles(prompt) or ""
            target = None
            try:
                sc_obj = _load_jsonish(row.get("struct_cot"), {}) or {}
                target = sc_obj.get("Final Target Molecule")
            except Exception:
                pass
            if not target:
                target = meta.get("reference")
            if not target:
                continue
            response = json.dumps({"Final Target Molecule": str(target).strip()})
            out.append(
                TrainExample(
                    id=str(row.get("id", i)),
                    prompt=prompt,
                    response=response,
                    cot=str(row.get("raw_cot") or ""),
                    subtask=str(row.get("subtask", "")),
                    meta={
                        "struct_cot": str(row.get("struct_cot") or ""),
                        "source_smiles": str(src),
                        "reference": str(target),
                    },
                )
            )
        return out

    def load_eval_examples(self, data_root: str | Path, split: str = "validation", **kwargs) -> list[EvalExample]:
        import pandas as pd

        df = pd.read_parquet(Path(data_root) / "chemcotbench" / "mol_opt" / "test.parquet")
        rows: list[EvalExample] = []
        for i, row in df.iterrows():
            prompt = str(row["query"])
            src = _extract_source_smiles(prompt) or ""
            rows.append(
                EvalExample(
                    id=str(row.get("id", i)),
                    prompt=prompt,
                    reference=src,
                    meta={"subtask": str(row.get("subtask", "")), "source_smiles": src},
                )
            )
        return _ftdojo_slice_grouped(rows, split, lambda r: r.meta.get("subtask", ""))

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        import numpy as np

        valid_count = 0
        improved_count = 0
        best_count = 0
        improvements: list[float] = []
        valid_score_count = 0
        tag_counts: dict[str, int] = {}
        sub_stats: dict[str, dict] = {}
        details = []
        for pred_raw, ex in zip(predictions, examples):
            st = ex.meta.get("subtask", "").lower()
            src = str(ex.reference or ex.meta.get("source_smiles") or "")
            pred_smiles = _extract_molopt_smiles(pred_raw or "")
            pred_valid = bool(pred_smiles) and _valid_smiles(pred_smiles)
            src_valid = bool(src) and _valid_smiles(src)
            tags: list[str] = []
            if not (pred_raw or "").strip():
                tags.append("empty_output")
            elif not pred_valid:
                tags.append("invalid_smiles")
            if pred_valid:
                valid_count += 1
            improvement = None
            if pred_valid and src_valid:
                src_prop = _molopt_oracle(st, src)
                tgt_prop = _molopt_oracle(st, pred_smiles)
                if src_prop is not None and tgt_prop is not None:
                    improvement = float(tgt_prop - src_prop)
                    improvements.append(improvement)
                    valid_score_count += 1
            is_correct = pred_valid and improvement is not None and improvement > 0
            if improvement is not None and improvement > 0:
                improved_count += 1
            if improvement is not None and improvement >= _THRESHOLD_DICT.get(st, _THRESHOLD_DICT.get(PROP_NAME_MAP.get(st, st), 0.5)):
                best_count += 1
            if is_correct:
                tags.append("correct")
            elif pred_valid:
                tags.append("oracle_missing" if improvement is None else "no_improvement")
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            sb = sub_stats.setdefault(st, {"n": 0, "valid": 0, "improved": 0, "scored": 0})
            sb["n"] += 1
            sb["valid"] += int(pred_valid)
            sb["improved"] += int(is_correct)
            sb["scored"] += int(improvement is not None)
            details.append(
                {
                    "id": ex.id,
                    "subtask": st,
                    "pred_smiles": str(pred_smiles)[:200],
                    "source_smiles": src[:200],
                    "pred_valid": pred_valid,
                    "improvement": improvement,
                    "correct": is_correct,
                    "tags": tags,
                }
            )
        total = len(predictions)
        arr = np.array(improvements + [0.0] * max(0, total - len(improvements)), dtype=float)
        if total > 0 and arr.size > 0:
            lo, hi = np.percentile(arr, 5), np.percentile(arr, 95)
            wins = np.clip(arr, lo, hi)
            mean_imp = float(np.mean(wins))
        else:
            mean_imp = 0.0
        success_rate = improved_count / total * 100 if total else 0.0
        return {
            "metric_name": "success_rate",
            "score": success_rate,
            "success_rate": success_rate,
            "best_rate": best_count / total * 100 if total else 0.0,
            "mean_improvement": mean_imp,
            "valid_smiles_rate": valid_count / total * 100 if total else 0.0,
            "valid_score_rate": valid_score_count / total * 100 if total else 0.0,
            "subtask_success": {k: round(v["improved"] / max(1, v["n"]) * 100, 2) for k, v in sub_stats.items()},
            "error_tags": tag_counts,
            "details": details,
        }


# ---------------------------------------------------------------------------
# ChemCoTBench Reaction Prediction
# ---------------------------------------------------------------------------

def _extract_reaction_answer(response: str, subtask: str) -> Optional[str]:
    if not response:
        return None
    response = _strip_think(response.strip())
    if "```json" in response:
        m = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
        if m:
            response = m.group(1)
    elif "```" in response:
        m = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
        if m:
            response = m.group(1)
    cleaned = response.replace("\n    ", "").replace("\n", "").replace('\\"', '"')
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            if subtask == "mechsel":
                val = data.get("choice", data.get("answer"))
                if val:
                    return str(val).strip().upper()
            elif subtask == "fs":
                val = data.get("Major Product", data.get("output", data.get("answer")))
                return str(val).strip() if val is not None else None
            elif subtask == "retro":
                val = data.get("Reactants", data.get("output", data.get("answer")))
                return str(val).strip() if val is not None else None
            elif subtask == "rcr":
                val = data.get("SMILES", data.get("condition", data.get("answer")))
                return str(val).strip() if val is not None else None
            elif subtask == "nepp":
                val = data.get("pred_smi", data.get("output", data.get("answer")))
                return str(val).strip() if val is not None else None
            else:
                val = data.get("answer", data.get("output"))
                return str(val).strip() if val is not None else None
    except Exception:
        pass
    if subtask == "mechsel":
        for pat in (r'"choice"\s*:\s*"([A-Z])"', r'"answer"\s*:\s*"([A-Z])"'):
            m = re.search(pat, response)
            if m:
                return m.group(1).upper()
        m = re.search(r"\b([A-Z])\b", response)
        return m.group(1) if m else None
    if subtask == "fs":
        for pat in (r'"Major Product"\s*:\s*"([^"]*)"', r'"output"\s*:\s*"([^"]*)"', r'"answer"\s*:\s*"([^"]*)"'):
            m = re.search(pat, response, re.IGNORECASE)
            if m:
                return m.group(1).strip()
    if subtask == "retro":
        for pat in (r'"Reactants"\s*:\s*"([^"]*)"', r'"output"\s*:\s*"([^"]*)"', r'"answer"\s*:\s*"([^"]*)"'):
            m = re.search(pat, response, re.IGNORECASE)
            if m:
                return m.group(1).strip()
    if subtask == "rcr":
        for pat in (r'"SMILES"\s*:\s*"([^"]*)"', r'"condition"\s*:\s*"([^"]*)"', r'"answer"\s*:\s*"([^"]*)"'):
            m = re.search(pat, response, re.IGNORECASE)
            if m:
                return m.group(1).strip()
    if subtask == "nepp":
        for pat in (r'"pred_smi"\s*:\s*"([^"]*)"', r'"output"\s*:\s*"([^"]*)"', r'"answer"\s*:\s*"([^"]*)"'):
            m = re.search(pat, response, re.IGNORECASE)
            if m:
                return m.group(1).strip()
    return response.strip()


def _inchi_equal(s1: str, s2: str) -> bool:
    try:
        from rdkit import Chem

        m1, m2 = Chem.MolFromSmiles(s1), Chem.MolFromSmiles(s2)
        if m1 is None or m2 is None:
            return False
        return Chem.MolToInchi(m1) == Chem.MolToInchi(m2)
    except Exception:
        return False


class ReactionTask:
    name = "chemcotbench_reaction"
    domain = "chemistry"
    scenario = (
        "Improve the model's ability to predict chemical reaction outcomes including forward synthesis, "
        "retrosynthesis, mechanism selection, and reaction conditions."
    )
    benchmark_description = (
        "ChemCoTBench Reaction Prediction - Subtasks fs/retro/rcr/nepp/mechsel. Output JSON as requested "
        "in the prompt; evaluated mainly by exact SMILES/product match (InChI equality)."
    )
    answer_instruction = "Follow the JSON output format requested in the prompt."
    default_max_samples = 10282
    default_max_seq_len = 512

    def load_train_examples(self, data_root: str | Path, max_prompt_chars: int | None = None, **kwargs) -> list[TrainExample]:
        import pandas as pd

        df = pd.read_parquet(Path(data_root) / "chemcotbench" / "reaction" / "train.parquet")
        out: list[TrainExample] = []
        for i, row in df.iterrows():
            prompt = str(row["query"])
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            resp = str(row["response"])
            if not resp:
                continue
            out.append(
                TrainExample(
                    id=str(row.get("id", i)),
                    prompt=prompt,
                    response=resp,
                    cot=str(row.get("raw_cot") or ""),
                    subtask=str(row.get("subtask", "")),
                    meta={
                        "struct_cot": str(row.get("struct_cot") or ""),
                        "gt": str(row.get("gt") or ""),
                        "ground_truth": str(row.get("ground_truth") or ""),
                    },
                )
            )
        return out

    def load_eval_examples(self, data_root: str | Path, split: str = "validation", **kwargs) -> list[EvalExample]:
        import pandas as pd

        df = pd.read_parquet(Path(data_root) / "chemcotbench" / "reaction" / "test.parquet")
        rows: list[EvalExample] = []
        for i, row in df.iterrows():
            st = str(row.get("subtask", ""))
            gt = str(row.get("gt") or "")
            gtruth = str(row.get("ground_truth") or "")
            ref = gtruth or gt
            if st == "fs" and gt.startswith("{"):
                obj = _load_jsonish(gt, {}) or {}
                ref = obj.get("Major Product", gtruth or gt)
            elif not ref:
                obj = _load_jsonish(gt, {}) or {}
                ref = obj.get("Major Product") or obj.get("SMILES") or obj.get("Reactants") or gt
            rows.append(
                EvalExample(
                    id=str(row.get("id", i)),
                    prompt=str(row["query"]),
                    reference=str(ref),
                    meta={"subtask": st, "gt": gt},
                )
            )
        return _ftdojo_slice_grouped(rows, split, lambda r: r.meta.get("subtask", ""))

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        correct = 0
        valid_count = 0
        tag_counts: dict[str, int] = {}
        sub_stats: dict[str, dict] = {}
        details = []
        for pred_raw, ex in zip(predictions, examples):
            st = ex.meta.get("subtask", "")
            pred = _extract_reaction_answer(pred_raw or "", st)
            ref = str(ex.reference or "").strip()
            tags: list[str] = []
            is_correct = False
            valid = False
            if not (pred_raw or "").strip():
                tags.append("empty_output")
            elif st == "mechsel":
                p = re.search(r"[A-Z]", str(pred or "").upper())
                r = re.search(r"[A-Z]", ref.upper())
                is_correct = bool(p and r and p.group() == r.group())
                valid = p is not None
                tags.append("correct" if is_correct else "wrong_answer")
            elif st == "rcr":
                # SMILES condition (or text condition) comparison
                pc = _canonical_smiles(pred) if pred else None
                rc = _canonical_smiles(ref) if ref else None
                is_correct = (pc is not None and rc is not None and pc == rc) or str(pred or "").lower().strip() == ref.lower()
                valid = bool(pred)
                tags.append("correct" if is_correct else ("invalid_smiles" if pc is None and _looks_like_smiles(pred) else "wrong_answer"))
            else:
                valid = bool(pred) and _valid_smiles(str(pred))
                if not (pred_raw or "").strip():
                    pass
                elif not valid:
                    tags.append("invalid_smiles")
                else:
                    is_correct = _inchi_equal(str(pred), ref)
                    tags.append("correct" if is_correct else "wrong_answer")
            if valid:
                valid_count += 1
            correct += int(is_correct)
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            sb = sub_stats.setdefault(st, {"n": 0, "correct": 0})
            sb["n"] += 1
            sb["correct"] += int(is_correct)
            details.append(
                {
                    "id": ex.id,
                    "subtask": st,
                    "pred": str(pred)[:200],
                    "gold": ref[:200],
                    "valid": valid,
                    "correct": is_correct,
                    "tags": tags,
                }
            )
        total = len(predictions)
        return {
            "metric_name": "exact_match",
            "score": correct / total * 100 if total else 0.0,
            "exact_match": correct / total * 100 if total else 0.0,
            "validity": valid_count / total * 100 if total else 0.0,
            "correct_count": correct,
            "total_count": total,
            "subtask_accuracy": {k: round(v["correct"] / max(1, v["n"]) * 100, 2) for k, v in sub_stats.items()},
            "error_tags": tag_counts,
            "details": details,
        }


def _looks_like_smiles(s: Any) -> bool:
    if not s:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9@\[\]\(\)=#\-\+\.\\\/%]+", str(s)))


# ---------------------------------------------------------------------------
# TableBench (TableInstruct train + TableBench TCoT eval)
# ---------------------------------------------------------------------------

def _extract_final_answer(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    m = re.search(r"Final Answer:\s*(.+?)(?:\n|$)", text, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def _normalize_answer(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split()).strip()


def _parse_number_loose(text: str) -> Optional[float]:
    if isinstance(text, (int, float)):
        return float(text)
    if not isinstance(text, str):
        return None
    s = text.strip().replace(",", "").replace("%", "")
    m = re.search(r"-?\d+\.?\d*", s)
    if m:
        try:
            return float(m.group())
        except Exception:
            return None
    return None


def _rouge_l_f1(pred: str, ref: str) -> float:
    def toks(x: str) -> list[str]:
        return _normalize_answer(x).split()

    a, b = toks(pred), toks(ref)
    if not a or not b:
        return 0.0
    # LCS length
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            if x == y:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    lcs = dp[len(b)]
    if lcs == 0:
        return 0.0
    prec = lcs / len(a)
    rec = lcs / len(b)
    return 2 * prec * rec / (prec + rec)



def _parse_table_raw(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = ast.literal_eval(raw)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
        try:
            v = json.loads(raw)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    return {}


def _extract_viz_code(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    matches = re.findall(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    if matches:
        return matches[-1].strip()
    if any(k in text for k in ("import", "plt", "numpy", "pandas", "pd", "df")):
        return text.strip()
    return None


def _parse_viz_y_references(y_ref: Any):
    if isinstance(y_ref, list):
        return y_ref
    if isinstance(y_ref, str):
        s = y_ref
        if "y_references" in s.lower() and "=" in s:
            s = s.split("=", 1)[1].strip()
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return v
        except Exception:
            return None
    return None


def _compare_viz_arrays(captured: Any, reference: Any, tolerance: float = 1e-2) -> bool:
    if not captured or not reference:
        return False
    if len(captured) != len(reference):
        return False
    for cap_series, ref_series in zip(captured, reference):
        if not isinstance(cap_series, (list, tuple)) or not isinstance(ref_series, (list, tuple)):
            continue
        if len(cap_series) != len(ref_series):
            return False
        for cap_val, ref_val in zip(cap_series, ref_series):
            try:
                if abs(float(cap_val) - float(ref_val)) > tolerance:
                    return False
            except (ValueError, TypeError):
                if str(cap_val) != str(ref_val):
                    return False
    return True


def _execute_viz_code(code: str, table_data: dict, y_ref: Any, timeout: int = 10) -> dict:
    result = {"executed": False, "correct": False, "error": None}
    try:
        ref_arrays = _parse_viz_y_references(y_ref)
        if ref_arrays is None:
            result["error"] = "Invalid y_references format"
            return result
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            if isinstance(table_data, dict) and "columns" in table_data and "data" in table_data:
                try:
                    import pandas as pd

                    pd.DataFrame(table_data["data"], columns=table_data["columns"]).to_csv(tmpdir_path / "table.csv", index=False)
                except Exception:
                    pass
            exec_script = textwrap.dedent(
                f"""
                import sys
                import os
                import json
                import pandas as pd
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                import numpy as np
                os.chdir(r'{tmpdir_path}')
                captured_data = []
                original_bar = plt.bar
                original_plot = plt.plot
                original_scatter = plt.scatter
                def capture_bar(*args, **kwargs):
                    if len(args) >= 2:
                        captured_data.append(list(args[1]) if hasattr(args[1], '__iter__') else [args[1]])
                    return original_bar(*args, **kwargs)
                def capture_plot(*args, **kwargs):
                    for i in range(0, len(args), 2):
                        if i + 1 < len(args):
                            y_data = args[i + 1]
                            captured_data.append(list(y_data) if hasattr(y_data, '__iter__') else [y_data])
                    return original_plot(*args, **kwargs)
                def capture_scatter(*args, **kwargs):
                    if len(args) >= 2:
                        captured_data.append(list(args[1]) if hasattr(args[1], '__iter__') else [args[1]])
                    return original_scatter(*args, **kwargs)
                plt.bar = capture_bar
                plt.plot = capture_plot
                plt.scatter = capture_scatter
                try:
                """
            ).lstrip() + "\n" + "\n".join("    " + line for line in code.split("\n")) + textwrap.dedent(
                """
                    with open('output.json', 'w') as f:
                        json.dump({'data': captured_data, 'success': True}, f)
                except Exception as e:
                    with open('output.json', 'w') as f:
                        json.dump({'error': str(e), 'success': False}, f)
                """
            )
            script_path = tmpdir_path / "exec_script.py"
            script_path.write_text(exec_script)
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    timeout=timeout,
                    capture_output=True,
                    text=True,
                    cwd=tmpdir,
                )
                output_path = tmpdir_path / "output.json"
                if output_path.exists():
                    output = json.loads(output_path.read_text(encoding="utf-8"))
                    if output.get("success"):
                        result["executed"] = True
                        if _compare_viz_arrays(output.get("data", []), ref_arrays):
                            result["correct"] = True
                    else:
                        result["error"] = output.get("error", "Unknown error")
                else:
                    result["error"] = f"Execution failed: {proc.stderr}"
            except subprocess.TimeoutExpired:
                result["error"] = f"Execution timeout (>{timeout}s)"
            except Exception as e:
                result["error"] = f"Execution error: {str(e)}"
    except Exception as e:
        result["error"] = f"Setup error: {str(e)}"
    return result


class TableBenchTask:
    domain = "table_qa"
    scenario = ""
    benchmark_description = ""
    answer_instruction = 'End your response with "Final Answer: <your answer>".'
    default_max_samples = 2048
    default_max_seq_len = 1024

    def __init__(self, qtype: str, name: str, scenario: str, desc: str):
        self.qtype = qtype
        self.name = name
        self.scenario = scenario
        self.benchmark_description = desc

    def load_train_examples(self, data_root: str | Path, max_prompt_chars: int | None = None, **kwargs) -> list[TrainExample]:
        p = Path(data_root) / "tableinstruct" / "TableInstruct_instructions.jsonl"
        out: list[TrainExample] = []
        with p.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if row.get("qtype") != self.qtype:
                    continue
                prompt = str(row.get("instruction") or "")
                resp = str(row.get("response") or "")
                if not prompt or not resp:
                    continue
                if max_prompt_chars and len(prompt) > max_prompt_chars:
                    continue
                out.append(
                    TrainExample(
                        id=str(row.get("id", i)),
                        prompt=prompt,
                        response=resp,
                        cot="",
                        subtask=str(row.get("qsubtype", "")),
                        meta={
                            "qtype": self.qtype,
                            "qsubtype": str(row.get("qsubtype", "")),
                            "instruction_type": str(row.get("instruction_type", "")),
                        },
                    )
                )
        return out

    def load_eval_examples(self, data_root: str | Path, split: str = "validation", **kwargs) -> list[EvalExample]:
        p = Path(data_root) / "tablebench" / "TableBench_TCoT.jsonl"
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("qtype") != self.qtype:
                    continue
                prompt = str(row.get("instruction") or "")
                if not prompt:
                    prompt = (
                        f"Answer the question based on the table.\n\nTable:\n{row.get('table','')}\n\n"
                        f"Question: {row.get('question','')}\n\nEnd your response with \"Final Answer: <your answer>\"."
                    )
                rows.append(
                    EvalExample(
                        id=str(row.get("id", i)),
                        prompt=prompt,
                        reference=str(row.get("answer", "")),
                        meta={
                            "qtype": self.qtype,
                            "qsubtype": str(row.get("qsubtype", "")),
                            "question": str(row.get("question", "")),
                            "table_raw": _parse_table_raw(row.get("table", {})),
                        },
                    )
                )
        return _ftdojo_slice_grouped(rows, split, lambda r: r.meta.get("qsubtype", ""))

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        tag_counts: dict[str, int] = {}
        details = []
        score_sum = 0.0
        correct_count = 0
        numeric_tol_types = {"CorrelationAnalysis", "TrendForecasting", "StatisticalAnalysis"}
        for pred_raw, ex in zip(predictions, examples):
            sub = ex.meta.get("qsubtype", "")
            ref = str(ex.reference or "")
            tags: list[str] = []
            item_score = 0.0
            correct = False
            if self.qtype == "Visualization":
                code = _extract_viz_code(pred_raw or "")
                if not (pred_raw or "").strip():
                    tags.append("empty_output")
                elif code is None:
                    tags.append("no_code")
                else:
                    exec_res = _execute_viz_code(code, ex.meta.get("table_raw", {}) or {}, ref)
                    if not exec_res["executed"]:
                        tags.append("exec_error")
                    elif exec_res["correct"]:
                        item_score = 1.0
                        correct = True
                    else:
                        tags.append("wrong_chart_data")
                if correct:
                    tags.append("correct")
                for t in tags:
                    tag_counts[t] = tag_counts.get(t, 0) + 1
                score_sum += item_score
                correct_count += int(correct)
                pred_ans = (code or "")[:4000]
                details.append({"id": ex.id, "pred": pred_ans, "gold": ref, "score": item_score, "correct": correct, "tags": tags})
                continue
            pred_ans = _extract_final_answer(pred_raw or "")
            has_marker = bool(re.search(r"Final Answer:", pred_raw or "", re.IGNORECASE))
            if not (pred_raw or "").strip():
                tags.append("empty_output")
            elif not has_marker:
                tags.append("no_final_answer")
            if self.qtype == "FactChecking":
                if _normalize_answer(pred_ans) == _normalize_answer(ref):
                    item_score = 1.0
                    correct = True
            elif self.qtype == "NumericalReasoning":
                if _normalize_answer(pred_ans) == _normalize_answer(ref):
                    item_score = 1.0
                    correct = True
                else:
                    pn, rn = _parse_number_loose(pred_ans), _parse_number_loose(ref)
                    if pn is not None and rn is not None and abs(pn - rn) <= 1e-6 * max(1.0, abs(rn)):
                        item_score = 1.0
                        correct = True
            elif self.qtype == "DataAnalysis":
                if sub in numeric_tol_types:
                    pn = _parse_number_loose(pred_ans)
                    rn = _parse_number_loose(ref)
                    if pn is not None and rn is not None:
                        if rn == 0:
                            ok = abs(pn) < 1e-6
                        else:
                            ok = abs(pn - rn) / abs(rn) <= 0.10
                        item_score = 1.0 if ok else 0.0
                        correct = ok
                    else:
                        ok = _normalize_answer(pred_ans) == _normalize_answer(ref)
                        item_score = 1.0 if ok else 0.0
                        correct = ok
                elif sub == "ImpactAnalysis":
                    ok = _normalize_answer(pred_ans) == _normalize_answer(ref)
                    item_score = 1.0 if ok else 0.0
                    correct = ok
                else:
                    r = _rouge_l_f1(pred_ans, ref)
                    item_score = r
                    correct = r > 0.5
                    tags.append("rouge_l")
            else:
                ok = _normalize_answer(pred_ans) == _normalize_answer(ref)
                item_score = 1.0 if ok else 0.0
                correct = ok
            if correct:
                tags.append("correct")
            elif (pred_raw or "").strip():
                tags.append("wrong_answer")
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            score_sum += item_score
            correct_count += int(correct)
            details.append(
                {
                    "id": ex.id,
                    "qsubtype": sub,
                    "pred_extracted": pred_ans[:200],
                    "gold": ref[:200],
                    "score": item_score,
                    "correct": correct,
                    "tags": tags,
                }
            )
        total = len(predictions)
        return {
            "metric_name": "accuracy",
            "score": score_sum / total * 100 if total else 0.0,
            "correct_count": correct_count,
            "total_count": total,
            "accuracy": correct_count / total * 100 if total else 0.0,
            "error_tags": tag_counts,
            "details": details,
        }


# ---------------------------------------------------------------------------
# PANORAMA PAR4PC
# ---------------------------------------------------------------------------

def _answers_to_letters(answer_string: Any) -> list[str]:
    if isinstance(answer_string, str):
        parsed = _load_jsonish(answer_string, None)
        if isinstance(parsed, list):
            answer_string = parsed
        elif isinstance(parsed, str):
            answer_string = parsed
    if isinstance(answer_string, list):
        out: list[str] = []
        for item in answer_string:
            if isinstance(item, str) and len(item.strip()) == 1 and "A" <= item.strip().upper() <= "H":
                out.append(item.strip().upper())
            elif isinstance(item, str):
                out.extend(_answers_to_letters(item))
        return sorted(set(out))
    if answer_string is None:
        return []
    s = str(answer_string).upper()
    tokens = re.split(r"[,\s]+", s)
    letters = [c.strip() for c in tokens if len(c.strip()) == 1 and "A" <= c.strip() <= "H"]
    if not letters:
        letters = re.findall(r"\b([A-H])\b", s)
    return sorted(set(letters))


def _format_claims(claims: Any) -> str:
    claims = _to_list(claims)
    if not claims:
        return "[]"
    try:
        return json.dumps(claims, indent=4, ensure_ascii=False)
    except Exception:
        return str(claims)


def create_par4pc_prompt(item: dict) -> str:
    context = _parse_json_field(item.get("context", {}), {}) or {}
    options = _parse_json_field(item.get("options", {}), {}) or {}
    claim_number = item.get("claim_number", "N/A")
    app_number = item.get("application_number", "N/A")
    context_claims_json = _format_claims(context.get("claims", []))
    prompt = f"""You are a patent expert tasked with identifying cited patents for a specific claim rejection based *only* on the provided context and options.

**Context:**
*   **Application Number:** {app_number}
*   **Title:** {context.get("title", "N/A")}
*   **Abstract:** {context.get("abstract", "N/A")}
*   **Initial Claims:**
    {context_claims_json}

**Target Claim for Analysis:** Claim {claim_number}

**Options (Potential Cited Patents):**
"""
    for letter, details in sorted(options.items()):
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except Exception:
                details = {}
        elif not isinstance(details, dict):
            details = {}
        prompt += f"\n{letter}: Patent ID: {details.get('patent_id', 'N/A')}\n"
        prompt += f"   Title: {details.get('title', 'N/A')}\n"
        prompt += f"   Abstract: {details.get('abstract', 'N/A')}\n"
        prompt += f"   Claims: {_format_claims(details.get('claims', []))}\n"
    prompt += """
Based only on the provided context and options, which patent(s) (A-H) were cited?
Answer format (JSON only):
```json
{"answer": "A"}
```
If multiple patents are cited:
```json
{"answer": ["A","C","F"]}
```
"""
    return prompt


def extract_par4pc_answer(response: str) -> list[str]:
    if not response:
        return []
    s = _strip_think(response.strip())
    if "```json" in s:
        m = re.search(r"```json\s*(.*?)\s*```", s, re.DOTALL)
        if m:
            s = m.group(1)
    elif "```" in s:
        m = re.search(r"```\s*(.*?)\s*```", s, re.DOTALL)
        if m:
            s = m.group(1)
    try:
        data = json.loads(s)
        if isinstance(data, dict):
            ans = data.get("answer", data.get("Answer", []))
            if isinstance(ans, list):
                vals = []
                for x in ans:
                    if isinstance(x, str) and len(x.strip()) == 1 and "A" <= x.strip().upper() <= "H":
                        vals.append(x.strip().upper())
                return sorted(set(vals))
            return _answers_to_letters(ans)
    except Exception:
        pass
    for pat in (
        r'"answer"\s*:\s*\[([^\]]*)\]',
        r'"answer"\s*:\s*"([^"]*)"',
    ):
        m = re.search(pat, s, re.IGNORECASE)
        if m:
            return _answers_to_letters(m.group(1))
    return _answers_to_letters(s)


class _PanoramaParquetBase:
    collist = ["application_number", "claim_number", "context", "options", "gold_answers", "silver_answers", "negative_answers"]
    folder = ""

    def _iter_parquet(self, path: Path):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        cols = [c for c in self.collist if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            d = batch.to_pydict()
            for i in range(len(d[cols[0]])):
                yield {c: d[c][i] for c in cols}


class Par4pcTask(_PanoramaParquetBase):
    name = "panorama_par4pc"
    domain = "patent"
    scenario = (
        "Improve the model's ability to retrieve relevant prior art patents given a patent claim, "
        "by understanding claim scope, identifying technical similarities, and ranking patents by relevance."
    )
    benchmark_description = (
        "PAR4PC (Prior Art Retrieval for Patent Claims) - Given a patent claim and 8 candidate prior-art patents (A-H), "
        'select the relevant prior art. Expected Output Format: JSON {"answer": "A"} or {"answer": ["A","C"]}.'
    )
    answer_instruction = 'Return ONLY JSON: {"answer": "A"} or {"answer": ["A","C"]}'
    default_max_samples = 512
    default_max_seq_len = 1024
    folder = "PAR4PC"

    def load_train_examples(
        self,
        data_root: str | Path,
        max_prompt_chars: int | None = None,
        pool_limit: int = 512,
        **kwargs,
    ) -> list[TrainExample]:
        path = Path(data_root) / "panorama" / self.folder / "train.parquet"
        out: list[TrainExample] = []
        for row in self._iter_parquet(path):
            prompt = create_par4pc_prompt(row)
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            gold = sorted(set(_answers_to_letters(row.get("gold_answers", []))))
            if not gold:
                continue
            ans = gold[0] if len(gold) == 1 else gold
            out.append(
                TrainExample(
                    id=f"par4pc-{row.get('application_number', '')}-{row.get('claim_number', '')}-{len(out)}",
                    prompt=prompt,
                    response=json.dumps({"answer": ans}),
                    subtask="par4pc",
                    meta={"gold_answers": gold},
                )
            )
            if pool_limit and len(out) >= pool_limit:
                break
        return out

    def load_eval_examples(
        self,
        data_root: str | Path,
        split: str = "validation",
        max_prompt_chars: int | None = None,
        pool_limit: int = 10000,
        **kwargs,
    ) -> list[EvalExample]:
        import pyarrow.parquet as pq

        path = Path(data_root) / "panorama" / self.folder / "test.parquet"
        total = pq.ParquetFile(path).metadata.num_rows
        k = min(100, total // 2)
        if split == "test":
            start, end = total - k, total
        else:
            start, end = 0, k
        out: list[EvalExample] = []
        for i, row in enumerate(self._iter_parquet(path)):
            if i < start:
                continue
            if i >= end:
                break
            prompt = create_par4pc_prompt(row)
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            gold = _answers_to_letters(row.get("gold_answers", []))
            silver = _answers_to_letters(row.get("silver_answers", []))
            negative = _answers_to_letters(row.get("negative_answers", []))
            out.append(
                EvalExample(
                    id=f"par4pc-{split}-{i}",
                    prompt=prompt,
                    reference={"gold_answers": gold, "silver_answers": silver, "negative_answers": negative},
                    meta={"gold_answers": gold, "silver_answers": silver},
                )
            )
            if pool_limit and len(out) >= pool_limit:
                break
        return out

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        exact = 0
        custom_scores = []
        tp_all = fp_all = fn_all = 0
        tag_counts: dict[str, int] = {}
        details = []
        for pred_raw, ex in zip(predictions, examples):
            pred = extract_par4pc_answer(pred_raw or "")
            ref = ex.reference if isinstance(ex.reference, dict) else {}
            gold = set(_answers_to_letters(ref.get("gold_answers", [])))
            silver = set(_answers_to_letters(ref.get("silver_answers", [])))
            neg = set(_answers_to_letters(ref.get("negative_answers", [])))
            ps = set(pred)
            is_exact = ps == gold
            if is_exact:
                exact += 1
            tp = len(ps & gold)
            fp = len(ps - gold - silver)
            fn = len(gold - ps)
            tp_all += tp
            fp_all += fp
            fn_all += fn
            if gold:
                raw = tp * 2 - fp - fn
                cscore = max(0.0, raw / (len(gold) * 2) * 100)
            else:
                cscore = 100.0 if not ps else 0.0
            custom_scores.append(cscore)
            tags = []
            if not (pred_raw or "").strip():
                tags.append("empty_output")
            elif not ps:
                tags.append("unparseable_output")
            elif is_exact:
                tags.append("correct")
            else:
                if gold & ps:
                    tags.append("partial_match")
                else:
                    tags.append("wrong_answer")
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            details.append(
                {
                    "id": ex.id,
                    "pred": sorted(ps),
                    "gold": sorted(gold),
                    "silver": sorted(silver),
                    "exact_match": is_exact,
                    "custom_score": round(cscore, 2),
                    "tags": tags,
                }
            )
        total = len(predictions)
        precision = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
        recall = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
        macro_f1 = (2 * precision * recall / (precision + recall) * 100) if (precision + recall) > 0 else 0.0
        return {
            "metric_name": "macro_f1",
            "score": macro_f1,
            "macro_f1": macro_f1,
            "exact_match": exact / total * 100 if total else 0.0,
            "custom_score": sum(custom_scores) / total if total else 0.0,
            "precision": precision * 100,
            "recall": recall * 100,
            "total_count": total,
            "error_tags": tag_counts,
            "details": details,
        }


# ---------------------------------------------------------------------------
# PANORAMA NOC4PC
# ---------------------------------------------------------------------------

def create_noc4pc_prompt(item: dict) -> str:
    app_num = item.get("application_number", "N/A")
    claim_num = item.get("claim_number", "N/A")
    context = _parse_json_field(item.get("context", {}), {}) or {}
    prior_art_specs = _parse_json_field(item.get("prior_art_specifications", []), []) or []
    target_title = context.get("title", "N/A")
    target_abstract = context.get("abstract", "N/A")
    target_claims = _to_list(context.get("claims", []))
    target_claim_text = "N/A"
    try:
        claim_idx = int(claim_num) - 1
        if 0 <= claim_idx < len(target_claims):
            ci = target_claims[claim_idx]
            target_claim_text = str(ci.get("claim_text")) if isinstance(ci, dict) and "claim_text" in ci else str(ci)
    except Exception:
        pass
    prompt = f"""You are an expert AI acting as a U.S. Patent Examiner.
Your task is to analyze **Target Claim {claim_num}** of the **Target Patent Application** in view of the provided **Prior Art Specifications**.

Determine if **Target Claim {claim_num}** is allowable or should be rejected under 35 U.S.C. § 102 (lack of novelty) or 35 U.S.C. § 103 (obviousness).

**Target Patent Application Information:**
*   Application Number: {app_num}
*   Target Claim Number: {claim_num}
*   Title: {target_title}
*   Abstract: {target_abstract}
*   Target Claim {claim_num} Text to Analyze:
    ```
    {target_claim_text}
    ```

**Prior Art Specifications (Cited as Basis for Potential Rejection):**
The following prior art documents and specific paragraphs were cited as potentially relevant for the rejection of the target claim. Analyze the target claim against the information presented in these specific paragraphs **and the claims** of the prior art.
"""
    if not prior_art_specs:
        prompt += "No prior art specifications provided for analysis.\n"
    else:
        for i, spec in enumerate(prior_art_specs):
            spec = spec if isinstance(spec, dict) else {}
            prompt += f"\n--- Prior Art #{i+1} ---\n"
            prompt += f"*   Patent ID: {spec.get('patent_id', 'N/A')}\n"
            prompt += f"*   Title: {spec.get('title', 'N/A')}\n"
            prompt += f"*   Abstract: {spec.get('abstract', 'N/A')}\n"
            prior_claims = _to_list(spec.get("claims", []))
            prompt += "*   Claims:\n"
            if not prior_claims:
                prompt += "    (No claims provided for this prior art)\n"
            else:
                for idx, claim in enumerate(prior_claims):
                    if isinstance(claim, dict) and "claim_text" in claim:
                        text = str(claim["claim_text"])
                    else:
                        text = str(claim)
                    lines = text.splitlines()
                    if lines:
                        prompt += f"    {idx+1}. {lines[0]}\n"
                        for line in lines[1:]:
                            prompt += f"       {line}\n"
                    else:
                        prompt += f"    {idx+1}.\n"
            prompt += "*   Cited Paragraphs from Specification (Basis for Analysis):\n"
            paragraphs = _to_list(spec.get("paragraphs", []))
            if not paragraphs:
                prompt += "    (No specific paragraphs cited for this prior art)\n"
            else:
                for para in paragraphs:
                    if not isinstance(para, dict):
                        continue
                    key = para.get("key", "N/A")
                    content = str(para.get("content", ""))
                    lines = content.splitlines()
                    if lines:
                        prompt += f"    [{key}]: {lines[0]}\n"
                        for line in lines[1:]:
                            prompt += f"          {line}\n"
                    else:
                        prompt += f"    [{key}]:\n"
    prompt += """
**Select Conclusion Code**
Choose one: "ALLOW", "102", or "103".
    *   "ALLOW": If your reasoning concluded the claim is novel and non-obvious over the cited art.
    *   "102" (Rejected - Novelty): If your reasoning concluded the claim is anticipated by a single cited reference.
    *   "103" (Rejected - Obviousness): If your reasoning concluded the claim is obvious over the cited art.

**Answer Format (JSON only)**
Return ONLY this JSON object - DO NOT INCLUDE ANY REASON IN THE ANSWER.

```json
{"code": "102"}
```
"""
    return prompt


def extract_noc4pc_code(response: str) -> Optional[str]:
    if not response:
        return None
    s = _strip_think(response.strip())
    if "```json" in s:
        m = re.search(r"```json\s*(.*?)\s*```", s, re.DOTALL)
        if m:
            s = m.group(1)
    elif "```" in s:
        m = re.search(r"```\s*(.*?)\s*```", s, re.DOTALL)
        if m:
            s = m.group(1)
    try:
        data = json.loads(s)
        if isinstance(data, dict) and data.get("code") is not None:
            c = str(data["code"]).strip().upper()
            if c in {"ALLOW", "102", "103"}:
                return c
    except Exception:
        pass
    for pat in (r'"code"\s*:\s*"(ALLOW|102|103)"', r'"code"\s*:\s*\'(ALLOW|102|103)\'', r"\bcode\s*[:=]\s*(ALLOW|102|103)\b"):
        m = re.search(pat, s, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    for code in ("ALLOW", "102", "103"):
        if code in s.upper():
            return code
    return None


def _noc4pc_reference_code(raw: Any) -> str:
    ans = _load_jsonish(raw, None)
    if isinstance(ans, dict) and ans.get("code") is not None:
        return str(ans["code"]).strip().upper()
    if isinstance(ans, str):
        c = ans.strip().upper()
        if c in {"ALLOW", "102", "103"}:
            return c
        m = re.search(r"\b(ALLOW|102|103)\b", c)
        if m:
            return m.group(1)
    return str(ans or "").strip().upper()


class Noc4pcTask(_PanoramaParquetBase):
    name = "panorama_noc4pc"
    domain = "patent"
    scenario = (
        "Improve the model's ability to classify patent claims as allowable, anticipated, or obvious by applying "
        "patent law standards to analyze claim limitations against prior art."
    )
    benchmark_description = (
        "NOC4PC (Novelty/Obviousness Classification) - Classify a claim as ALLOW, 102 (anticipated), or 103 (obvious). "
        'Expected Output Format: JSON {"code": "ALLOW"|"102"|"103"}.'
    )
    answer_instruction = 'Return ONLY JSON: {"code": "ALLOW" | "102" | "103"}'
    default_max_samples = 512
    default_max_seq_len = 1024
    folder = "NOC4PC"
    collist = ["application_number", "claim_number", "context", "prior_art_specifications", "answer"]

    def load_train_examples(
        self,
        data_root: str | Path,
        max_prompt_chars: int | None = None,
        pool_limit: int = 512,
        **kwargs,
    ) -> list[TrainExample]:
        path = Path(data_root) / "panorama" / self.folder / "train.parquet"
        out: list[TrainExample] = []
        for row in self._iter_parquet(path):
            prompt = create_noc4pc_prompt(row)
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            ans_obj = _load_jsonish(row.get("answer"), {}) or {}
            code = _noc4pc_reference_code(row.get("answer"))
            if code not in {"ALLOW", "102", "103"}:
                continue
            reason = str(ans_obj.get("reason", "")) if isinstance(ans_obj, dict) else ""
            out.append(
                TrainExample(
                    id=f"noc4pc-{row.get('application_number', '')}-{row.get('claim_number', '')}-{len(out)}",
                    prompt=prompt,
                    response=json.dumps({"code": code}),
                    cot=reason,
                    subtask="noc4pc",
                    meta={"code": code},
                )
            )
            if pool_limit and len(out) >= pool_limit:
                break
        return out

    def load_eval_examples(
        self,
        data_root: str | Path,
        split: str = "validation",
        max_prompt_chars: int | None = None,
        pool_limit: int = 10000,
        **kwargs,
    ) -> list[EvalExample]:
        import pyarrow.parquet as pq

        path = Path(data_root) / "panorama" / self.folder / "test.parquet"
        total = pq.ParquetFile(path).metadata.num_rows
        k = min(100, total // 2)
        if split == "test":
            start, end = total - k, total
        else:
            start, end = 0, k
        out: list[EvalExample] = []
        for i, row in enumerate(self._iter_parquet(path)):
            if i < start:
                continue
            if i >= end:
                break
            prompt = create_noc4pc_prompt(row)
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            code = _noc4pc_reference_code(row.get("answer"))
            out.append(
                EvalExample(
                    id=f"noc4pc-{split}-{i}",
                    prompt=prompt,
                    reference=code,
                    meta={"answer_raw": str(row.get("answer", ""))[:500]},
                )
            )
            if pool_limit and len(out) >= pool_limit:
                break
        return out

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        correct = 0
        valid = 0
        tag_counts: dict[str, int] = {}
        details = []
        labels = ["102", "103", "ALLOW"]
        tp = {c: 0 for c in labels}
        fp = {c: 0 for c in labels}
        fn = {c: 0 for c in labels}
        for pred_raw, ex in zip(predictions, examples):
            pred = extract_noc4pc_code(pred_raw or "")
            ref = str(ex.reference or "").strip().upper()
            is_correct = pred is not None and pred == ref
            if pred is not None:
                valid += 1
            correct += int(is_correct)
            if ref in labels:
                if pred == ref:
                    tp[ref] += 1
                else:
                    fn[ref] += 1
                    if pred in labels:
                        fp[pred] += 1
            tags = []
            if not (pred_raw or "").strip():
                tags.append("empty_output")
            elif pred is None:
                tags.append("unparseable_output")
            elif is_correct:
                tags.append("correct")
            else:
                tags.append("wrong_code")
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            details.append({"id": ex.id, "pred": pred, "gold": ref, "correct": is_correct, "tags": tags})
        total = len(predictions)
        f1s = []
        for c in labels:
            p_den = 2 * tp[c] + fp[c] + fn[c]
            f1s.append((2 * tp[c] / p_den) if p_den > 0 else 0.0)
        macro_f1 = sum(f1s) / len(f1s) * 100 if f1s else 0.0
        return {
            "metric_name": "macro_f1",
            "score": macro_f1,
            "macro_f1": macro_f1,
            "accuracy": correct / total * 100 if total else 0.0,
            "valid_count": valid,
            "correct_count": correct,
            "total_count": total,
            "error_tags": tag_counts,
            "details": details,
        }


# ---------------------------------------------------------------------------
# FinanceIQ_gen
# ---------------------------------------------------------------------------

_FI_SUBJECT_ORDER = [
    "注册会计师（CPA）",
    "银行从业资格",
    "证券从业资格",
    "基金从业资格",
    "保险从业资格CICE",
    "经济师",
    "税务师",
    "期货从业资格",
    "理财规划师",
    "精算师-金融数学",
]


def _fi_prompt(subject: str, question: str, a: str, b: str, c: str, d: str) -> str:
    return (
        f"以下是关于{subject}的单项选择题，请直接给出正确答案的选项。\n"
        f"题目：{question}\n"
        f"A. {a}\nB. {b}\nC. {c}\nD. {d}"
    )


def _fi_shot_block(subject: str, row: dict) -> str:
    return (
        f"{_fi_prompt(subject, row['question'], row['A'], row['B'], row['C'], row['D'])}\n"
        f"答案是: {row['answer']}"
    )


def _fi_read_csv(path: Path) -> list[dict]:
    import csv

    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            next(reader)
        except StopIteration:
            return rows
        for row in reader:
            if len(row) < 7:
                continue
            rows.append(
                {
                    "question": row[1],
                    "A": row[2],
                    "B": row[3],
                    "C": row[4],
                    "D": row[5],
                    "answer": row[6].strip().upper(),
                }
            )
    return rows


def _extract_finance_letter(response: str) -> Optional[str]:
    if not response:
        return None
    s = _strip_think(response.strip())
    # JSON answer
    obj = _extract_json_block(s)
    if obj and obj.get("answer") is not None:
        m = re.search(r"[A-D]", str(obj["answer"]).upper())
        if m:
            return m.group()
    # "答案是: X" / "答案：X"
    m = re.search(r"答案\s*[是为:：]?\s*([A-D])", s.upper())
    if m:
        return m.group(1)
    # last standalone capital A-D
    letters = re.findall(r"\b([A-D])\b", s.upper())
    if letters:
        return letters[-1]
    return None


class FinanceIQTask:
    name = "FinanceIQ_gen"
    domain = "finance"
    scenario = (
        "Improve the model's financial domain knowledge and reasoning capabilities across Chinese financial "
        "certification exams through multiple-choice question answering."
    )
    benchmark_description = (
        "FinanceIQ tests financial domain knowledge through multiple-choice questions (A/B/C/D). "
        "Evaluation metric: accuracy."
    )
    answer_instruction = "Give only the correct option letter (A, B, C, or D)."
    default_max_samples = 6179
    default_max_seq_len = 1024

    def __init__(self):
        self._cache = None

    def _load_all(self, data_root: str | Path):
        key = str(data_root)
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        root = Path(data_root) / "financeiq" / "data"
        subjects = {}
        for name in _FI_SUBJECT_ORDER:
            dev_p = root / "dev" / f"{name}.csv"
            test_p = root / "test" / f"{name}.csv"
            if not test_p.exists():
                continue
            dev = _fi_read_csv(dev_p) if dev_p.exists() else []
            test_rows = _fi_read_csv(test_p)
            n = len(test_rows)
            test_count = min(int(math.ceil(n * 0.5)), 100) if n else 0
            train_rows = test_rows[: max(0, n - test_count)]
            eval_rows = test_rows[max(0, n - test_count):]
            subjects[name] = {"dev": dev, "train": train_rows, "eval": eval_rows}
        self._cache = (key, subjects)
        return subjects

    def _make_prompt(self, subject: str, row: dict, dev: list[dict]) -> str:
        shots = dev[:5]
        parts = [_fi_shot_block(subject, s) for s in shots]
        parts.append(_fi_prompt(subject, row["question"], row["A"], row["B"], row["C"], row["D"]) + "\n答案是:")
        return "\n\n".join(parts)

    def load_train_examples(self, data_root: str | Path, max_prompt_chars: int | None = None, **kwargs) -> list[TrainExample]:
        subjects = self._load_all(data_root)
        out: list[TrainExample] = []
        for subject, data in subjects.items():
            dev = data["dev"]
            for i, row in enumerate(data["train"]):
                prompt = self._make_prompt(subject, row, dev)
                if max_prompt_chars and len(prompt) > max_prompt_chars:
                    continue
                out.append(
                    TrainExample(
                        id=f"fi-{subject}-train-{i}",
                        prompt=prompt,
                        response=str(row["answer"]),
                        subtask=subject,
                        meta={"subject": subject},
                    )
                )
        return out

    def load_eval_examples(self, data_root: str | Path, split: str = "validation", **kwargs) -> list[EvalExample]:
        subjects = self._load_all(data_root)
        val_rows: list[EvalExample] = []
        test_rows: list[EvalExample] = []
        for subject, data in subjects.items():
            dev = data["dev"]
            eval_rows = data["eval"]
            k = min(100, len(eval_rows) // 2)
            if k <= 0:
                continue
            chosen = list(enumerate(eval_rows))
            val_chosen = chosen[:k]
            test_chosen = chosen[-k:]
            for target, part in ((val_rows, val_chosen), (test_rows, test_chosen)):
                for i, row in part:
                    target.append(
                        EvalExample(
                            id=f"fi-{subject}-eval-{i}",
                            prompt=self._make_prompt(subject, row, dev),
                            reference=str(row["answer"]),
                            meta={"subject": subject},
                        )
                    )
        return test_rows if split == "test" else val_rows

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        correct = 0
        tag_counts: dict[str, int] = {}
        sub_stats: dict[str, dict] = {}
        details = []
        for pred_raw, ex in zip(predictions, examples):
            pred = _extract_finance_letter(pred_raw or "")
            ref = str(ex.reference or "").strip().upper()
            is_correct = pred == ref
            if is_correct:
                correct += 1
            tags = []
            if not (pred_raw or "").strip():
                tags.append("empty_output")
            elif pred is None:
                tags.append("no_option")
            elif is_correct:
                tags.append("correct")
            else:
                tags.append("wrong_option")
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            sb = sub_stats.setdefault(ex.meta.get("subject", ""), {"n": 0, "correct": 0})
            sb["n"] += 1
            sb["correct"] += int(is_correct)
            details.append({"id": ex.id, "pred": pred, "gold": ref, "correct": is_correct, "tags": tags})
        total = len(predictions)
        return {
            "metric_name": "accuracy",
            "score": correct / total * 100 if total else 0.0,
            "accuracy": correct / total * 100 if total else 0.0,
            "correct_count": correct,
            "total_count": total,
            "error_tags": tag_counts,
            "subtask_accuracy": {k: round(v["correct"] / max(1, v["n"]) * 100, 2) for k, v in sub_stats.items()},
            "details": details,
        }


def make_tablebench_tasks():
    return {
        "tablebench_data_analysis": TableBenchTask(
            "DataAnalysis",
            "tablebench_data_analysis",
            "Improve the model's ability to analyze tabular data for complex questions including trend identification, correlation analysis, statistical computation, and data-driven forecasting.",
            "Table Data Analysis - Analyze tabular data to answer complex questions; outputs Final Answer: <value>.",
        ),
        "tablebench_fact_checking": TableBenchTask(
            "FactChecking",
            "tablebench_fact_checking",
            "Improve the model's ability to verify factual claims against tabular data.",
            "Table Fact Checking - Answer table-based factual questions; outputs Final Answer: <value>.",
        ),
        "tablebench_numerical_reasoning": TableBenchTask(
            "NumericalReasoning",
            "tablebench_numerical_reasoning",
            "Improve the model's ability to perform mathematical operations on table data including arithmetic, aggregations, comparisons, percentages, and multi-step calculations.",
            "Table Numerical Reasoning - Perform mathematical operations on table data; outputs Final Answer: <numeric value>.",
        ),
        "tablebench_visualization": TableBenchTask(
            "Visualization",
            "tablebench_visualization",
            "Improve the model's ability to generate Python visualization code that correctly extracts data series from tabular data.",
            'Table Visualization - Generate Python matplotlib code from table data; evaluated by executing the code and comparing captured y arrays to y_references.',
        ),
    }


def get_extra_tasks() -> dict:
    tasks = {
        "chemcotbench_mol_und": MolUndTask,
        "chemcotbench_mol_opt": MolOptTask,
        "chemcotbench_reaction": ReactionTask,
        "panorama_par4pc": Par4pcTask,
        "panorama_noc4pc": Noc4pcTask,
        "FinanceIQ_gen": FinanceIQTask,
        "FinanceIQ": FinanceIQTask,
    }
    for name, task in make_tablebench_tasks().items():
        tasks[name] = (lambda t=task: t)
    return tasks
