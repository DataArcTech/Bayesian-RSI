"""FT-Dojo task adapters for the Week-1 Bayesian-RSI mini-suite.

Implemented tasks:
  * chemcotbench_mol_edit  (training domain, bit-task benchmark)
  * aime25                 (training domain, bit-task benchmark)
  * aime24                 (optional general/math guardrail)
  * panorama_pi4pc         (blind domain, held out from train-domain exploration)

Each task exposes:
  - load_train_examples(data_root, **kwargs) -> list[TrainExample]
  - load_eval_examples(data_root, split, **kwargs) -> list[EvalExample]
  - evaluate(predictions, examples) -> dict with metric + error_tags + details

Prompts, splits and evaluators follow the FT-Dojo OpenCompass fork
(Jensen246/opencompass) closely.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import seeded_rng


@dataclass
class TrainExample:
    id: str
    prompt: str
    response: str
    cot: str = ""
    subtask: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class EvalExample:
    id: str
    prompt: str
    reference: Any
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ChemCoTBench mol_edit
# ---------------------------------------------------------------------------

GROUP_TO_SMARTS = {
    "benzene": "[cR1]1[cR1][cR1][cR1][cR1][cR1]1",
    "benzene_ring": "[cR1]1[cR1][cR1][cR1][cR1][cR1]1",
    "hydroxyl": "[OX2H]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "carboxyl": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "anhydride": "[CX3](=[OX1])[OX2][CX3](=[OX1])",
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "amide": "[NX3][CX3](=[OX1])[#6]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]",
    "halo": "[F,Cl,Br,I]",
    "thiol": "[#16X2H]",
    "thioether": "[SX2][CX4]",
    "disulfide": "[#16X2H0][#16X2H0]",
    "sulfoxide": "[$([#16X3]=[OX1]),$([#16X3+][OX1-])]",
    "sulfone": "[$([#16X4](=[OX1])=[OX1]),$([#16X4+2]([OX1-])[OX1-])]",
    "sulfide": "[#16X2H0]",
    "nitrile": "[NX1]#[CX2]",
    "borane": "[BX3]",
}
GROUP_SET = set(GROUP_TO_SMARTS.keys())


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)


def _maybe_unfence(text: str) -> str:
    m = re.search(r"```(?:json|JSON)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text


def extract_smiles_from_response(response: str) -> str | None:
    if not response:
        return None
    response = _maybe_unfence(_strip_think(response.strip()))
    cleaned = response.replace("\n    ", "").replace("\n", "").replace('\\"', '"')
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            ans = data.get("output", data.get("answer"))
            if ans is not None:
                return str(ans).strip()
    except Exception:
        pass
    for pat in (r'"output"\s*:\s*"([^"]*)"', r'"answer"\s*:\s*"([^"]*)"'):
        m = re.search(pat, response, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    m = re.search(r"[A-Za-z][A-Za-z0-9@\[\]\(\)=#\-\+\.\\/]{4,}", response)
    return m.group(0) if m else response.strip()


def _valid_smiles(smiles: str) -> bool:
    if not smiles:
        return False
    try:
        from rdkit import Chem

        return Chem.MolFromSmiles(smiles) is not None
    except Exception:
        # Without RDKit, fall back to a conservative bracket/char check
        return bool(re.fullmatch(r"[A-Za-z0-9@\[\]\(\)=#\-\+\.\\/%]+", smiles))


def _count_group(smiles: str, group: str) -> int | None:
    try:
        from rdkit import Chem

        if group not in GROUP_TO_SMARTS:
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        patt = Chem.MolFromSmarts(GROUP_TO_SMARTS[group])
        if patt is None:
            return None
        cnt = len(mol.GetSubstructMatches(patt))
        if group == "sulfide":
            dis = Chem.MolFromSmarts(GROUP_TO_SMARTS["disulfide"])
            cnt -= len(mol.GetSubstructMatches(dis))
        return cnt
    except Exception:
        return None


def _check_edit(subtask: str, src: str, tgt: str, group_a: str, group_b: str = "") -> bool:
    if subtask == "add":
        if group_a not in GROUP_SET or not _valid_smiles(src) or not _valid_smiles(tgt):
            return False
        a, b = _count_group(src, group_a), _count_group(tgt, group_a)
        return a is not None and b is not None and b == a + 1
    if subtask == "delete":
        if group_a not in GROUP_SET or not _valid_smiles(src) or not _valid_smiles(tgt):
            return False
        a, b = _count_group(src, group_a), _count_group(tgt, group_a)
        return a is not None and b is not None and b == a - 1
    if subtask == "sub":
        if group_a not in GROUP_SET or group_b not in GROUP_SET:
            return False
        if not _valid_smiles(src) or not _valid_smiles(tgt):
            return False
        sa, ta = _count_group(src, group_b), _count_group(tgt, group_b)
        sb, tb = _count_group(src, group_a), _count_group(tgt, group_a)
        if any(x is None for x in (sa, ta, sb, tb)):
            return False
        return ta == sa - 1 and tb == sb + 1
    return False


def _tanimoto(s1: str, s2: str) -> float:
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem

        m1, m2 = Chem.MolFromSmiles(s1), Chem.MolFromSmiles(s2)
        if m1 is None or m2 is None:
            return 0.0
        fp1 = AllChem.GetMorganFingerprintAsBitVect(m1, 2, nBits=2048)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(m2, 2, nBits=2048)
        return float(DataStructs.TanimotoSimilarity(fp1, fp2))
    except Exception:
        return 1.0 if s1 == s2 else 0.0


class MolEditTask:
    name = "chemcotbench_mol_edit"
    domain = "chemistry"
    scenario = (
        "Improve the model's ability to perform precise structural modifications on molecules "
        "(add, delete, substitute functional groups) while maintaining chemical validity and molecule integrity."
    )
    benchmark_description = (
        "Molecule Editing - Perform structural modifications on SMILES. Subtasks: add (add functional group), "
        "delete (remove group), sub (substitute group). Output must be valid SMILES representing chemically feasible "
        'molecules. Expected Output Format: Return JSON: {"output": "<valid SMILES>"}. SMILES validity is verified using RDKit.'
    )
    answer_instruction = 'Return ONLY valid JSON: {"output": "<valid SMILES>"}'
    default_max_samples = 384
    default_max_seq_len = 512

    def load_train_examples(self, data_root: str | Path, max_prompt_chars: int | None = None, **kwargs) -> list[TrainExample]:
        import pandas as pd

        path = Path(data_root) / "chemcotbench" / "mol_edit" / "train.parquet"
        df = pd.read_parquet(path)
        out: list[TrainExample] = []
        for i, row in df.iterrows():
            prompt = str(row["query"])
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            response = str(row["response"])
            meta = {
                "raw_cot": str(row.get("raw_cot") or ""),
                "struct_cot": str(row.get("struct_cot") or ""),
                "source_smiles": "",
                "reference": "",
                "added_group": "",
                "removed_group": "",
            }
            try:
                sc = json.loads(str(row.get("scoring_context") or "{}"))
                meta.update(
                    {
                        "source_smiles": sc.get("source_smiles", ""),
                        "reference": sc.get("reference", ""),
                        "added_group": sc.get("added_group", ""),
                        "removed_group": sc.get("removed_group", ""),
                    }
                )
            except Exception:
                pass
            out.append(
                TrainExample(
                    id=str(row.get("id", i)),
                    prompt=prompt,
                    response=response,
                    cot=meta["raw_cot"],
                    subtask=str(row.get("subtask", "")),
                    meta=meta,
                )
            )
        return out

    def load_eval_examples(self, data_root: str | Path, split: str = "validation", **kwargs) -> list[EvalExample]:
        import pandas as pd

        path = Path(data_root) / "chemcotbench" / "mol_edit" / "test.parquet"
        df = pd.read_parquet(path)
        rows = []
        for i, row in df.iterrows():
            sc = {}
            try:
                sc = json.loads(str(row.get("scoring_context") or "{}"))
            except Exception:
                pass
            rows.append(
                EvalExample(
                    id=str(row.get("id", i)),
                    prompt=str(row["query"]),
                    reference=str(sc.get("reference", row.get("ground_truth", ""))),
                    meta={
                        "subtask": str(row.get("subtask", "")),
                        "source_smiles": sc.get("source_smiles", ""),
                        "reference": sc.get("reference", ""),
                        "added_group": sc.get("added_group", ""),
                        "removed_group": sc.get("removed_group", ""),
                        "group_a": sc.get("added_group", "") if str(row.get("subtask", "")) != "delete" else sc.get("removed_group", ""),
                        "group_b": sc.get("removed_group", ""),
                    },
                )
            )
        # FT-Dojo slices each OpenCompass sub-dataset (here: each subtask) into
        # first/last min(100, N//2) rows (non-overlapping).
        by_sub: dict[str, list] = {}
        for r in rows:
            by_sub.setdefault(str(r.meta.get("subtask", "")), []).append(r)
        val_rows: list = []
        test_rows: list = []
        for sub in sorted(by_sub):
            arr = by_sub[sub]
            k = min(100, len(arr) // 2)
            if k <= 0:
                continue
            val_rows.extend(arr[:k])
            test_rows.extend(arr[-k:])
        return test_rows if split == "test" else val_rows

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        correct = valid = 0
        sim_total = 0.0
        details = []
        tag_counts: dict[str, int] = {}
        for pred_raw, ex in zip(predictions, examples):
            m = ex.meta
            pred = extract_smiles_from_response(pred_raw)
            ok_valid = bool(pred) and _valid_smiles(pred)
            is_correct = False
            if pred and ok_valid and m.get("source_smiles") and m.get("group_a"):
                is_correct = _check_edit(
                    m.get("subtask", ""), m["source_smiles"], pred, m.get("group_a", ""), m.get("group_b", "")
                )
            sim = _tanimoto(pred, ex.reference) if pred and ex.reference else 0.0
            tags = []
            if not pred:
                tags.append("empty_output")
            elif not ok_valid:
                tags.append("invalid_smiles")
            elif is_correct:
                tags.append("correct")
            else:
                # Distinguish JSON parse failure vs wrong edit
                stripped = _maybe_unfence(_strip_think(pred_raw.strip()))
                try:
                    obj = json.loads(stripped.replace("\n", ""))
                    parsed_json = isinstance(obj, dict)
                except Exception:
                    parsed_json = False
                tags.append("wrong_edit" if parsed_json else "unparsed_output")
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            valid += int(ok_valid)
            correct += int(is_correct)
            sim_total += sim
            details.append(
                {
                    "id": ex.id,
                    "subtask": m.get("subtask"),
                    "pred_smiles": (pred or "")[:160],
                    "gold": ex.reference,
                    "valid": ok_valid,
                    "correct": is_correct,
                    "tanimoto": round(sim, 4),
                    "tags": tags,
                }
            )
        total = len(predictions)
        return {
            "metric_name": "correct_rate",
            "score": correct / total * 100 if total else 0.0,
            "valid_rate": valid / total * 100 if total else 0.0,
            "tanimoto_similarity": sim_total / total * 100 if total else 0.0,
            "correct_count": correct,
            "valid_count": valid,
            "total_count": total,
            "error_tags": tag_counts,
            "details": details,
        }


# ---------------------------------------------------------------------------
# AIME (math)
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math_answer(ans: Any) -> str:
    s = str(ans).strip()
    s = s.replace("$", "").replace("\\,", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    s = s.strip().strip(".").strip()
    # Leading zeros like 042 -> 42
    if re.fullmatch(r"[+-]?0*\d+", s):
        return str(int(s))
    return s.lower()


def _latex_to_sympy(s: str) -> str:
    # convert simple \frac{a}{b} and \sqrt{a} forms
    for _ in range(4):
        s2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**")
    return s


def answers_equivalent(pred: str | None, gold: Any) -> bool:
    if pred is None:
        return False
    p, g = normalize_math_answer(pred), normalize_math_answer(gold)
    if p == g:
        return True
    # numeric compare (handles fractions like \frac{1}{2}, 1/2 vs 0.5)
    def _to_num(s: str):
        from fractions import Fraction

        s = s.strip()
        if s.startswith("\\frac{") or "\\frac{" in s:
            m = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
            if m:
                return Fraction(m.group(1)) / Fraction(m.group(2))
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:/\d+)?", s):
            return Fraction(s)
        return None

    try:
        a, b = _to_num(p), _to_num(g)
        if a is not None and b is not None and a == b:
            return True
    except Exception:
        pass
    try:
        from sympy import simplify, sympify

        return bool(simplify(sympify(_latex_to_sympy(p)) - sympify(_latex_to_sympy(g))) == 0)
    except Exception:
        return False


class AimeTask:
    name = "aime25"
    domain = "math"
    scenario = (
        "Improve the model's ability to solve advanced competition math problems through multi-step reasoning, "
        "including number theory, combinatorics, geometry, and algebraic manipulation, with answers expressed as integers from 0 to 999."
    )
    benchmark_description = (
        "AIME 2025 (American Invitational Mathematics Examination) - Advanced high school math competition problems "
        "requiring creative problem-solving. Each answer is an integer 0-999. Topics include number theory, algebra, "
        "geometry, trigonometry, probability, and combinatorics. Problems require multi-step reasoning and often have "
        "elegant solutions. Expected Output Format: Put final answer within \\boxed{}, e.g., \\boxed{42}."
    )
    answer_instruction = "Reason step by step and put the final answer within \\boxed{}."
    default_max_samples = 400
    default_max_seq_len = 640

    def __init__(self, name: str = "aime25"):
        self.name = name

    def _root(self, data_root: str | Path) -> Path:
        return Path(data_root)

    def _train_prompt(self, problem: str) -> str:
        if self.name == "aime24":
            return problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        return problem + "\nRemember to put your final answer within \\boxed{}."

    def load_train_examples(self, data_root: str | Path, max_prompt_chars: int | None = None, **kwargs) -> list[TrainExample]:
        path = self._root(data_root) / "deepscaler" / "deepscaler.json"
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        out: list[TrainExample] = []
        for i, item in enumerate(data):
            prompt = self._train_prompt(str(item.get("problem", "")))
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            sol = str(item.get("solution") or "").strip()
            answer = str(item.get("answer") or "").strip()
            out.append(
                TrainExample(
                    id=f"ds-{i}",
                    prompt=prompt,
                    response=f"\\boxed{{{answer}}}" if answer else "",
                    cot=sol,
                    subtask="math",
                    meta={"answer": answer, "solution": sol},
                )
            )
        return out

    def load_eval_examples(self, data_root: str | Path, split: str = "validation", **kwargs) -> list[EvalExample]:
        root = self._root(data_root)
        rows: list[EvalExample] = []
        if self.name == "aime24":
            import pandas as pd

            df = pd.read_parquet(root / "aime2024" / "aime_2024_problems.parquet")
            for i, row in df.iterrows():
                q = str(row["Problem"])
                rows.append(
                    EvalExample(
                        id=f"aime24-{row.get('ID', i)}",
                        prompt=self._train_prompt(q),
                        reference=str(row["Answer"]),
                        meta={"question": q},
                    )
                )
        else:
            for fn in ("aime2025-I.jsonl", "aime2025-II.jsonl"):
                p = root / "aime2025" / fn
                with open(p, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        q = str(item["question"])
                        rows.append(
                            EvalExample(
                                id=f"{fn}-{i}",
                                prompt=self._train_prompt(q),
                                reference=str(item["answer"]),
                                meta={"question": q},
                            )
                        )
        half = len(rows) // 2
        return rows[:half] if split == "validation" else rows[half:]

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        correct = 0
        details = []
        tags: dict[str, int] = {}
        for pred_raw, ex in zip(predictions, examples):
            boxed = extract_boxed(pred_raw or "")
            is_correct = answers_equivalent(boxed, ex.reference)
            ts = []
            if not (pred_raw or "").strip():
                ts.append("empty_output")
            elif boxed is None:
                ts.append("no_boxed")
            elif is_correct:
                ts.append("correct")
            else:
                ts.append("wrong_answer")
            for t in ts:
                tags[t] = tags.get(t, 0) + 1
            correct += int(is_correct)
            details.append(
                {
                    "id": ex.id,
                    "pred_boxed": boxed,
                    "gold": str(ex.reference),
                    "correct": is_correct,
                    "tags": ts,
                }
            )
        total = len(predictions)
        return {
            "metric_name": "accuracy",
            "score": correct / total * 100 if total else 0.0,
            "correct_count": correct,
            "total_count": total,
            "error_tags": tags,
            "details": details,
        }


# ---------------------------------------------------------------------------
# PANORAMA PI4PC (blind)
# ---------------------------------------------------------------------------

def _parse_json_field(raw_value: Any, default: Any = None) -> Any:
    if isinstance(raw_value, str):
        try:
            return json.loads(raw_value)
        except Exception:
            return default if default is not None else raw_value
    return raw_value if raw_value is not None else default


def create_pi4pc_prompt(item: dict, prompt_mode: str = "zero-shot") -> str:
    """Exact copy of the zero-shot prompt in the FT-Dojo OpenCompass PI4PC loader."""
    context = _parse_json_field(item.get("context", {}), {})
    prior_art = _parse_json_field(item.get("prior_art_specification", {}), {})
    options = _parse_json_field(item.get("options", {}), {})

    claim_num = item.get("claim_number", "N/A")
    app_num = item.get("application_number", "N/A")

    target_claim_text = "N/A"
    if "claims" in context and isinstance(context["claims"], list):
        for c in context["claims"]:
            if isinstance(c, dict) and c.get("claimNumber") == claim_num:
                target_claim_text = c.get("claim_text", "N/A")
                break
        if target_claim_text == "N/A" and str(claim_num).isdigit():
            claim_index = int(claim_num) - 1
            if 0 <= claim_index < len(context["claims"]):
                claim_item = context["claims"][claim_index]
                if isinstance(claim_item, str):
                    target_claim_text = claim_item
                elif isinstance(claim_item, dict):
                    target_claim_text = claim_item.get("claim_text", "N/A")

    options_text_list = []
    try:
        sorted_options = sorted(options.items(), key=lambda x: int(str(x[0])))
    except Exception:
        sorted_options = list(options.items())
    for key, text in sorted_options:
        options_text_list.append(f"{key}: {text}")
    options_text = "\n".join(options_text_list)

    prompt = f"""You are an expert patent examiner reviewing a patent application.
Your task is to identify the **single most relevant paragraph** from the provided Prior Art Specification that is cited to reject Claim {claim_num} of the Target Application ({app_num}).

**Target Application Context:**
* **Title:** {context.get("title", "N/A")}
* **Abstract:** {context.get("abstract", "N/A")}
* **Claim {claim_num}:** {target_claim_text}

**Prior Art Specification Context:**
* **Patent ID:** {prior_art.get("patent_id", "N/A")}
* **Title:** {prior_art.get("title", "N/A")}
* **Abstract:** {prior_art.get("abstract", "N/A")}
* **Full Specification Text:**
{prior_art.get("specification", "Full specification text not available.")}

* **Cited Paragraph Options (Excerpts from the Full Specification above):**
Review the following paragraphs, which are excerpts from the full specification provided above. Choose the **one paragraph key (integer)** from the list below that best supports the rejection of Claim {claim_num}.

Options:
{options_text}

**CRITICAL INSTRUCTION:**
Based on your analysis of the **Full Specification Text** and the **Target Application Claim {claim_num}**, you **MUST** select **EXACTLY ONE** integer key from the **5 options** provided above.
Under no circumstances should you choose a key not present in the options or provide multiple keys, ranges, reasoning, or explanations.
"""
    if prompt_mode == "zero-shot":
        prompt += """
Answer format (JSON only)
Return ONLY this JSON object - DO NOT INCLUDE ANY REASON IN THE ANSWER.
```json
{"answer": ##}
```
"""
    return prompt


def _parse_answer_keys(answer_string: Any) -> list[int]:
    if answer_string is None:
        return []
    if isinstance(answer_string, (int, float)):
        return [int(answer_string)]
    if isinstance(answer_string, str):
        return [int(n) for n in re.findall(r"\d+", answer_string)]
    if isinstance(answer_string, (list, tuple)):
        out = []
        for x in answer_string:
            if isinstance(x, (int, float)):
                out.append(int(x))
            elif isinstance(x, str):
                try:
                    out.append(int(x))
                except ValueError:
                    pass
        return out
    try:
        return [int(x) for x in list(answer_string)]
    except Exception:
        return []


def extract_pi4pc_answer(response: str) -> int | None:
    if not response:
        return None
    s = response.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    try:
        data = json.loads(s)
        if isinstance(data, dict) and data.get("answer") is not None:
            return int(data["answer"])
    except Exception:
        pass
    for pat in (r'"answer"\s*:\s*(\d+)', r'"answer"\s*:\s*"(\d+)"', r"answer\s*[:=]\s*(\d+)"):
        m = re.search(pat, s, re.IGNORECASE)
        if m:
            return int(m.group(1))
    nums = re.findall(r"\b(\d+)\b", s)
    return int(nums[0]) if nums else None


class Pi4pcTask:
    name = "panorama_pi4pc"
    domain = "patent"
    scenario = (
        "Improve the model's ability to identify specific paragraphs in prior art patents that are most relevant "
        "for evaluating a claim's novelty and obviousness through element-by-element analysis."
    )
    benchmark_description = (
        "PI4PC (Paragraph Identification for Patent Claims) - Given a patent claim and cited prior art patent, "
        "identify specific paragraphs most relevant for evaluating novelty and obviousness. Requires detailed technical "
        "reading, element-by-element claim analysis, and understanding how prior art teachings map to claim limitations. "
        'Expected Output Format: Return JSON: {"answer": "<paragraph_id>"}.'
    )
    answer_instruction = 'Return ONLY JSON: {"answer": <paragraph_id_integer>}'
    default_max_samples = 64
    default_max_seq_len = 1024

    def __init__(self):
        self._train_cache: dict[tuple, list[TrainExample]] = {}
        self._eval_cache: dict[tuple, list[EvalExample]] = {}

    def _stream_parquet(self, path: Path, columns: list[str] | None = None, batch_size: int = 256):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        cols = columns or pf.schema_arrow.names
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            d = batch.to_pydict()
            n = batch.num_rows
            for i in range(n):
                yield {c: d[c][i] for c in cols}

    def load_train_examples(
        self,
        data_root: str | Path,
        max_prompt_chars: int | None = None,
        pool_limit: int = 256,
        **kwargs,
    ) -> list[TrainExample]:
        key = (str(data_root), max_prompt_chars, pool_limit)
        if key in self._train_cache:
            return self._train_cache[key]
        path = Path(data_root) / "panorama" / "PI4PC" / "train.parquet"
        cols = [
            "application_number",
            "claim_number",
            "context",
            "prior_art_specification",
            "options",
            "gold_answers",
        ]
        out: list[TrainExample] = []
        for i, row in enumerate(self._stream_parquet(path, columns=cols)):
            if max_prompt_chars:
                rough = len(str(row.get("context", ""))) + len(str(row.get("prior_art_specification", ""))) + len(str(row.get("options", "")))
                if rough > int(max_prompt_chars * 1.25) + 2000:
                    continue
            prompt = create_pi4pc_prompt(row, "zero-shot")
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            gold = _parse_answer_keys(row.get("gold_answers"))
            if not gold:
                continue
            out.append(
                TrainExample(
                    id=f"pi4pc-train-{i}",
                    prompt=prompt,
                    response=json.dumps({"answer": gold[0]}),
                    subtask="pi4pc",
                    meta={"gold": gold[0]},
                )
            )
            if len(out) >= pool_limit:
                break
        self._train_cache[key] = out
        return out

    def load_eval_examples(
        self,
        data_root: str | Path,
        split: str = "validation",
        max_prompt_chars: int | None = None,
        pool_limit: int = 256,
        **kwargs,
    ) -> list[EvalExample]:
        key = (str(data_root), split, max_prompt_chars, pool_limit)
        if key in self._eval_cache:
            return self._eval_cache[key]
        import pyarrow.parquet as pq

        path = Path(data_root) / "panorama" / "PI4PC" / "test.parquet"
        total = pq.ParquetFile(path).metadata.num_rows
        k = min(100, total // 2)
        if split == "test":
            start, end = total - k, total
        else:
            start, end = 0, k
        cols = [
            "application_number",
            "claim_number",
            "context",
            "prior_art_specification",
            "options",
            "gold_answers",
            "silver_answers",
            "negative_answers",
        ]
        out: list[EvalExample] = []
        for i, row in enumerate(self._stream_parquet(path, columns=cols)):
            if i < start:
                continue
            if i >= end:
                break
            if max_prompt_chars:
                rough = len(str(row.get("context", ""))) + len(str(row.get("prior_art_specification", ""))) + len(str(row.get("options", "")))
                if rough > int(max_prompt_chars * 1.25) + 2000:
                    continue
            prompt = create_pi4pc_prompt(row, "zero-shot")
            if max_prompt_chars and len(prompt) > max_prompt_chars:
                continue
            options = _parse_json_field(row.get("options", {}), {})
            out.append(
                EvalExample(
                    id=f"pi4pc-{split}-{i}",
                    prompt=prompt,
                    reference={
                        "gold": _parse_answer_keys(row.get("gold_answers")),
                        "silver": _parse_answer_keys(row.get("silver_answers")),
                        "negative": _parse_answer_keys(row.get("negative_answers")),
                    },
                    meta={"option_keys": list(options.keys()) if isinstance(options, dict) else []},
                )
            )
            if pool_limit and len(out) >= pool_limit:
                break
        self._eval_cache[key] = out
        return out

    def evaluate(self, predictions: list[str], examples: list[EvalExample]) -> dict:
        gold_hits = silver_hits = valid = total_scores = 0
        details = []
        tags: dict[str, int] = {}
        for pred_raw, ex in zip(predictions, examples):
            pred = extract_pi4pc_answer(pred_raw)
            ref = ex.reference
            gold = set(ref.get("gold", []))
            silver = set(ref.get("silver", []))
            is_gold = pred is not None and pred in gold
            is_silver = pred is not None and pred in silver
            if is_gold:
                gold_hits += 1
                total_scores += 2
            elif is_silver:
                silver_hits += 1
                total_scores += 1
            if pred is not None:
                valid += 1
            ts = []
            if not (pred_raw or "").strip():
                ts.append("empty_output")
            elif pred is None:
                ts.append("unparseable_output")
            elif is_gold:
                ts.append("correct")
            elif is_silver:
                ts.append("silver_hit")
            else:
                ts.append("wrong_option")
            for t in ts:
                tags[t] = tags.get(t, 0) + 1
            details.append(
                {
                    "id": ex.id,
                    "pred": pred,
                    "gold": sorted(gold),
                    "silver": sorted(silver),
                    "gold_hit": is_gold,
                    "silver_hit": is_silver,
                    "tags": ts,
                }
            )
        total = len(predictions)
        return {
            "metric_name": "gold_hit_rate",
            "score": gold_hits / total * 100 if total else 0.0,
            "custom_score": (total_scores / total / 2 * 100) if total else 0.0,
            "accuracy": ((gold_hits + silver_hits) / total * 100) if total else 0.0,
            "gold_hits": gold_hits,
            "silver_hits": silver_hits,
            "valid_count": valid,
            "total_count": total,
            "error_tags": tags,
            "details": details,
        }


def select_examples(examples: list, n: int | None, seed: int = 42) -> list:
    if n is None or n >= len(examples):
        return list(examples)
    rng = seeded_rng("select", n, seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    idx = sorted(idx[:n])
    return [examples[i] for i in idx]


TASK_REGISTRY = {
    "chemcotbench_mol_edit": MolEditTask,
    "mol_edit": MolEditTask,
    "aime25": lambda: AimeTask("aime25"),
    "aime24": lambda: AimeTask("aime24"),
    "panorama_pi4pc": Pi4pcTask,
    "pi4pc": Pi4pcTask,
}

# Additional FT-Dojo tasks live in tasks_extra to keep this module manageable.
from .tasks_extra import get_extra_tasks as _get_extra_tasks  # noqa: E402

TASK_REGISTRY.update(_get_extra_tasks())


def get_task(name: str):
    if name not in TASK_REGISTRY:
        raise KeyError(f"Unknown task {name}; choose from {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[name]()
