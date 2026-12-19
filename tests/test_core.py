import json
import os
from pathlib import Path

import pytest

from bayesian_rsi.bayes import HypothesisBelief, decode_point, encode_point, propose_bo_point, select_probe
from bayesian_rsi.data import clamp_data_plan, clamp_train_plan, materialize_training_examples
from bayesian_rsi.ledger import BayesianLedger
from bayesian_rsi.tasks import (
    AimeTask,
    EvalExample,
    MolEditTask,
    Pi4pcTask,
    answers_equivalent,
    create_pi4pc_prompt,
    extract_boxed,
)
from bayesian_rsi.utils import extract_json_object

DATA_ROOT = Path(os.environ.get("BAYESIAN_RSI_DATA_ROOT", "data/ftdojo"))


def test_extract_json_object():
    text = 'blah {"a": 1, "b": {"c": 2}} tail'
    assert extract_json_object(text) == {"a": 1, "b": {"c": 2}}
    assert extract_json_object("```json\n{\"x\": [1,2,]}\n```") == {"x": [1, 2]}
    assert extract_json_object("no json here") is None


def test_boxed_and_math_equiv():
    assert extract_boxed("work \\boxed{42} done") == "42"
    assert extract_boxed("x \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert extract_boxed("\\boxed{ 042 }") == "042"
    assert extract_boxed("no box") is None
    assert answers_equivalent("042", 42)
    assert answers_equivalent("\\frac{1}{2}", "0.5")
    assert not answers_equivalent("41", "42")


def test_pi4pc_prompt_and_evaluator():
    item = {
        "application_number": "123",
        "claim_number": 1,
        "context": json.dumps({"title": "T", "abstract": "A", "claims": [{"claimNumber": 1, "claim_text": "C1"}]}),
        "prior_art_specification": json.dumps({"patent_id": "P", "title": "PT", "abstract": "PA", "specification": "SPEC"}),
        "options": json.dumps({"17": "para 17", "3": "para 3"}),
        "gold_answers": [17],
        "silver_answers": [],
        "negative_answers": [3],
    }
    prompt = create_pi4pc_prompt(item, "zero-shot")
    assert "Claim 1" in prompt and "17: para 17" in prompt and "SPEC" in prompt and '{"answer": ##}' in prompt
    task = Pi4pcTask()
    ex = EvalExample(
        id="x",
        prompt=prompt,
        reference={"gold": [17], "silver": [3], "negative": []},
        meta={"option_keys": ["17", "3"]},
    )
    res = task.evaluate(['{"answer": 17}', '{"answer": 3}', "garbage"], [ex, ex, ex])
    assert res["gold_hits"] == 1
    assert res["silver_hits"] == 1
    assert res["custom_score"] == pytest.approx(50.0)
    assert res["valid_count"] == 2


def test_mol_edit_evaluator():
    task = MolEditTask()
    ex = EvalExample(
        id="m1",
        prompt="q",
        reference="CCO",
        meta={
            "subtask": "add",
            "source_smiles": "CC",
            "reference": "CCO",
            "added_group": "hydroxyl",
            "removed_group": "",
            "group_a": "hydroxyl",
            "group_b": "",
        },
    )
    res = task.evaluate(['{"output": "CCO"}', '{"output": "not_a_real_molecule"}'], [ex, ex])
    # with rdkit, first should be valid+correct; second invalid
    assert res["total_count"] == 2
    assert res["valid_rate"] >= 50.0


def test_ledger_partial_pooling():
    led = BayesianLedger()
    for _ in range(5):
        led.update("data.cot_mode", "mol_edit", True, 12.5)
    led.update("data.cot_mode", "aime25", False, -6.0)
    p_mol, _ = led.posterior_success("data.cot_mode", "mol_edit")
    p_aime, _ = led.posterior_success("data.cot_mode", "aime25")
    assert p_mol > 0.7
    assert 0.2 < p_aime < p_mol  # borrowed global strength but reflects task failure
    e_mol, _ = led.posterior_effect("data.cot_mode", "mol_edit")
    assert e_mol > 0


def test_hypothesis_belief_and_probe():
    suspects = [
        {"id": "H1", "factor": "data.cot_mode", "value": "raw_cot", "prior_confidence": 0.5},
        {"id": "H2", "factor": "train.learning_rate", "value": 2e-4, "prior_confidence": 0.3},
        {"id": "H3", "factor": "data.format_contract", "value": True, "prior_confidence": 0.2},
    ]
    belief = HypothesisBelief(suspects, None, task="t")
    assert abs(sum(belief.probs) - 1.0) < 1e-9
    eigs = [belief.expected_information_gain(i) for i in range(3)]
    assert all(e >= -1e-9 for e in eigs)
    idx, info = select_probe(belief, None, "t")
    assert 0 <= idx < 3 and "eig" in info
    h0 = belief.entropy
    old = belief.probs[idx]
    belief.update_from_outcome(idx, True)
    assert belief.probs[idx] > old
    assert belief.entropy <= h0 + 1e-9


def test_bo_roundtrip():
    dp = clamp_data_plan({"max_samples": 384})
    tp = clamp_train_plan({"learning_rate": 1e-4, "lora_rank": 8, "num_steps": 36, "max_seq_len": 512})
    x = encode_point(dp, tp)
    assert x.shape == (5,)
    dp2, tp2 = decode_point(x, dp, tp)
    assert dp2["max_samples"] == 384
    assert abs(tp2["learning_rate"] - 1e-4) / 1e-4 < 0.3
    assert tp2["lora_rank"] == 8
    obs = [
        {"x": encode_point(dp, tp), "score": 30.0, "cost": 100},
        {"x": encode_point(clamp_data_plan({"max_samples": 512}), clamp_train_plan({"learning_rate": 2e-4, "lora_rank": 16, "num_steps": 60, "max_seq_len": 512})), "score": 38.0, "cost": 200},
    ]
    dp3, tp3, info = propose_bo_point(obs, base_data=dp, base_train=tp)
    assert "proposed" in info
    assert dp3["max_samples"] in (64, 128, 256, 384, 512, 1024)


def test_materialize_tasks_small():
    if not DATA_ROOT.exists():
        pytest.skip("local datasets not present")
    ex = materialize_training_examples(
        "chemcotbench_mol_edit",
        DATA_ROOT,
        {"max_samples": 12, "max_prompt_chars": 4000, "cot_mode": "struct_cot", "subtask_balanced": True, "format_contract": True},
    )
    assert 9 <= len(ex) <= 16
    assert all("Output requirement" in e["prompt"] for e in ex)
    ex2 = materialize_training_examples("aime25", DATA_ROOT, {"max_samples": 8, "cot_mode": "raw_cot", "max_prompt_chars": 4000})
    assert len(ex2) == 16
    assert all("\\boxed{" in e["response"] for e in ex2)
    task = AimeTask("aime25")
    val = task.load_eval_examples(DATA_ROOT, "validation")
    test = task.load_eval_examples(DATA_ROOT, "test")
    assert len(val) == 15 and len(test) == 15
