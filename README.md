# Bayesian-RSI: Posterior-Guided Recursive Self-Improvement of LLMs

**Sample-efficient recursive self-improvement (RSI) for LLMs with a Bayesian outer decision layer over gradient-based training.**

In recursive self-improvement, every generation requires an expensive fine-tuning and evaluation round. With limited compute, the goal is not to search as many recipes as possible, but to choose **which few experiments are worth running**. Bayesian-RSI treats each generation as a decision problem over a shared mixed-training recipe: it maintains a posterior over global data/training interventions, selects informative candidates, updates its belief from observed validation outcomes, and carries evidence across generations.

This repository contains:
- the **FT-Dojo task suite** used in our 13-task study (9 training tasks + 4 blind/held-out tasks), with data adapters and evaluators;
- a self-contained **LoRA SFT training/evaluation stack** (PyTorch + Transformers + PEFT, no external teacher API);
- three comparable pipelines sharing the same mixed-training backbone:
  1. **Direct mixed baseline** (no search),
  2. **Heuristic-RSI** (FT-Dojo / FT-Agent style global recipe search),
  3. **Bayesian-RSI** (posterior-guided global recipe search).

## Why sample efficiency?

A single RSI trial means materializing a mixed dataset, fine-tuning a model, and evaluating it. If compute is unlimited, a heuristic can simply try thousands of recipes. Bayesian-RSI is motivated by the realistic regime where each trial is expensive:

- maintain a probability ledger over global interventions (data processing, mixing, training configuration);
- use the posterior / BED-style utility to spend the next few trials on the most promising or informative recipes;
- update the posterior from validation outcomes and reuse it in later generations.

The primary evaluation metric should therefore be **held-out test quality at a fixed number of mixed SFT trials / GPU-hours** (or trials needed to reach a target test score), rather than wall-clock time with unlimited parallel candidates.

---

## Methods at a glance

All three methods share the same base model, task splits, per-task data cap (384 records/task), anchor recipe, mixed SFT hyperparameters, 4 generations, and final evaluation protocol. Only the recipe-selection layer differs.

### 0. Direct mixed baseline (no search)

- Uses each task's configured base data plan (materialized once and cached).
- Every generation pools all 9 training tasks' data + Alpaca anchors and applies one unified LoRA SFT round to `M_t`, producing `M_{t+1}`.
- No per-task search, no probes, no Bayesian ledger, no coaching trajectories.
- Only the final `M_G` is evaluated on the full validation/test slices.

Entry point: `python3 -m bayesian_rsi.direct_mixed --config configs/ftdojo_baseline.json`.

### 1. Heuristic-RSI (FT-Dojo / FT-Agent style, global mixed dataset)

Each generation runs **4 candidates in parallel on 4 devices**:

- `cand0`: incumbent (current best global recipe);
- `cand1..3`: three distinct global recipe bundles proposed by an FT-Agent-style LLM prompt (1–4 changes per candidate across data processing and training settings).

Each candidate is a mixed LoRA SFT trained from `M_t` and evaluated on a fixed validation subset of all 9 training tasks. The highest-validation candidate is merged into `M_{t+1}` and its recipe becomes the incumbent for the next generation. The LLM receives the candidate history and aggregate validation error tags.

Entry point: `python3 -m bayesian_rsi.mixed_global --config configs/ftdojo_global_heuristic.json --method heuristic`.

### 2. Bayesian-RSI (posterior-guided global mixed dataset)

Uses the same 4-candidate, 4-device generation structure, but replaces bundled guesses with explicit posterior reasoning:

1. The LLM proposes 3–4 mutually exclusive **single-factor global suspects** (each changes one factor of the pooled mixed recipe).
2. `HypothesisBelief` combines LLM priors with the hierarchical `BayesianLedger` (Beta-Binomial success posterior + Normal effect-size posterior) and selects suspects using expected utility / information gain (`select_probe`).
3. The incumbent + top 3 selected suspects run as 4 parallel mixed SFT candidates, evaluated on the same validation subsets.
4. Observed changes relative to the incumbent update the ledger (`s`, `n`, `effect_sum`, `effect_sq_sum`) and are persisted to `ledger.json` for future generations.
5. The best-validation candidate is merged into `M_{t+1}`; the validated/winning recipe is carried forward as the incumbent.

Entry point: `python3 -m bayesian_rsi.mixed_global --config configs/ftdojo_global_bayesian.json --method bayesian`.

### Global search space

Changes apply globally to the pooled mixed dataset and mixed training recipe (not per task):

| Group | Factors |
|---|---|
| Data processing | `data.dedup`, `data.cot_mode` (`none`/`raw_cot`/`struct_cot`), `data.subtask_balanced`, `data.format_contract`, `data.require_valid_json` |
| Mixing | `mix.per_task_records` (`128/192/256/384`), `mix.anchor_ratio` (`0.05/0.1/0.2`) |
| Training | `train.lora_rank` (`8/16/32`), `train.learning_rate` (`3e-5..2e-4`), `train.num_steps` (`200/300/400/600`), `train.max_seq_len` (`512/768/1024/1536`) |

Candidate selection uses a fixed validation subset (up to 32 examples per training task) to keep each RSI generation affordable. Final reporting uses the full held-out test splits of all 13 tasks. Validation is used for search/selection only; test is never used for search.

---

## Repository layout

```text
bayesian_rsi/
  tasks.py, tasks_extra.py   # FT-Dojo task adapters, prompts, evaluators (13 tasks)
  data.py                    # Data plans, materialization, anchors, factor space
  training.py                # LoRA SFT training, adapter save, adapter merge (PyTorch/PEFT)
  inference.py               # Model loading, batching, generation helpers
  experiment.py              # Single-experiment runner: data -> LoRA SFT -> eval
  crossgen.py                # Pooled mixed-dataset builder + crossgen SFT runner
  direct_mixed.py            # Direct mixed-training baseline (no search)
  mixed_candidate.py         # Candidate worker: train one mixed recipe + validation eval; merge worker
  mixed_global.py            # Global pooled-mixed Heuristic-RSI / Bayesian-RSI loop
  bayes.py                   # HypothesisBelief, BED/EIG probe selection, GP-BO helpers
  ledger.py                  # Hierarchical Beta-Binomial / Normal probability ledger
  coach.py                   # LLM coach prompts (heuristic bundles, suspects, M-open)
  mopd.py                    # Optional multi-teacher on-policy distillation crossgen (experimental)
  loop.py                    # Legacy per-task RSI loop + shared orchestrator utilities
configs/
  ftdojo_baseline.json           # Direct mixed baseline
  ftdojo_global_heuristic.json   # Global mixed-dataset Heuristic-RSI (4-device candidate pool)
  ftdojo_global_bayesian.json    # Global mixed-dataset Bayesian-RSI (4-device candidate pool)
scripts/
  download_ftdojo_datasets.py    # Download FT-Dojo raw datasets into data/ftdojo
  download_ftdojo_remaining.py   # Direct-URL downloader for remaining datasets
  summarize_run.py               # Summarize run directories (v0 legacy format + reports)
docs/
  ARCHITECTURE.md                # Detailed pipeline/implementation notes
  EXPERIMENTS.md                 # 13-task benchmark setup, splits, baseline results, protocol
tests/
  test_core.py                   # Unit tests (evaluators, ledger, belief, BO, data)
```

## Installation

```bash
git clone https://github.com/DataArcTech/Bayesian-RSI.git
cd Bayesian-RSI
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Main dependencies: `torch`, `transformers`, `peft`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `pyarrow`, `rdkit`, `sympy`. Dataset download scripts additionally use `huggingface_hub` and `requests`.

## Data and model setup

The default configs expect:

- datasets under `data/ftdojo/`
- base model at `models/Qwen2.5-7B-Instruct/`

You can override `data_root`, `output_root`, and `base_model` in any config file. To download the FT-Dojo raw datasets:

```bash
export FTDOJO_DATA_ROOT=data/ftdojo
python scripts/download_ftdojo_datasets.py
python scripts/download_ftdojo_remaining.py
```

The 9 training tasks are `chemcotbench_mol_edit`, `chemcotbench_mol_und`, `chemcotbench_mol_opt`, `chemcotbench_reaction`, `aime24`, `aime25`, `tablebench_data_analysis`, `tablebench_fact_checking`, and `tablebench_numerical_reasoning`. The 4 blind/held-out tasks are `panorama_pi4pc`, `panorama_par4pc`, `panorama_noc4pc`, and `FinanceIQ_gen`. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the aligned split protocol.

## Quick start

All commands assume the working tree contains the config paths; edit `cards_by_method` / `eval_cards_by_method` if your machine exposes different accelerator indices.

### 1) Direct mixed baseline

```bash
python3 -m bayesian_rsi.direct_mixed --config configs/ftdojo_baseline.json
```

### 2) Heuristic-RSI and Bayesian-RSI (4 devices each, can run in parallel)

The parent process pins the coach to `cuda:0` relative to its visible-device list; candidate jobs are assigned absolute device ids from `cards_by_method`. The provided global configs use devices `0–3` for Heuristic-RSI and `4–7` for Bayesian-RSI. Use separate visible-device settings if your launcher exposes a subset; a typical two-process launch on an 8-device host is:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m bayesian_rsi.mixed_global \
  --config configs/ftdojo_global_heuristic.json --method heuristic &

CUDA_VISIBLE_DEVICES=4 python3 -m bayesian_rsi.mixed_global \
  --config configs/ftdojo_global_bayesian.json --method bayesian &
```

The global loop supports `--resume-from-gen N` to resume from a saved `models/MN` and `state.json`.

Useful config switches:
- `generations`: number of RSI generations (default 4);
- `mixed_num_candidates`: candidates per generation (default 4: incumbent + 3 new);
- `mixed_val_subset_size`: per-task validation examples used for candidate selection (default 32);
- `cards_by_method` / `eval_cards_by_method`: allowed device pool per method.

### Outputs

Runs are written under `<output_root>/<run_name>/<method>/`:

```text
run_name/
  <method>/
    state.json / ledger.json        # Bayesian ledger + best recipe/state
    gen0/
      candidates/cand{0..3}/        # candidate adapters, mixed_data.jsonl, candidate_result.json, job.log
      merge/                        # merge result for the winning candidate
      gen_summary.json
      heuristic_proposals.json or bayesian_proposals.json (per method)
    models/M1, M2, M3, M4           # merged generation models
    eval/                           # final evaluation caches/results
    REPORT.md
    run_summary.json
```

`REPORT.md` includes per-generation incumbent/candidate validation scores, winning recipe changes, and the final M_G val/test table.

## Tests

```bash
PYTHONPATH=. python -m pytest tests/test_core.py -q
```

Data-dependent tests are skipped automatically if no dataset root is present. To run them explicitly:

```bash
BAYESIAN_RSI_DATA_ROOT=data/ftdojo PYTHONPATH=. python -m pytest tests/test_core.py -q
```

## Preliminary result: direct mixed baseline

The baseline uses a **fixed pooled mixed recipe** for 4 generations (one mixed SFT per generation, no search, no trajectories). The table below reports held-out **test** averages from a single seed run (9 training tasks / 4 blind tasks / all 13 tasks):

| Model | 9 train test | 4 blind test | 13 task test |
|---|---:|---:|---:|
| M0 | 26.05 | 50.54 | 33.59 |
| M1 | 32.09 | 39.93 | 34.51 |
| M2 | 30.70 | 40.05 | 33.58 |
| M4 | **32.47** | **40.26** | **34.86** |

This baseline is intentionally cheap and strong: it is the lower-compute reference against which Heuristic-RSI and Bayesian-RSI should be compared at matched numbers of mixed SFT trials / device-hours. Global Heuristic-RSI and Bayesian-RSI runs produce complete per-generation and final-test reports in the same format; report all experiments with their trial budgets so sample efficiency is explicit.

## Relationship to other components

- **FT-Dojo / FT-Agent task definitions**: task prompts, data adapters, and evaluators follow the FT-Dojo/RD-Agent benchmark conventions; this repository provides a standalone lightweight implementation.
- **Bayesian-Agent**: Bayesian-Agent models posterior skill reliability with naive-Bayes-style updates. Bayesian-RSI upgrades this outer Bayesian decision layer to **MDA**, maintaining structured posterior beliefs over competing global training/data hypotheses together with expected-information-gain selection, hierarchical ledger updates, GP-BO/local search, and M-open escalation across generations.
- **Legacy per-task loop**: `bayesian_rsi/loop.py` + `bayes.py` + `ledger.py` also contain the earlier per-task exploration loop used during development; the public configs focus on the pooled global-mixed baseline and search pipelines. `mopd.py` is an optional experimental multi-teacher distillation crossgen path.

## Citation

If you use this repository, please cite:

```bibtex
@article{bayesian_rsi_2026,
  title   = {Bayesian-RSI: Posterior-Guided Recursive Self-Improvement of LLMs},
  author  = {Bayesian-RSI Team},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Apache-2.0 (see [LICENSE](LICENSE)).
