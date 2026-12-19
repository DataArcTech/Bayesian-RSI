# Architecture

Bayesian-RSI is a self-contained LLM recursive self-improvement stack built on
FT-Dojo task adapters. This note summarizes the data, training, and search
pipelines.

## 1. Data and task layer

- `bayesian_rsi/tasks.py` and `tasks_extra.py`: task classes with prompt
  builders, dataset loaders, and evaluators for ChemCoTBench, AIME, TableBench,
  PANORAMA, FinanceIQ, etc.
- `bayesian_rsi/data.py`: deterministic data plans (filtering, deduplication,
  subtask balancing, format contract, CoT modes), anchor loading, and
  materialization into chat records.
- `training_data` is built from task examples with a deterministic shuffle and
  capped at a configurable number of records per task.

## 2. Single-trial training and evaluation

`bayesian_rsi/experiment.py` runs one independent trial:
1. materialize task data under a data plan;
2. LoRA SFT with plain PyTorch + Transformers + PEFT (prompt-masked labels,
   cosine schedule, gradient checkpointing);
3. evaluate predictions with task-specific metrics and error-tag summaries;
4. save adapter, merged model (when requested), metrics, and timing JSON.

`inference.py` and `training.py` contain loading, batching/generation, LoRA
training, and LoRA merging helpers. No external teacher API or agent runtime is
required.

## 3. Shared mixed-training backbone

`bayesian_rsi/crossgen.py` builds a pooled mixed dataset from selected per-task
data files plus Alpaca anchors, optionally adds coaching trajectories, then:
- trains a LoRA adapter from the current `M_t` with the mixed-training plan;
- merges the adapter into a standalone `M_{t+1}` model directory.

The pooled recipe is: up to 384 records per training task, anchor ratio 0.1
(384 anchors by default), LoRA rank 16, lr 8e-5, 400 steps, max sequence length
768.

### Direct mixed baseline (`direct_mixed.py`)

- Materializes each task once with the fixed base data plan.
- Each generation trains one mixed LoRA SFT from `M_t` on the fixed pooled
  dataset + anchors.
- No search, no candidate pool, no coaching trajectories.
- Final model `M_G` is evaluated on full val/test splits.

## 4. Global pooled-mixed search (`mixed_global.py`, `mixed_candidate.py`)

Both heuristic and Bayesian search operate on **one global mixed recipe**, not
per task. A recipe contains:
- a global `data_plan` for data processing;
- mixing parameters: `per_task_records`, `anchor_ratio`, `anchor_count`;
- a `train_plan` for the mixed LoRA SFT.

### Candidate execution (`mixed_candidate.py`)

Each candidate job:
1. materializes all training tasks using the candidate global data plan;
2. pools them with anchors using `build_crossgen_records`;
3. trains a LoRA adapter from the current `M_t`;
4. evaluates the adapter on the fixed validation subset (<=32 examples/task
   across all 9 training tasks) and writes `candidate_result.json`.

The winning candidate adapter is merged into `models/M_{t+1}` by a merge job.

### Heuristic-RSI

`mixed_global.py --method heuristic`:
- `cand0`: incumbent best recipe;
- `cand1..3`: FT-Agent-style LLM proposals, each bundling 1-4 global changes;
- 4 candidates train/evaluate in parallel over the method's device pool;
- highest validation-average candidate is merged and its recipe becomes the new
  incumbent;
- candidate history and aggregate validation error tags are included in the
  next generation's LLM prompt.

### Bayesian-RSI

`mixed_global.py --method bayesian`:
- LLM proposes 4 mutually exclusive single-factor global suspects;
- `HypothesisBelief` (`bayes.py`) blends LLM priors with the hierarchical
  `BayesianLedger` (`ledger.py`): Beta-Binomial posterior success probability
  plus Normal effect-size posterior with partial pooling;
- `select_probe` chooses candidates by expected effect + expected information
  gain (BED-style utility);
- `cand0` = incumbent, `cand1..3` = selected single-factor suspects;
- observed validation deltas relative to incumbent update the ledger
  (`ledger.json`), which is carried across generations;
- best candidate model becomes `M_{t+1}`.

Search factors are listed in `README.md` and defined in `MIX_MENU` at the top
of `mixed_global.py`.

## 5. Legacy per-task loop

`bayesian_rsi/loop.py` implements the earlier per-task exploration loop used
during development:
- FT-Dojo/FT-Agent style bundled proposals per task (heuristic);
- per-task hypothesis belief -> BED probes -> MAP full run -> GP-BO -> M-open
  (Bayesian);
- per-task trained data and evidence-filtered trajectories are pooled into the
  same crossgen SFT step.

It shares `RSIOrchestrator`, `load_config`, `run_job`, and reporting utilities
with the global pipeline. The public configs target the pooled global-mixed
baseline and search methods; the per-task loop remains available as a reference
implementation.

## 6. Optional MOPD crossgen

`bayesian_rsi/mopd.py` contains an optional experimental multi-teacher
on-policy distillation path (task expert adapters -> token top-k teacher scoring
-> student distillation with trajectory/anchor/gold SFT regularization). It is
not required for the main mixed-training baseline or global search pipeline.

## 7. Reproducibility notes

- Seeds are stored in configs (`seed: 42`) and passed to data, training, and
  evaluation where supported.
- `run_summary.json` and per-generation `gen_summary.json` capture candidate
  scores, recipes, validation averages, model paths, and timings.
- `REPORT.md` is generated for each run with generation-level candidate scores
  and final full val/test tables.
- Only the final `M_G` is used for the held-out test comparison; validation is
  used for search/selection.
