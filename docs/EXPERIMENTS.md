# Experiments: 13-task FT-Dojo benchmark protocol

This document records the shared evaluation protocol used by the baseline,
Heuristic-RSI, and Bayesian-RSI in this repository.

## Tasks

### 9 training tasks
1. `chemcotbench_mol_edit`
2. `chemcotbench_mol_und`
3. `chemcotbench_mol_opt`
4. `chemcotbench_reaction`
5. `aime24`
6. `aime25`
7. `tablebench_data_analysis`
8. `tablebench_fact_checking`
9. `tablebench_numerical_reasoning`

### 4 blind / held-out tasks
1. `panorama_pi4pc`
2. `panorama_par4pc`
3. `panorama_noc4pc`
4. `FinanceIQ_gen`

Blind tasks are never used to train the shared model or to select global recipes;
they are only evaluated to measure out-of-domain transfer.

## Evaluation slices

For each task, the available labelled data is split deterministically:
- validation slice: first `min(100, len // 2)` examples per subdataset/subtask/subject;
- test slice: last slice of the same size, non-overlapping with validation.

Training tasks use these slices for full validation/test evaluation. The 4 blind
tasks use 100 examples for each of val/test for the PANORAMA tasks and 472/472
for FinanceIQ in the aligned setup; exact sizes are stored under each task's
`eval_sizes` in the configs.

The RSI search never consumes test labels:
- intermediate search evaluates only validation data;
- global mixed search candidates evaluate a fixed validation subset of at most
  32 examples per training task;
- only the final `M_G` is evaluated on full validation/test splits;
- reported conclusions use held-out **test** metrics.

## Budget accounting

A "trial" is one candidate mixed LoRA SFT + validation evaluation. The direct
baseline uses one trial per generation (4 trials for 4 generations). Global
Heuristic-RSI and Bayesian-RSI use `mixed_num_candidates` trials per generation
(default 4: incumbent + 3 new candidates) and can run those trials in parallel
on a candidate device pool. Because wall-clock parallelism does not reduce
total device work, report both:
- number of mixed SFT trials;
- device-hours (or GPU-hours);
- final held-out test at a fixed trial/device-hour budget;
- trials needed to reach a given test level.

## Preliminary baseline result

Direct mixed baseline, single seed, held-out test averages:

| Model | 9 train test | 4 blind test | 13 task test |
|---|---:|---:|---:|
| M0 | 26.05 | 50.54 | 33.59 |
| M1 | 32.09 | 39.93 | 34.51 |
| M2 | 30.70 | 40.05 | 33.58 |
| M4 | 32.47 | 40.26 | 34.86 |

The baseline uses a fixed pooled recipe with no search. Global search reports
are written by `mixed_global.py` to `REPORT.md` and include candidate-level
validation scores and the final M_G test table.
