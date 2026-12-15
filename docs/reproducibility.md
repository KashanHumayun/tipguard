# Reproducibility guide

This document lets an external researcher rebuild every data product, every experiment (exp00 to exp21) and the frozen final detector from a fresh clone plus the official Challenge 3.10 dataset.

Everything below was derived by reading the scripts in this repository. Runtimes and sizes are quoted only where a report, log or the experiment log states them; otherwise they are marked "not recorded". The one exception is the "Disk (observed)" column of the synthetic-set table, which comes from `du` on the author's machine and is labelled as such.

## Conventions

- Run every script from the repository root as `PYTHONPATH=. .venv/bin/python <script> [args]`. All commands below follow this form (`-m` form for two modules).
- Some scripts honour `OMP_NUM_THREADS` and (feature extraction only) `EXTRACT_WORKERS`. The values shown are the ones written in each script's docstring or in the experiment log. They are performance settings. Whether they change results at the last floating-point digit was not tested.
- Data products go to git-ignored `data/processed/`. Metrics and figures go to git-ignored `results/metrics/` and `results/figures/`. Only `configs/cv_folds_train.json` and the docs are tracked.
- The official package lives read-only in `data/raw/tip_degradation_dataset/`. Download, SHA-256 check and the two Python environments are described in [README.md](../README.md#setup-macos-apple-silicon-tested-linux-should-work). They are not repeated here. Everything below assumes `.venv` (project environment) exists and the official environment (`setup_env.sh`) works.
- Official validation scans are never decoded or scored by any experiment. Generators read only the validation manifest's seed fields to prove their seeds are disjoint.
- Experiment-log entries are in [experiment_log.md](experiment_log.md). Anchors follow GitHub's heading slug rules.

## Overview

```mermaid
flowchart TD
    DS[Official dataset<br/>data/raw/tip_degradation_dataset] --> BASE[S0.2 official score.py run<br/>pred_baseline_train]
    DS --> DEC[S0.3 decode_cache<br/>decoded/train]
    BASE --> SEED[S0.4 cv_eval main<br/>leaderboard seed]
    DEC --> E01[exp01 features/train, exp01_z]
    DEC --> E02[exp02 trackers, ghost p_deg]
    DEC --> E03[exp03 bounds, D3 CV, D3 model]
    E01 --> E03
    E01 --> E05[exp05 classifier] --> E11[exp11]
    E03 --> E06[exp06 reconstruction]
    DEC --> TRUTH[exp04 train_truth<br/>synth/train_truth]
    TRUTH --> E06
    DS -. seeds only .-> GEN
    subgraph GEN[Synthetic sets, data/processed/synth]
      A[synthA, synthTrain<br/>exp04] 
      B[synthTrain2, synthHard<br/>exp10]
      C[synthSwitch, switchTest<br/>exp14, needs exp12 plan.json]
      D[obsTest, obsTrain<br/>exp18/gen]
      F[synthB<br/>exp20]
    end
    E12P[exp12 plan.py<br/>plan.json] --> C
    E12P --> D
    GEN --> X[exp09 extract.py<br/>exp09/feats/set]
    DEC --> X
    X --> E09[exp09 train_eval<br/>model_full.pkl]
    X --> E10[exp10 train_eval<br/>models n3000, n3000_hard]
    X --> E13[exp13 ghost stack]
    X --> E14[exp14 hard_switch model]
    E09 --> E12[exp12 counterfactual]
    E10 --> E16[exp16 trade-off]
    E14 --> E16
    E10 --> E19[exp19 bag of 9]
    E19 --> E18D[exp18 train_D<br/>modelD_seed0-8.pkl]
    X --> E18D
    E18D --> E20[exp20 k selection on synthB]
    E19 --> E20
    E14 --> E20
    E10 --> E20
    E18D --> E21[exp21 freeze.py<br/>final/tipguard_bagD.pkl]
    E13 --> E15[exp15 headroom]
    E10 --> E15
```

Diagnostic and audit experiments (exp07, exp08, exp15, exp17) consume existing predictions or models and do not produce training data.

## Stage 0: shared data products

Do these once, in this order. Section "Per-experiment reproduction" refers back to these step numbers.

### S0.1 Environments

See the README link above. The project environment must have `requirements-lock.txt` (or `requirements.txt`) installed. The official environment is needed only for S0.2.

### S0.2 Official baseline predictions on train (manual, uses the official CLI)

No script in this repository creates `data/processed/pred_baseline_train/`. It comes from the official scorer. The command is recorded in `experiments/exp00_baseline/config.json` (`official_command`). With the README's convention (cwd = package folder, output path relative to it):

```bash
cd data/raw/tip_degradation_dataset
sh setup_env.sh python code/evaluation/score.py run \
  --detector evaluation.baseline:BaselineDetector \
  --manifest data/gated/train/manifest.json --scans data/gated/train \
  --out ../../processed/pred_baseline_train --workers 4
cd ../../..
```

- Output: `data/processed/pred_baseline_train/scan_train_*.npz` (150 files) and `run.json`.
- Size: about 536 MB (observed). Runtime: 2 min wall with 4 workers (`experiments/exp00_baseline/REPORT.md`).
- Consumers: exp00, exp01 (`cusum_cv.py`, `explore_scale_floor.py`), exp02 (`eval_trackers.py`), exp03 (`common.py`), exp06, exp08, exp15 and `cv_eval.py`.

### S0.3 Decoded train cache

```bash
PYTHONPATH=. .venv/bin/python -m src.preprocessing.decode_cache --split train --workers 4
```

- Output: `data/processed/decoded/train/<scan_id>.npy`, float32 array of shape (2, Ny, Nx) (trace, retrace). Resumable (skips existing files).
- Size: about 1.2 GB (observed). Runtime: not recorded.
- `--split val` exists but is never used by any experiment.
- Consumers: every experiment that reads official train scans.

### S0.4 Seed the shared leaderboard

```bash
PYTHONPATH=. .venv/bin/python -m src.evaluation.cv_eval
```

- Needs S0.2 and the official manifests. Writes `results/metrics/leaderboard/official_baseline{.json,_per_scan.csv}` and `do_nothing*`, then regenerates the tracked file `docs/leaderboard.md` (every later `evaluate()` call that finishes with `build_leaderboard()` regenerates it from whatever leaderboard JSONs exist).
- The CV folds come from the tracked `configs/cv_folds_train.json`. If that file is deleted, `fold_of()` regenerates it with `StratifiedKFold(5, shuffle=True, random_state=20261215)` over class x pitch.
- Consumers: exp05 (reads `official_baseline.json`), exp06 (`official_baseline_per_scan.csv`), exp09 and later (paired comparisons).
- Runtime: not recorded.

### S0.5 Create output directories that scripts do not create

Three scripts write into directories they never create (see Known gaps). On a fresh clone run once:

```bash
mkdir -p data/processed/exp05/cert data/processed/exp06 data/processed/exp12
```

### S0.6 Official-train truth (exp04)

```bash
PYTHONPATH=. .venv/bin/python experiments/exp04_synth/reproduce_train.py
PYTHONPATH=. .venv/bin/python experiments/exp04_synth/radius_truth_nonanalytic.py
```

- Output: `data/processed/synth/train_truth/<scan_id>.npz`. `reproduce_train.py` writes the 132 analytic scans (true surface, radius, kernels). `radius_truth_nonanalytic.py` adds the 18 scans without a shipped base image (radius only, `has_surface=False`). Both need S0.3.
- Size: 1.0 GB. Per-scan simulation time: 0.84 s mean, 10 s max (`exp04_synth/REPORT.md`). Total runtime: not recorded.
- Consumer: exp06 `surface_eval.py`.

### S0.7 Synthetic sets

All generators draw per-scan seeds from a dedicated `SeedSequence(master_seed)` and assert disjointness from all official train and val manifest seeds (and from earlier synthetic manifests when present). Generation is resumable: existing `.npz` plus `.json` files are reused, so delete a partial set before re-running if you changed anything.

| Set | Scans | Command (in order) | Needs | Master seed | Report/log runtime | Disk |
|---|---:|---|---|---|---|---|
| synthA | 100 | `PYTHONPATH=. .venv/bin/python experiments/exp04_synth/generate.py synthA` | official manifests | 2026121504 | 51 s wall, 3 procs (exp04 REPORT) | 1.6 GB (report) |
| synthTrain | 1000 | `PYTHONPATH=. .venv/bin/python experiments/exp04_synth/generate_stream.py synthTrain` | none | 2026121506 | 725 s wall, 3 procs (exp04 REPORT) | 7.8 GB (report) |
| synthTrain2 | 2000 | `PYTHONPATH=. .venv/bin/python experiments/exp10_scale/generate_stream.py synthTrain2` | none | 2026121510 | not recorded | 16 GB observed |
| synthHard | 400 | `PYTHONPATH=. .venv/bin/python experiments/exp10_scale/generate_stream.py synthHard` | none | 2026121511 | not recorded | 3.1 GB observed |
| exp12 plan | 1000 scored curves | `PYTHONPATH=. .venv/bin/python experiments/exp12_counterfactual/plan.py` (see exp12) | S0.5 | 2026121512 | not recorded | small |
| synthSwitch | 400 | `OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp14_switch/generate.py synthSwitch switchTest` | exp12 `plan.json` | 2026121514 | 95 s + 24 s, 7 workers (exp14 REPORT) | 3.1 GB observed |
| switchTest | 80 | (same command as synthSwitch) | exp12 `plan.json` | 2026121515 | (included above) | 641 MB observed |
| obsTest | 280 | `OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/gen/generate.py obsTest obsTrain` | exp12 `plan.json` | 2026121518 | not recorded | 2.2 GB observed |
| obsTrain | 420 | (same command as obsTest) | exp12 `plan.json` | 2026121519 | not recorded | 3.3 GB observed |
| synthB | 500 | `OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp20_selection/generate_synthB.py` | none (checks `plan.json` only if present) | 2026121520 | not recorded | 3.9 GB observed |

Notes:
- The exp12 `plan.json` dependency is hard: `experiments/exp14_switch/generate.py::used_seeds` (also imported by the exp18 generator) opens `data/processed/exp12/plan.json` unconditionally. Run exp12 `plan.py` before generating synthSwitch, switchTest, obsTest and obsTrain.
- Total synthetic data on the author's machine: about 42 GB (`du`). Plan for roughly 45 GB free for the full tree, plus about 2 GB for decoded scans and baseline predictions.
- synthTrain, synthTrain2 and synthHard store trace, retrace, per-line max|D| and per-line tip radius only (`keep` lists in the configs). Only synthA stores the true surface.

### S0.8 exp09 feature caches (`data/processed/exp09/feats/<set>/`)

`experiments/exp09_learned/extract.py` turns each set into a per-line input matrix `X` (41 causal inputs) plus `_entries.json`. It lists whatever scans exist in the set folder at that moment, so generate a set completely before extracting it. It is resumable.

```bash
PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py train synthA synthTrain      # exp09
PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py synthTrain2 synthHard         # exp10
EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py synthSwitch switchTest   # exp14
EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py obsTest obsTrain       # exp18
EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py synthB                   # exp20
```

- `EXTRACT_WORKERS` defaults to 3. The worker count 7 is written in the exp14 and exp20 docs; the exp09/exp10/exp18 invocations above use the default or an unrecorded value.
- Runtime: feature extraction for synthSwitch plus switchTest took 5.5 min with 7 workers (about 4.8 s per scan, exp14 REPORT). Others not recorded.
- Size (observed): about 510 MB for the whole `exp09/` tree (features, model, p_deg).
- The `train` features need S0.3.

### S0.9 Product to producer to consumer map

| Product | Created by | Used by |
|---|---|---|
| `pred_baseline_train/` | S0.2 (official CLI) | exp00, exp01 cusum, exp02 eval, exp03, exp06, exp08, exp15, `cv_eval` |
| `decoded/train/` | S0.3 | all official-train experiments |
| `leaderboard/official_baseline*` | S0.4 | exp05, exp06, exp09+ |
| `features/train/*.npz` | exp01 `compute_features.py` | exp01 `separability.py`, exp05 |
| `features/exp01_z.npz` | exp01 `separability.py` | exp01 cusum/plots/explore, exp03 `d3_features.py` |
| `features/exp01_cv_trajectories.npz` | exp01 `cusum_cv.py` | exp01 `plots.py` |
| `exp02_trajectories/` | exp02 `run_trackers.py` | exp02 eval/cv_ghost/figures |
| `exp02/pdeg_exp02_*.npz` | exp02 `cv_ghost.py` | exp07, exp08 |
| `exp03/bounds_train/` | exp03 `compute_bounds.py` | exp03, exp06 |
| `exp03/d3_llr.npz`, `d3_calib_llr.npz` | exp03 `cv_hgb.py` | exp03 veto/register, exp07, exp15 |
| `exp03/pdeg_*.npz` | exp03 `register_leaderboard.py` | exp03 plots, exp07, exp15 |
| `exp03/d3_model_all_train.joblib` | exp03 `train_final_and_audit.py` | `src/models/tipguard_d3.py`, exp08 |
| `synth/train_truth/` | S0.6 | exp06 |
| `synth/<set>/` | S0.7 | S0.8 and exp12 (synthA) |
| `exp05/descriptors.npz` | exp05 `run.py` | exp11, exp05 `replot.py` |
| `exp06/radius_truth_train.npz` | exp06 `radius_truth.py` | exp06 |
| `exp06/e5_radius_cv.npz` | exp06 `surface_eval.py` (cached) | exp06 `plots.py` |
| `exp09/feats/<set>/` | S0.8 | exp09, 10, 12 (synthA), 13, 14, 16, 18, 19, 20, 21 |
| `exp09/model_full.pkl`, `pdeg_exp09_synth_hgb.npz` | exp09 `train_eval.py` | exp09 audit/plots, exp11, exp12, exp15, exp18 `obs_eval.py` |
| `exp10/model_exp10_n3000{,_hard}.pkl`, `pdeg_*.npz` | exp10 `train_eval.py` | exp14, 15, 16, 17, 18 (`gate.py`, `obs_eval.py`), 19, 20 |
| `exp12/plan.json`, `tau.json`, `scores/` | exp12 `plan.py`, `calib.py`, `run.py` | `plan.json`: exp14/18/20 generators; others: exp12 `analyze.py` |
| `exp13/ghost/<set>/` | exp13 `extract_ghost.py` | exp13 `train_eval.py` |
| `exp14/model_exp14_hard_switch.pkl` | exp14 `train_eval.py` | exp18 `obs_eval.py`, exp20 |
| `exp15/pdeg_exp13_*.npz` | exp15 `regen_exp13_pdeg.py` | exp15 `analyze.py` |
| `exp19/model_seed0-8.pkl`, `llr_train_members.npz` | exp19 `run.py` | exp18 `train_D.py`, `obs_eval.py`, exp20 |
| `exp18/modelD_seed0-8.pkl`, `bagD_k.json` | exp18 `train_D.py` | exp18 `obs_eval.py`, exp20, exp21 |
| `final/tipguard_bagD.pkl` | exp21 `freeze.py` | deployment |

## Per-experiment reproduction

Experiment ids use the log's numbering. Scripts are run in the listed order. "Log" links to the entry in `docs/experiment_log.md`. Experiments without `REPORT.md` (exp10, exp13, exp17, exp18 to exp21) are documented only by the log entry plus script docstrings.

### exp00_baseline

- **Purpose:** reproduce the official BaselineDetector on train and break down its metrics.
- **Prerequisites:** S0.2, S0.3.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp00_baseline/analyze.py
  ```
- **Outputs:** `results/metrics/exp00_baseline_train.json`, figures in `results/figures/`.
- **Runtime:** baseline run 2 min wall (S0.2); analysis not recorded.
- **Log:** [EXP-20261215-00](experiment_log.md#exp-20261215-00--reproduce-official-baseline-on-train)

### exp01_features

- **Purpose:** self-referenced per-line features and CUSUM (negative result).
- **Prerequisites:** S0.2, S0.3.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp01_features/compute_features.py
  PYTHONPATH=. .venv/bin/python experiments/exp01_features/separability.py
  PYTHONPATH=. .venv/bin/python experiments/exp01_features/cusum_cv.py
  PYTHONPATH=. .venv/bin/python experiments/exp01_features/explore_scale_floor.py
  PYTHONPATH=. .venv/bin/python experiments/exp01_features/plots.py
  ```
  (`compute_features.py` uses 3 worker processes.)
- **Outputs:** `data/processed/features/train/*.npz`, `features/exp01_z.npz`, `features/exp01_cv_trajectories.npz`; `results/metrics/exp01_*.{json,csv}`; figures.
- **Runtime:** not recorded.
- **Log:** [EXP-20261215-01](experiment_log.md#exp-20261215-01--self-referenced-per-line-features--cusum-negative)

### exp02_hard_cases

- **Purpose:** ghost trackers for invisible double tips; verify observability labels.
- **Prerequisites:** S0.3; `exp00_baseline_train.json` (exp00) for `eval_trackers.py`; S0.4 for `cv_ghost.py`.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python -m experiments.exp02_hard_cases.run_trackers --workers 3
  PYTHONPATH=. .venv/bin/python experiments/exp02_hard_cases/eval_trackers.py
  PYTHONPATH=. .venv/bin/python experiments/exp02_hard_cases/cv_ghost.py
  PYTHONPATH=. .venv/bin/python experiments/exp02_hard_cases/make_figures.py          # default: examples invisible traj
  PYTHONPATH=. .venv/bin/python experiments/exp02_hard_cases/verify_observability.py  # optional arg: class list, default 3 (e.g. 3,4)
  ```
  `run_trackers.py` rewrites the tracked `experiments/exp02_hard_cases/config.json` from a constant in the script.
- **Outputs:** `data/processed/exp02_trajectories/`, `data/processed/exp02/pdeg_exp02_*.npz`, `results/metrics/exp02_*`, leaderboard entries.
- **Runtime:** about 9 s per 1 nm/px scan for both trackers together (REPORT); total not recorded.
- **Log:** [EXP-20261215-02](experiment_log.md#exp-20261215-02--hard-cases-invisible-double-tips-and-ghost-features-mostly-negative--key-enabling-finding)

### exp03_tipbound

- **Purpose:** one-sided tip bounds and the supervised evidence CUSUM D3.
- **Prerequisites:** S0.2, S0.3, S0.4; `exp01_z.npz` (exp01 `separability.py`).
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/compute_bounds.py
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/cv_bounds.py
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/cv_hgb.py
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/cv_veto_ensemble.py
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/train_final_and_audit.py
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/register_leaderboard.py [D3_ms_per_line]
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/register_nested.py
  PYTHONPATH=. .venv/bin/python experiments/exp03_tipbound/plots.py
  ```
  `register_leaderboard.py` takes an optional ms/line value (see Known gaps). `register_nested.py` must follow it: it overwrites the D3 leaderboard entries with nested-tau versions.
- **Outputs:** `data/processed/exp03/{bounds_train/,cv_bounds_trajectories.npz,d3_llr.npz,d3_calib_llr.npz,veto_ensemble_trajectories.npz,pdeg_*.npz,d3_model_all_train.joblib}`; `results/metrics/exp03_*`; leaderboard entries.
- **Runtime:** not recorded. The D3 streaming detector ran at 57 to 70 ms/line (exp08 REPORT).
- **Log:** [EXP-20261215-03](experiment_log.md#exp-20261215-03--one-sided-tip-bounds--supervised-evidence-cusum-d3-positive)

### exp04_synth

- **Purpose:** bit-exact regeneration of official analytic train scans, and the synthetic corpus.
- **Prerequisites:** S0.3.
- **Commands:** S0.6 (`reproduce_train.py`, `radius_truth_nonanalytic.py`), S0.7 (`generate.py synthA`, `generate_stream.py synthTrain`), then
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp04_synth/simgap.py
  ```
  `simgap.py` needs synthA.
- **Outputs:** `data/processed/synth/{train_truth,synthA,synthTrain}/`; `results/metrics/exp04_reproduce_train.json`, `exp04_simgap_*.csv`, `results/figures/exp04_simgap.png`.
- **Runtime:** see S0.6 and S0.7.
- **Log:** [EXP-20261215-04a](experiment_log.md#exp-20261215-04a--exact-reproduction-of-official-train-scans-key-enabler) and [EXP-20261215-04b](experiment_log.md#exp-20261215-04b--synthetic-corpus--sim-gap-check)

### exp05_classify

- **Purpose:** degradation-type classification from descriptors (shared 5-fold CV).
- **Prerequisites:** S0.3, S0.4, S0.5, exp01 `compute_features.py`.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp05_classify/run.py
  PYTHONPATH=. .venv/bin/python experiments/exp05_classify/replot.py   # optional, figures only
  ```
- **Outputs:** `data/processed/exp05/{cert/,descriptors.npz,type_classifier_LR_aug_alltrain.json}`; `results/metrics/exp05_*.json`; figures.
- **Runtime:** not recorded.
- **Log:** [EXP-20261215-05](experiment_log.md#exp-20261215-05--degradation-type-classification-modest-detection-limited)

### exp06_reconstruct

- **Purpose:** tip-radius and surface reconstruction.
- **Prerequisites:** S0.2, S0.4, S0.5, S0.6 (surface truth), exp03 `compute_bounds.py`.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/radius_truth.py
  PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/radius_eval.py
  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/surface_eval.py
  PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/plots.py
  ```
  `plots.py` needs `exp06/e5_radius_cv.npz`, which `surface_eval.py` creates, so it must come after.
- **Outputs:** `data/processed/exp06/*.npz`; `results/metrics/exp06_*`; figures.
- **Runtime:** per 1024x1024 scan 8.1 s with precomputed bounds, 14.3 s computing them (2 threads); fitting E5 on 59 scans took 105 s (REPORT).
- **Log:** [EXP-20261215-06](experiment_log.md#exp-20261215-06--tip-and-surface-reconstruction-positive)

### exp07_ensemble

- **Purpose:** fuse ghost-tracker and D3 evidence (negative result).
- **Prerequisites:** exp02 `cv_ghost.py`; exp03 through `register_nested.py` (needs `pdeg_exp03_D3_hgb_k2.npz`, `d3_calib_llr.npz`, leaderboard `exp03_D3_hgb_k2`).
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp07_ensemble/run.py
  ```
- **Outputs:** leaderboard entries, `docs/leaderboard.md`.
- **Runtime:** not recorded.
- **Log:** [EXP-20261215-07](experiment_log.md#exp-20261215-07--specialised-detectors--fusion-vs-universal-d3-negative)

### exp08_audit

- **Purpose:** red-team audit (independent CV recomputation, causality, tau fragility).
- **Prerequisites:** exp00 and exp02 `cv_ghost.py` (leaderboard `official_baseline`, `exp02_ghost_corr_pos` plus their p_deg). `causality_audit.py` instantiates every detector class in `src/models/`, so run it after exp03 `train_final_and_audit.py` (otherwise `tipguard_d3` has no model file). `time_d3.py` also needs that model.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp08_audit/recompute.py
  PYTHONPATH=. .venv/bin/python experiments/exp08_audit/causality_audit.py        # "rerun" argument: re-run only pairs without a definitive result
  PYTHONPATH=. .venv/bin/python experiments/exp08_audit/robustness.py            # single process
  PYTHONPATH=. .venv/bin/python experiments/exp08_audit/time_d3.py
  ```
- **Outputs:** `results/metrics/exp08_{recompute,causality_audit,robustness,d3_timing}.json`, `results/figures/exp08_tau_bootstrap.png`.
- **Runtime:** TipGuardD3 57 to 70 ms/line single pass (REPORT); others not recorded.
- **Log:** [EXP-20261215-08](experiment_log.md#exp-20261215-08--red-team-audit-of-protocol-and-assumptions)

### exp09_learned

- **Purpose:** per-line evidence model trained only on simulated scans (synthTrain), evaluated on official train.
- **Prerequisites:** S0.3, S0.4, S0.7 (synthA, synthTrain), S0.8 first line (train, synthA, synthTrain).
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp09_learned/train_eval.py --curve
  PYTHONPATH=. .venv/bin/python experiments/exp09_learned/audit_timing.py
  PYTHONPATH=. .venv/bin/python experiments/exp09_learned/plots.py
  ```
  (`--curve` adds the learning curve; the REPORT's pipeline uses it and `plots.py` plots it.)
- **Outputs:** `data/processed/exp09/{model_full.pkl,pdeg_exp09_synth_hgb.npz,llr_official_train.npz}`; `results/metrics/exp09_{summary,audit_timing}.json`; leaderboard entry `exp09_synth_hgb`; figures.
- **Runtime:** online detector 7.0 ms/line (1 nm/px), 12.9 ms/line (5 nm/px) (log); training and extraction not recorded.
- **Log:** [EXP-20261215-09](experiment_log.md#exp-20261215-09--detector-trained-only-on-simulated-scans-strong-positive-current-best)

### exp10_scale

- **Purpose:** scale the synthetic corpus to 3000 scans and add the 1 nm/px hard set.
- **Prerequisites:** exp09 done; S0.7 (synthTrain2, synthHard); S0.8 second line.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp10_scale/train_eval.py --curve
  ```
  The run log shows the learning-curve lines, so `--curve` was used.
- **Outputs:** `data/processed/exp10/{model_exp10_n3000.pkl,model_exp10_n3000_hard.pkl,pdeg_exp10_n3000*.npz}`; `results/metrics/exp10_summary.json`; leaderboard entries `exp10_n3000`, `exp10_n3000_hard`.
- **Runtime:** training 304 s (n3000) and 87 s (n3000_hard), from `experiments/exp10_scale/run.log`.
- **Log:** [EXP-20261215-10](experiment_log.md#exp-20261215-10--scaling-the-synthetic-corpus--1-nmpx-hard-set-mixed-scaling-plateaus-hard-set-helps-misses-not-early-alarms)

### exp11_cls_on_exp09

- **Purpose:** exp05 classifier applied at exp09's trigger lines (end-to-end classification).
- **Prerequisites:** exp05 (`descriptors.npz`); exp09 (`pdeg_exp09_synth_hgb.npz`, leaderboard entry).
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp11_cls_on_exp09/run.py
  ```
- **Outputs:** `results/metrics/exp11_cls_on_exp09.json`; leaderboard entries `exp11_exp09+LR`, `exp11_exp09+HGB`.
- **Runtime:** not recorded.
- **Log:** [EXP-20261215-11](experiment_log.md#exp-20261215-11--end-to-end-classification-exp05-classifier-on-exp09-triggers-positive)

### exp12_counterfactual

- **Purpose:** is the frozen exp09 detector sensitive to tip changes rather than sample changes (simulation only)?
- **Prerequisites:** S0.5, S0.7 (synthA), S0.8 (synthA features), exp09 `model_full.pkl`.
- **Commands (scripts import each other by bare name; run them by path as shown):**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp12_counterfactual/plan.py
  PYTHONPATH=. .venv/bin/python experiments/exp12_counterfactual/calib.py
  PYTHONPATH=. .venv/bin/python experiments/exp12_counterfactual/run.py A B C
  PYTHONPATH=. .venv/bin/python experiments/exp12_counterfactual/analyze.py
  ```
  `run.py` does nothing for groups not named on the command line. `plan.py` must run before the exp14, exp18 and exp20 generators and before `analyze.py` (it writes `plan.json`; `run.py` recomputes the plan in memory but does not save it).
- **Outputs:** `data/processed/exp12/{plan.json,tau.json,scores/}` (about 8 MB of curves; raw scans are not stored); `results/metrics/exp12_summary.json`; figures.
- **Runtime:** not recorded (1000 scans simulated and scored with 3 workers).
- **Log:** [EXP-20261215-12](experiment_log.md#exp-20261215-12--counterfactual-physics-tip-change-vs-sample-change-mixed-tip-sensitive-but-not-sample-invariant)

### exp13_stack

- **Purpose:** stack ghost-tracker features into the exp09 evidence model (negative).
- **Prerequisites:** exp09 features for train, synthA, synthTrain; S0.3, S0.7.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp13_stack/extract_ghost.py train synthA synthTrain
  PYTHONPATH=. .venv/bin/python experiments/exp13_stack/train_eval.py
  ```
- **Outputs:** `data/processed/exp13/ghost/<set>/`; `results/metrics/exp13_summary.json`; leaderboard entries `exp13_stack_ghost`, `exp13_stack_ghost_pitch`. Predictions are not saved here (see exp15).
- **Runtime:** not recorded. A third tracker was dropped because it would have needed roughly 18 h of extraction (`config.json`).
- **Log:** [EXP-20261215-13](experiment_log.md#exp-20261215-13--stacking-exp02-ghost-features-into-the-exp09-evidence-model-negative)

### exp14_switch

- **Purpose:** train on surface-switch counterfactual negatives (synthSwitch).
- **Prerequisites:** exp09 and exp10 done (model pickle, leaderboard per-scan CSVs), exp12 `plan.py`, S0.7 (synthSwitch, switchTest), S0.8 (exp14 line).
- **Commands:**
  ```bash
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp14_switch/generate.py synthSwitch switchTest
  EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py synthSwitch switchTest
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp14_switch/train_eval.py
  ```
- **Outputs:** `data/processed/exp14/{model_exp14_hard_switch.pkl,pdeg_exp14_hard_switch.npz}`; `results/metrics/exp14_summary.json`, `exp14_switchTest_*_per_scan.csv`; leaderboard entry `exp14_hard_switch`.
- **Runtime:** generation 95 s + 24 s (7 workers), extraction 5.5 min (7 workers), training 56 s, evaluation 62 s (REPORT).
- **Log:** [EXP-20261215-14](experiment_log.md#exp-20261215-14--counterfactual-negatives-training-on-surface-switch-scans-mixed-invariance-achieved-official-latency-worse)

### exp15_headroom

- **Purpose:** headroom analysis and latency-versus-false-alarm operating points from existing predictions.
- **Prerequisites:** exp13 complete; exp03 (`pdeg_exp03_D3_hgb_k2.npz`, `d3_calib_llr.npz`), exp09, exp10 (`pdeg_*.npz`), leaderboard per-scan CSVs for those methods.
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp15_headroom/regen_exp13_pdeg.py
  PYTHONPATH=. .venv/bin/python experiments/exp15_headroom/analyze.py
  ```
  `regen_exp13_pdeg.py` retrains the exp13 models with exp13's own code and asserts zero trigger mismatches against the exp13 leaderboard CSVs.
- **Outputs:** `data/processed/exp15/pdeg_exp13_*.npz`; `results/metrics/exp15_{headroom.json,fix_value_exp10_hard.csv}`, `results/figures/exp15_latency_vs_fa.png`.
- **Runtime:** not recorded.
- **Log:** [EXP-20261215-15](experiment_log.md#exp-20261215-15--improvement-headroom-oracle-and-latency-vs-false-alarm-operating-points-analysis-decisive-for-model-choice)

### exp16_tradeoff

- **Purpose:** budget-matched 2x2 of hard set and switch set, plus dose curve, 3 seeds.
- **Prerequisites:** exp14 (module `train_eval.py` is imported; synthSwitch and switchTest features), exp10 (synthTrain, synthTrain2, synthHard features), synthA and train features.
- **Commands:**
  ```bash
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp16_tradeoff/run.py
  ```
  Resumable: per-model results are cached in `data/processed/exp16/model_<cell>_s<seed>.json`.
- **Outputs:** `data/processed/exp16/*`; `results/metrics/exp16_summary.json`; figures. It does not register on the leaderboard (`register_leaderboard: false`).
- **Runtime:** 18 models, about 13 min of training and evaluation in total (772 s sum; 20 to 90 s each) (REPORT).
- **Log:** [EXP-20261215-16](experiment_log.md#exp-20261215-16--budget-matched-22-hard-set--counterfactual-switch-set--dose-curve-3-seeds-trade-off-confirmed-seed-variance-exposed)

### exp17_premature_diag

- **Purpose:** diagnose what drives exp10_hard's official premature alarms.
- **Prerequisites:** S0.3; leaderboard CSV `exp10_n3000_hard_per_scan.csv` (exp10).
- **Commands:**
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/exp17_premature_diag/diagnose.py
  ```
- **Outputs:** `results/metrics/exp17_premature_diag{.json,_per_scan.csv}`.
- **Runtime:** not recorded.
- **Log:** [EXP-20261215-17](experiment_log.md#exp-20261215-17--what-drives-the-official-premature-alarms-diagnostic)

### exp18_observability

Three log entries, in this execution order: 18a (gating on frozen exp10_hard), 18b (fresh scenarios, needs exp19's bag), 18c (variant D, needs exp19's saved LLRs).

- **Prerequisites:** exp10, exp12 `plan.py`, S0.7 (obsTest, obsTrain), S0.8 (exp18 line). For 18b/18c also exp19 (below), exp09, exp14 models.
- **Commands:**
  ```bash
  # scenario sets
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/gen/generate.py obsTest obsTrain
  EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py obsTest obsTrain
  PYTHONPATH=. .venv/bin/python experiments/exp18_observability/gen/sanity.py      # optional informative-fraction check
  # 18a
  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/gate.py [--sets obsTest]
  # 18b (needs exp19 run.py first)
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/obs_eval.py
  # 18c (after exp19)
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/train_D.py
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/obs_eval.py exp10_hard bag9 bagD
  ```
  The last line matches the detector names in `obs_eval_D.log`. `obs_eval.py` overwrites `results/metrics/exp18_obs_eval.json` on every call, so the 18b and 18c result files are not both retained unless you pass all names in one call.
- **Outputs:** `data/processed/synth/{obsTest,obsTrain}/`, `data/processed/exp18/{pdeg_train_*.npz,pdeg_obsTest_*.npz,modelD_seed0-8.pkl,bagD_k.json}`; `results/metrics/exp18_{gate_summary,obs_eval,variantD_official}.json`.
- **Runtime:** `train_D.log`: nine members trained in 165 s cumulative at seed 8. Generation, extraction and the rest: not recorded.
- **Log:** [18a](experiment_log.md#exp-20261215-18a--observability-aware-gating-stage-1-post-hoc-censoring-of-the-frozen-exp10_hard-evidence-negative-informative), [18b](experiment_log.md#exp-20261215-18b--fresh-observability-scenarios-how-do-the-current-detectors-behave-causal-confirmation-of-exp17-subtype-2), [18c](experiment_log.md#exp-20261215-18c--variant-d-training-on-density-varying-scenes-obstrain-bag-of-9-positive-at-matched-k-k-selection-unreliable)

### exp19_bagging

- **Purpose:** seed-bagging of the hard recipe (9 members, one averaged evidence stream).
- **Prerequisites:** exp09 and exp10 complete (it reads their leaderboard JSON and per-scan CSV at the end), S0.8 first two lines. The script imports code from `experiments/exp18_observability/gate.py` and `experiments/exp10_scale/train_eval.py` only; it does not need obs sets.
- **Commands:**
  ```bash
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp19_bagging/run.py
  ```
- **Outputs:** `data/processed/exp19/{model_seed0-8.pkl,llr_train_members.npz,pdeg_bag9_train.npz}`; `results/metrics/exp19_bagging_summary.json`.
- **Runtime:** per `run.log`, all 9 members trained and loaded by 359 s (cumulative, seed 8).
- **Log:** [EXP-20261215-19](experiment_log.md#exp-20261215-19--seed-bagging-the-hard-recipe-one-averaged-evidence-stream-positive-for-robustness)

### exp20_selection

- **Purpose:** pre-declared selection of CUSUM k on a larger synthetic set (synthB) and the final candidate comparison.
- **Prerequisites:** synthB (S0.7), synthB features and obsTest features (S0.8), models from exp10, exp14, exp19, exp18 `train_D.py`.
- **Commands:**
  ```bash
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp20_selection/generate_synthB.py
  EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py synthB
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp20_selection/select_and_compare.py
  ```
- **Outputs:** `results/metrics/exp20_selection.json`; leaderboard entries `exp20_bagD_k1`, `exp20_bag9_k0`; `experiments/exp20_selection/run.log` is the captured stdout.
- **Runtime:** not recorded.
- **Log:** [EXP-20261215-20](experiment_log.md#exp-20261215-20--pre-declared-k-selection-on-a-larger-synthetic-set-synthb--final-candidate-comparison-decision)

### exp21_freeze

- **Purpose:** freeze the final detector (bagD, k = 1) and verify the online implementation.
- **Prerequisites:** see "Final detector" below.
- **Commands:**
  ```bash
  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python experiments/exp21_freeze/freeze.py
  ```
- **Outputs:** `data/processed/final/tipguard_bagD.pkl`, `results/metrics/exp21_freeze.json`; stdout captured in `experiments/exp21_freeze/run.log`.
- **Runtime:** online detector 7.5 to 11.8 ms per line on the author's laptop (`run.log`, experiment log).
- **Log:** [EXP-20261215-21](experiment_log.md#exp-20261215-21--freeze-the-final-detector-bagd-and-verify-the-online-implementation-pass)

### exp22_integrate

- **Purpose:** CV evaluation of the full frozen pipeline (bagD + LR type classifier + E5 reconstruction), and the final bundle `tipguard_full.pkl`.
- **Prerequisites:** exp21 (`tipguard_bagD.pkl`), exp05 (`descriptors.npz`, cert cache), exp06 (`radius_truth_train.npz`, `e5_radius_cv.npz`, exp03 bounds cache), exp09 `train` features, S0.6 surface truth.
- **Commands (build first: `run.py` reads its timing):**
  ```bash
  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_integrate/build_full.py
  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_integrate/run.py
  ```
- **Outputs:** `data/processed/final/tipguard_full.pkl`, `results/metrics/exp22_{build_full,integrate}.json`, `exp22_surface_per_scan.csv`, leaderboard entry `exp22_tipguard_full`.
- **Runtime:** `build_full.py` about 45 min on a loaded machine (many replayed audit runs); `run.py` a few minutes.
- **Report:** `experiments/exp22_integrate/REPORT.md`.

### exp23_final (prepared, not run)

- **Purpose:** the single locked official-validation evaluation (`val_once.py`) and a wrapper for the official blind-test CLI (`blind_submit_tipguard.py`).
- **Guard:** `val_once.py` refuses without `--i-am-sure` and if `results/metrics/exp23_val_once.json` or its `.lock` exists. It has NOT been run.
- **Protocol:** official `score.py run` with `src.models.tipguard:make_detector`; tau from `calibrate_threshold` on pooled train+val clean peaks (5 %), plus a strict tau just above the maximum pooled clean peak; official `score_scans`.
- **Blind helper:** `blind_submit_tipguard.py --tau TAU ...` forwards to the official `blind_submit.py` with the same detector factory (`--tau` mandatory).

## Final detector

The frozen detector is `tipguard_bagD`: nine HistGradientBoosting members (variant D, seeds 0 to 8), mean of member log-likelihood ratios per line, CUSUM with k = 1, clip 5, s0 10. Online implementation: `src/models/tipguard.py::TipGuardDetector`.

Rebuild from a fresh clone (each step's commands are in the sections above):

1. S0.1 to S0.5 (environments, baseline predictions, decode cache, leaderboard seed, mkdirs).
2. Synthetic sets: synthA and synthTrain (exp04), synthTrain2 and synthHard (exp10), exp12 `plan.py`, then obsTrain via the exp18 generator (it also builds obsTest; keep it, exp20 needs it).
3. S0.8: extract `train synthA synthTrain synthTrain2 synthHard obsTrain` (and `obsTest synthB` for exp20).
4. exp09 `train_eval.py`, then exp10 `train_eval.py` (exp19 reads their leaderboard outputs).
5. exp19 `run.py`. `train_D.py` reads `data/processed/exp19/llr_train_members.npz` and `exp19/run.py::evaluate_stream`.
6. exp18 `train_D.py` produces `data/processed/exp18/modelD_seed0..8.pkl`. Member s trains on synthHard (400) + obsTrain (420) + the first 2180 scans of exp19's seed-s permutation of synthTrain + synthTrain2.
7. exp21 `freeze.py` loads those nine pickles via `obs_eval.members("bagD")`, writes `data/processed/final/tipguard_bagD.pkl`, runs the online-versus-offline equivalence check and the official causality audit on four official-train scans (scan_train_010, 038, 005, 032), and times the online detector. It also needs the exp09 `train` feature cache and the decoded cache.

`data/processed/final/tipguard_full.pkl` (exp22 `build_full.py`) adds the type classifier, the E5 radius model and `tau_internal` to the same bagD members; `TipGuardDetector` uses them only for the last-line class vector and `finalize()`, never for p_deg.

The selected k = 1 comes from exp20 (`select_and_compare.py`, synthB). `freeze.py` hard-codes `k=1.0`; it does not read `exp20_selection.json`. Running exp20 first is therefore for provenance only, not a build dependency.

## Determinism and seeds

Master seeds (every per-scan triple `surface_seed`, `tip_seed`, `seed` is drawn as 63-bit integers from `np.random.SeedSequence(master)`):

| Item | Master seed | Where |
|---|---|---|
| synthA | 2026121504 | `exp04_synth/config.json` |
| synthTrain | 2026121506 | `exp04_synth/config.json` |
| synthTrain2 | 2026121510 | `exp10_scale/sets.json` |
| synthHard | 2026121511 | `exp10_scale/sets.json` |
| exp12 plan (groups A, B, C = `spawn(3)`) | 2026121512 | `exp12_counterfactual/config.json` |
| synthSwitch | 2026121514 | `exp14_switch/config.json` |
| switchTest | 2026121515 | `exp14_switch/config.json` |
| obsTest | 2026121518 | `exp18_observability/gen/generate.py` (`SETS`) |
| obsTrain | 2026121519 | `exp18_observability/gen/generate.py` (`SETS`) |
| synthB | 2026121520 | `exp20_selection/generate_synthB.py` |

Other fixed seeds:

- **CV folds:** `configs/cv_folds_train.json` (tracked). Defined as `StratifiedKFold(5, shuffle=True, random_state=20261215)` over official train in manifest order, strata = class x pitch (`src/evaluation/cv_eval.py`). exp01, exp03, exp05, exp06 and every later method use these folds.
- **Bootstrap:** 2000 resamples, seed 20261215 (`cv_eval.py`; exp13, exp14, exp16, exp18 `gate.paired`).
- **Causality audits:** decoy seed 20261215 (exp08, exp03 `train_final_and_audit.py`, exp09 `audit_timing.py`, exp21).
- **Models:** `HistGradientBoostingClassifier(..., random_state=0)` everywhere (exp03 D3, exp09 onwards). Bag members differ only in their training subset: `np.random.default_rng(s).permutation(...)` for s = 0..8 (exp19, exp18 `train_D.py`). exp16 uses seeds 0, 1, 2 for subsampling. Learning-curve subsets use seeds 0, 1, 2 (exp09, exp10). exp03's inner CV for tau calibration uses `random_state=20261215`. exp05 and exp01 configs also carry seed 20261215.
- **Held-out disjointness:** every generator asserts that its seeds are not in the official train or val manifests nor in other synthetic manifests present at the time.
- Not verified: bit-for-bit identical results across different CPU architectures, thread counts or library versions. Use `requirements-lock.txt` for the tested versions.

## Known gaps

These are the places where a reader following only the repository cannot reproduce an output, or must know something that is not obvious.

1. **Official baseline predictions are not produced by any repo script.** `data/processed/pred_baseline_train/` must be created by running the official `score.py run` command (S0.2). The command is recorded only in `experiments/exp00_baseline/config.json`. The `--out` path there is a placeholder; S0.2 uses the README's relative path.
2. **The leaderboard seed step is undocumented in any experiment.** `python -m src.evaluation.cv_eval` (S0.4) creates `official_baseline*` and `do_nothing*` entries that exp05, exp06 and later methods read. No report names it as a prerequisite.
3. **Missing directory creation:** fixed before publication. exp05 `run.py`, exp06 `radius_truth.py` and exp12 `common.py` now create their output directories.
4. **exp12 `plan.json` is written only by running `plan.py` by hand.** `run.py` does not save it. The exp14 and exp18 generators fail without it, because `used_seeds()` opens it unconditionally. exp14 also hard-codes a replay of exp12's master seed (`SeedSequence(2026121512).spawn(3)[0]`, 180 draws) for tip seeds that `plan.json` does not store, so it must stay in sync with `plan.py`.
5. **exp03 `register_leaderboard.py` takes a hand-supplied ms/line argument.** The value used was not recorded. The exp08 report states the D3 leaderboard ms/line is empty, so the argument was probably omitted. D3's real timing is in `exp08_d3_timing.json` (57 to 70 ms/line).
6. **`exp18/obs_eval.py` overwrites its result file on each call**, and the committed logs for 18b and 18c come from different name lists. Reproducing both result files needs two runs with the output copied in between, or a single run with all five names. Its `bag9` k = 0 is hard-coded (selected on synthA in exp19), and `bagD` k comes from `bagD_k.json` (synthA-selected), which differs from the k = 1 frozen in exp21.
7. **`freeze.py` k:** fixed before publication. It now reads k from `results/metrics/exp20_selection.json` (and asserts the EXP20 value 1.0), so EXP20 must be run first.
8. **Experiments without a report or config.** exp10 and exp13 have a `config.json` but no REPORT. exp17 to exp21 have neither (exp15 has a REPORT but no config). For those, parameters live in script constants, run logs and `docs/experiment_log.md`.
9. **Sys.path import hacks.** exp10, exp12, exp14, exp15, exp16, exp18, exp19 and exp20 import sibling scripts as bare modules (`import train_eval`, `from gate import ...`, `import generate as g14`) via `sys.path.insert`. This works only when the scripts are invoked by path from the repo root as shown. `exp18/gen/generate.py` relies on `exp14_switch` being first on `sys.path` to import the right `generate`.
10. **Execution-order-sensitive state.** Generators are resumable and reuse existing files. `extract.py` indexes whatever scans exist in a set folder when it starts. `causality_audit.py` audits whichever classes exist in `src/models/` at the time it runs. Running these on partial inputs gives silently partial outputs.
11. **Tracked files modified by running experiments.** `docs/leaderboard.md` is regenerated by every `build_leaderboard()` call. exp02 `run_trackers.py` rewrites `experiments/exp02_hard_cases/config.json`.
12. **Non-analytic scenes.** 18 of the 150 train scans (SimuScan, afMLevel) cannot be regenerated because their base images are not shipped. Surface truth exists only for the 132 analytic scans, and all synthetic sets use analytic surfaces only.
13. **Official val and hidden test cannot be reproduced.** Val is never decoded (only its manifest seeds are read for disjointness) and hidden-test seeds are unknown.
14. **Runtimes are mostly not recorded**, and the recorded ones are from a single Apple Silicon laptop, sometimes under load (several reports say other jobs were running). Disk sizes labelled "observed" were not stated in any report.
15. **Cross-platform bit-reproducibility is untested.** Only exp04's regeneration of official scans is asserted bit-exact (max |diff| 0.0 on 132 of 132 analytic scans, on the author's machine).
