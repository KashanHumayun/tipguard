# TipGuard: online, causal detection of AFM/SPM tip degradation

**Team MicroMind** (Kashan Humayun, lead; Azza Fadhel) · Machine Learning for Microscopy Hackathon 3 · **Challenge 3.10: SPM Tip Degradation Detection**
(challenge, simulator, scorer and baseline by the organizers)

TipGuard watches an AFM scan **one line at a time** and raises an alarm as soon as the probe tip has degraded (gradual blunting, abrupt fracture, double tip, debris pickup). It is strictly causal: the output for row `y` uses rows `0..y` only. The final detector is **C+N1**, frozen as `tipguard_c_n1_sohgb_e5_v1` (entry point `src.models.tipguard_c_n1:make_detector`; freeze record in `experiments/exp22_research/FINAL_FREEZE.json`). At the end of a scan it also returns the degradation type and reconstructs the tip radius and surface.

All degradations in this work are **simulated** (real-AFM-derived and analytic surfaces scanned with simulated tips). Nothing here was tested on a real instrument or in closed-loop hardware control.

## Method overview

```
line y -> causal physics features + one-sided tip-radius bounds
       -> learned evidence: 9 bagged HistGradientBoosting line models + 3 small GRUs
       -> Prime05 causal CUSUM-style readout -> p_deg
       -> max with physics guards: Seam40, DT1 (double-tip companion),
          geometric radius guard (G > 2 nm), N1 companion
```

- **Learned evidence.** Per-line log-likelihood ratios from 9 bagged `HistGradientBoostingClassifier` models and 3 small numpy GRUs, trained on simulated scans only, are combined and read out by a causal one-sided CUSUM-style statistic (Prime05).
- **Physics guards** raise `p_deg` by max-combination and never backdate an alarm: Seam40 (raw-row guard), DT1 (double-tip companion), a geometric guard that fires when the image rises faster than a nominal 15 degree cone tip allows (`G > 2 nm`, Azza Fadhel's technique; see below), and N1 (a clean-prefix-corrected double-tip companion that can only remove DT2 flags, active at 5 nm/px).
- **Warm-up.** Rows below 103 (the guaranteed-clean reference block) carry no learned evidence; only the geometric guard may fire there.
- **Type classifier.** SO-HGB (HistGradientBoosting on scan descriptors), evaluated on the last line.
- **Radius and surface.** E5 reconstruction runs in `finalize()` after the last line and may use the whole scan.

Design rationale and evidence: [docs/methodology.md](docs/methodology.md).

## Results on the official validation set

The frozen model was run on the official validation split **exactly once** (`experiments/exp23_final/val_once_cn1.py`; raw output `results/metrics/exp23_val_once_cn1.json`). TipGuard was not tuned on validation (see [Two lines of work, one detector](#two-lines-of-work-one-detector) for the one integrated rule from Azza's validation-evaluated study). Surface RMSE truth is not available for validation, so no surface RMSE is reported. Threshold tau comes from the official calibration rule on the 40 pooled clean scans (30 train + 10 val), target FAR 5 %.

| Metric (val, 50 scans: 40 degraded, 10 clean) | Organizer baseline | **TipGuard C+N1, official tau (0.688)** | TipGuard C+N1, strict tau (0.991) |
|---|---|---|---|
| Mean / median latency (lines) | 283.2 / 184.0 | **126.5 / 2** | 199.8 / 133 |
| Valid / premature / missed (of 40) | 16 / 1 / 23 | **33 / 3 / 4** | 26 / 0 / 14 |
| Macro-F1 (type) | 0.251 | **0.599** | 0.557 |
| Radius RMSE, classes 1-2, mean (nm) | 12.07 | **7.67** | 7.67 |
| Runtime | | ~14.7 ms/line | |

Notes:

- At the official tau, **2 of the 10 val clean scans alarm** (0 of 30 train clean); the pooled calibration targets 5 % but the realised val rate is 20 %. The strict tau (just above the highest pooled clean peak) gives 0 false alarms and is reported for comparison.
- The mean is dominated by a few hard scans: the median latency is 2 lines, and the mean over valid triggers only is 43.0 lines.
- Baseline figures are the organizer baseline's own operating point on val (from `contrib/stage6a_stage10/reports/` and `docs/challenge.md`).

## Robustness and protocol

- **Pre-registration.** Research decisions, endpoints and decision margins were written down before the corresponding test sets were generated ([docs/research/preregistration.md](docs/research/preregistration.md), with a dated amendment log).
- **Selection on synthetic data only.** Hyperparameters were chosen on a pre-declared synthetic set; official train (5-fold CV, frozen folds in `configs/cv_folds_train.json`) served as a non-inferiority check.
- **One-time confirmation.** The frozen C+N1 passed a gated confirmation on freshly generated synthetic sets before the validation run (`results/metrics/exp22_A12_CONFIRMATION_CN1.json`).
- **Rejected candidates** (negative results included) are documented in [docs/experiment_log.md](docs/experiment_log.md) and `results/metrics/`.
- **Causality.** For C+N1, replacing every row from line 500 onward with another scan leaves all outputs before line 500 bit-identical (`results/metrics/exp22_a20_causality.json`); the official `audit_causality` passed on earlier frozen versions, and online output equals offline output (freeze scripts and tests).

## Repository layout

```
src/                         detectors, features, preprocessing, evaluation harness (src/paths.py: paths)
experiments/exp00..exp23/    one folder per experiment: scripts, config, report, logs
docs/                        methodology, reproducibility, experiment log, pre-registration (start at docs/README.md)
results/                     metrics (JSON) and figures
tests/                       causality and unit tests
configs/                     frozen CV folds
contrib/stage6a_stage10/     Azza Fadhel's work: geometric onset detection and physics-informed
                             classification (standalone detector, reports, tests); her geometric rule
                             is integrated into TipGuard as the G guard (src/models/geometric_guard.py)
```

### Two lines of work, one detector

This repository holds two pieces of team work:

1. **TipGuard (main pipeline, `src/`, `experiments/`).** This is the submitted detector. All of its design choices, thresholds and model selection used **synthetic scans and the official train split only**. The frozen model was run on the official validation split **exactly once**, after freezing, and nothing was changed afterwards.
2. **Azza Fadhel's standalone study (`contrib/stage6a_stage10/`).** This is a separate geometric detector and a physics-informed classifier, with its own experiments and reports. Her folder reports her results **on the public validation split**. Those numbers are hers, from her own protocol, and are not TipGuard's results. The folder is included unchanged.

**How they connect.** We adopted Azza's core geometric technique in TipGuard: with a nominal 15° cone tip, the noise-free image cannot rise by more than pitch·cot(15°) between consecutive rows, so a larger rise (by more than 2 nm, `G > 2 nm`) in both trace and retrace indicates a tip change. It is one of TipGuard's physics guards (`src/models/geometric_guard.py`); her constants and functions are copied verbatim. Because this one rule comes from work that was also evaluated on validation, we do not describe our validation result as completely untouched by validation exposure. Everything else in TipGuard was developed without it.

## Installation and usage

The organizer dataset and code are **not included**. Download the official package into `data/raw/tip_degradation_dataset` (instructions and checksum in [docs/reproducibility.md](docs/reproducibility.md)) or point to it with the environment variable `TIPGUARD_OFFICIAL_ROOT` (read in `src/paths.py`).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
PYTHONPATH=. .venv/bin/python -m pytest -q tests
```

Detector contract (official): one fresh instance per scan,

```python
from src.models.tipguard_c_n1 import make_detector   # loads $TIPGUARD_BUNDLE or data/processed/final/tipguard_ps40_dt1_sohgb_full.pkl
det = make_detector(scan_info)
for y in range(n_lines):
    p_deg, class_probs = det.step(y, trace[y], retrace[y])   # uses rows 0..y only
```

The model bundle is a build artifact (git-ignored, SHA-256 in the freeze record) and is rebuilt by the scripts listed in [docs/reproducibility.md](docs/reproducibility.md). The official CLIs accept `--detector src.models.tipguard_c_n1:make_detector`.

## Limitations

- A few hard scans dominate the mean latency; blunting (class 1) and double tips (class 3) are the hardest, and some double tips are physically invisible.
- At the official tau the validation clean false-alarm rate (2/10) exceeds the 5 % target; with only 10 clean val scans this estimate is very coarse.
- Simulated degradations only; a sim-to-real gap is expected. No real-instrument test and no closed-loop hardware control.
- Type classification (macro-F1 about 0.6) is the weakest output.
- Guards are hand-designed physics rules tuned on simulated scenarios from the same generator family used for training.

## Team, attribution and license

- **Team MicroMind:** Kashan Humayun (lead, TipGuard detector and pipeline), Azza Fadhel (standalone geometric detection and physics-informed classification study, `contrib/stage6a_stage10/`; her geometric rule is integrated into TipGuard as the G guard).
- Each ingredient (outer-bound tip estimation, sequential change detection such as CUSUM, learned detection on simulated data) has prior art; we claim no novelty beyond the combination and its evaluation. See [docs/literature_review.md](docs/literature_review.md).
- The challenge package (simulator, scorer, baseline, data) is by the Challenge 3.10 organizers and is not redistributed. Some base topographies come from [`Heath-AFM-Lab/afMLevel-data`](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) (CC-BY-4.0).
- License: MIT, see [LICENSE](LICENSE).
