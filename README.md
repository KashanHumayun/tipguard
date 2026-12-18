# TipGuard: online, causal detection of AFM/SPM tip degradation

**Team MicroMind** (Kashan Humayun, lead; Azza Fadhel) · Machine Learning for Microscopy Hackathon 3 · **Challenge 3.10: SPM Tip Degradation Detection**
(challenge, simulator, scorer and baseline by the organizers)

TipGuard watches an AFM scan **one line at a time** and aims to detect probe tip degradation as early as possible (gradual blunting, abrupt fracture, double tip, debris pickup). It is strictly causal: the output for row `y` uses rows `0..y` only. The final detector is **C+N1**, frozen as `tipguard_c_n1_sohgb_e5_v1` (entry point `src.models.tipguard_c_n1:make_detector`; freeze record in `experiments/exp22_research/FINAL_FREEZE.json`). At the end of a scan it also returns the degradation type and reconstructs the tip radius and surface.

All degradations in this work are **simulated** (real-AFM-derived and analytic surfaces scanned with simulated tips). Nothing here was tested on a real instrument or in closed-loop hardware control.

## Hackathon Submission

- [Scientific report (PDF)](https://drive.google.com/file/d/1dWSb9Ae55kZNQIqPnXKghKE5Kq5UHPao/view?usp=drive_link), also in this repository as [submission/Report.pdf](submission/Report.pdf)
- [Video pitch](https://drive.google.com/drive/folders/1B72IEYJhEqxAloXpqWp2bI_tKdaTBaPj)
- [Blind-test predictions](results/blind_test/predictions.csv): one row per hidden scan (50), produced by the frozen model. **We make no claim about blind-test accuracy**: the hidden labels are not available to us.
- [Final frozen model](experiments/exp22_research/FINAL_FREEZE.json): `tipguard_c_n1_sohgb_e5_v1`, bundle SHA-256 `836d3422…`
- One-time official validation: [metrics](results/metrics/exp23_val_once_cn1.json), [log](experiments/exp23_final/val_once_cn1.log). Sealed synthetic confirmation and ablation: [metrics](results/metrics/exp22_A12_CONFIRMATION_CN1.json).

## Method overview

```
line y -> causal physics features + one-sided tip-radius bounds
       -> learned evidence: 9 bagged HistGradientBoosting line models + 3 small GRUs
       -> Prime05 causal CUSUM-style readout -> p_deg
       -> max with physics guards: Seam40, DT1 (double-tip companion),
          geometric certificate (G > 2 nm), N1 companion
```

- **Learned evidence.** Per-line log-likelihood ratios from 9 bagged `HistGradientBoostingClassifier` models and 3 small numpy GRUs, trained on simulated scans only, are combined and read out by a causal one-sided CUSUM-style statistic (Prime05).
- **Physics guards** raise `p_deg` by max-combination and never backdate an alarm: Seam40 (raw-row guard), DT1 (double-tip companion), a geometric certificate that fires when the image rises faster than a nominal 15 degree cone tip allows (`G > 2 nm`, by Azza Fadhel; see [Geometric certificate](#geometric-certificate)), and N1 (a clean-prefix-corrected double-tip companion that can only remove DT2 flags, active at 5 nm/px).
- **Warm-up and healthy reference.** Rows 0-102 are treated as a healthy (nominal-tip) reference block and carry no learned evidence; only the geometric certificate may fire there. This healthy-reference condition is a challenge convention, confirmed by the organizer Mohtadin Hashemi in direct email correspondence. He also cautioned against relying on a long healthy reference in real experiments, which this design does for its learned evidence (see Limitations).
- **Type classifier.** SO-HGB (HistGradientBoosting on scan descriptors), evaluated on the last line.
- **Radius and surface.** E5 reconstruction runs in `finalize()` after the last line and may use the whole scan.

Design rationale and evidence: [docs/methodology.md](docs/methodology.md).

## Results on the official validation set

The final frozen model was evaluated on the official validation split **once** (`experiments/exp23_final/val_once_cn1.py`; raw output `results/metrics/exp23_val_once_cn1.json`); nothing was changed afterwards. Surface RMSE truth is not available for validation, so no surface RMSE is reported. Each threshold tau comes from the official calibration rule on the **40 pooled clean scans** (30 train + 10 val): "official tau" targets a pooled false-alarm rate (FAR) of 5 %, "strict tau" sits just above the highest pooled clean peak (0 % pooled FAR). The same protocol is applied to the organizer baseline.

| Metric (val, 50 scans: 40 degraded, 10 clean) | Baseline, official tau (0.500) | **TipGuard C+N1, official tau (0.688)** | Baseline, strict tau (0.855) | **TipGuard C+N1, strict tau (0.991)** |
|---|---|---|---|---|
| Pooled calibration FAR (40 clean scans) | 5 % (2/40) | 5 % (2/40) | 0 % (0/40) | 0 % (0/40) |
| Mean / median penalized latency (lines) | 283.2 / 184.0 | **126.5 / 2** | 408.8 / 357.5 | **199.8 / 133** |
| Mean latency reduction vs baseline, same calibration | - | **55.3 %** | - | **51.1 %** (95 % CI [34 %, 67 %]) |
| Valid / premature / missed (of 40) | 16 / 1 / 23 | **33 / 3 / 4** | 2 / 0 / 38 | **26 / 0 / 14** |
| Macro-F1 (type) | 0.251 | **0.599** | 0.102 | **0.557** |
| Radius RMSE, classes 1-2, mean (nm) | 12.07 | **7.67** | 12.07 | **7.67** |
| Runtime | | ~14.7 ms/line | | |

Notes:

- **Pooled calibration is not independent evaluation.** The pooled FAR is the main calibration metric, but it is in-sample: the 10 validation clean scans are part of the 40 used to set tau, and both strict thresholds are set by a validation clean scan, so "0 %" holds on those 40 scans by construction.
- **Validation-only clean alarms (of 10).** Official tau: baseline 1, TipGuard **2** (realised validation rate 20 % against the 5 % target; 0 of 30 train clean). Strict tau: 0 for both. With 10 clean scans this estimate is very coarse. As a partial independent check, the baseline calibrated on the 30 training clean scans only (strict, tau 0.545) still alarms on 1 of 10 clean validation scans (mean latency 286.1). TipGuard was **not** run under training-only calibration; its threshold could only be lower, so its validation clean-alarm count would be at least 2.
- **Confidence interval.** The strict-comparison CI is a paired bootstrap over the 40 degraded validation scans (10 000 resamples, seed 20261216; difference -209 lines, [-296, -131]). It is conditional on the selected thresholds and does not include calibration uncertainty. No CI was computed for the official-tau comparison.
- The mean is dominated by a few hard scans: the median latency is 2 lines, and the mean over valid triggers only is 43.0 lines (official tau).
- Baseline figures at the official tau are the organizer baseline's own operating point on val (from `contrib/stage6a_stage10/reports/` and `docs/challenge.md`). The strict-tau baseline row was computed with the official scorer on the same baseline validation predictions (script and output: [experiments/exp24_strict_baseline/](experiments/exp24_strict_baseline/strict_baseline_and_ci.py); inputs are the official package and the baseline's validation predictions, which are not committed).

## Geometric certificate

A noise-free image of a nominal cone tip (half-angle 15 degrees) cannot rise between two consecutive lines by more than `pixel_size / tan(15 deg)`. If the rise exceeds that bound by more than **2 nm** in both trace and retrace at the same pixel, the observation violates the nominal-tip imaging model, indicating possible tip degradation, and `p_deg` is set to at least 0.999 ([src/models/geometric_guard.py](src/models/geometric_guard.py), by Azza Fadhel). The certificate uses only lines `t` and `t-1`, needs **no healthy reference**, and has **no learned parameters**; the 15 degree half-angle comes from the challenge's nominal tip model, while the 2 nm margin is manually selected.

**Contribution (sealed synthetic ablation, 400 clean + 1,600 degraded scans, under matched false-alarm calibration; `results/metrics/exp22_A12_CONFIRMATION_CN1.json`):** adding the certificate to the otherwise identical arm without it lowers the strict-calibration mean penalized latency from **334.1 to 214.2 lines (-35.9 %)**. At the 5 % operating point the gain is smaller (104.0 to 95.1 lines, -8.5 %). The evidence is synthetic only; the ablation was not repeated on the official validation set. The rule assumes the nominal tip model (15 degree half-angle) and never fired on any clean scan of our development sets, which does not guarantee this for other instruments.

## Robustness and protocol

- **Pre-registration.** Research decisions, endpoints and decision margins were written down before the corresponding test sets were generated ([docs/research/preregistration.md](docs/research/preregistration.md), with a dated amendment log).
- **Model selection.** The learned components were selected on pre-declared synthetic sets; official train (5-fold CV, frozen folds in `configs/cv_folds_train.json`) served as a non-inferiority check.
- **One-time confirmation.** The frozen C+N1 passed a gated confirmation on freshly generated synthetic sets before the validation run (`results/metrics/exp22_A12_CONFIRMATION_CN1.json`).
- **Rejected candidates** (negative results included) are documented in [docs/experiment_log.md](docs/experiment_log.md) and `results/metrics/`.
- **Causality.** For C+N1, replacing every row from line 500 onward with another scan leaves all outputs before line 500 bit-identical (`results/metrics/exp22_a20_causality.json`); the official `audit_causality` passed on earlier frozen versions, and online output equals offline output (freeze scripts and tests).

## Repository layout

```
src/                         detectors, features, preprocessing, evaluation harness (src/paths.py: paths)
experiments/exp00..exp23/    one folder per experiment: scripts, config, report, logs
docs/                        methodology, reproducibility, experiment log, pre-registration (start at docs/README.md)
results/                     metrics (JSON), figures, blind_test/ predictions
submission/                  report PDF
tests/                       causality and unit tests
configs/                     frozen CV folds
contrib/stage6a_stage10/     Azza Fadhel's work: geometric onset detection and physics-informed
                             classification (standalone detector, reports, tests); her geometric rule
                             is integrated into TipGuard as the G guard (src/models/geometric_guard.py)
```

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
- Guards are hand-designed physics rules tuned on simulated scenarios from the same generator family used for training. The geometric certificate has no learned parameters, but its 2 nm margin was selected manually (the 15 degree half-angle comes from the nominal tip model).
- **Healthy-reference assumption.** The first 103 lines are treated as nominal-tip, as in the challenge (confirmed by the organizer, Mohtadin Hashemi, by email, who also cautioned against relying on a long healthy reference in real experiments). The learned evidence references these lines, so it may not transfer to real AFM experiments where no long healthy reference exists. In the official train and validation data, degradation onsets lie between lines 108 and 921.
- **Pooled calibration.** Calibration FAR is computed on the same 40 clean scans that set the thresholds (see Results); only 10 clean validation scans exist, and TipGuard has no training-only calibration run.

## AI-use disclosure

We used Claude and ChatGPT to discuss research ideas, assist with implementation and experimental analysis, and improve the writing. Both team members critically reviewed and verified the AI-assisted outputs used in the submission and take responsibility for the final work.

## Team, attribution and license

- **Team MicroMind:** Kashan Humayun (lead, TipGuard detector and pipeline), Azza Fadhel (geometric detection and physics-informed classification, `contrib/stage6a_stage10/`; the geometric G guard in TipGuard).
- Each ingredient (outer-bound tip estimation, sequential change detection such as CUSUM, learned detection on simulated data) has prior art; we claim no novelty beyond the combination and its evaluation. See [docs/literature_review.md](docs/literature_review.md).
- The challenge package (simulator, scorer, baseline, data) is by the Challenge 3.10 organizers and is not redistributed. Some base topographies come from [`Heath-AFM-Lab/afMLevel-data`](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) (CC-BY-4.0).
- License: MIT, see [LICENSE](LICENSE).
