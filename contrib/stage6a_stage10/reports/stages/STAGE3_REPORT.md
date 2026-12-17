# Stage 3 report: supervised causal multiscale detector

Date: 2026-12-14. CPU only, at most 4 workers, 1 BLAS thread per process. No Bayesian model, no final
calibration. **The calibration split and the official validation set were not used.**

## 0. Summary

**The hypothesis is not supported on the evidence so far.** Boosted trees over the 111 features overfit
the 100 fitting scans and raise too many false alarms on development scans.

- **Required provisional threshold, development:** 2 and 3 false alarms in 5 clean scans (target 5 %).
  Neither candidate meets the false-alarm target.
- The pre-declared rule selected **B (regularised)**. Its latency is 245 rows against 298 for CUSUM,
  but with 2 false alarms against 1, so the two are not comparable. Its macro-F1 is lower (0.22 v 0.35).
- **Out of fold on the 100 fitting scans**, all methods at 1 false alarm in 20: **A** is 44 rows faster
  than CUSUM (95 % interval -94 to +6) and 52 faster than the baseline (-95 to -11). **B is not better
  than either.** The selection rule and the larger sample disagree; see section 8.
- **Double tip is not improved.** 1 nm/px improves for A out of fold, not clearly elsewhere.
- False alarms appear to follow **what the surface looks like** more than any change in it (section 4).
- 19/19 tests pass. The selected detector runs in the unchanged official environment, and its official
  streaming output is bit-identical to cached inference on all 125 fit and dev scans.

| Deliverable | Path |
|---|---|
| Detector (numpy inference) | `spm/supervised.py` (`spm.supervised:SupervisedDetector`) |
| Training, evaluation, diagnostics, streaming, plots | `scripts/stage3_*.py` |
| Frozen candidates and selection rule / selected | `configs/stage3_candidates.json` / `configs/supervised.json` |
| Per-candidate configuration | `configs/stage3_{standard,regularised}.json` |
| Model weights (full and 5 folds each) | `models/stage3_*.npz` |
| Predictions: fit (in-sample), out-of-fold, dev | `runs/stage3/{standard,regularised}/{fit,oof,dev}/` |
| Official-runner output | `runs/stage3/official_{fit,dev}/` |
| All result tables | `reports/stage3_comparison.md`, `stage3_results.json` |
| Fit diagnostics, training, diagnostics, streaming | `reports/stage3_{fitdiag,training,diagnostics,stream}.json` |
| Figures | `reports/figures/stage3_{trajectories,onset_profiles,importance}.png` |
| ML requirements / tests and log | `configs/ml-requirements.txt` / `tests/test_stage3.py`, `logs/stage3_tests.log` |

## 1. Method

**Environment.** `ml-env/` is a venv layered on the official environment (scikit-learn 1.10.0, with
numpy 2.5.5 and scipy 1.18.1 unchanged). It is needed only for training. Trees are exported to `.npz`
and evaluated in numpy (agreement with scikit-learn about 1e-15). The official environment's file sizes
and modification times are unchanged.

**Features and preprocessing.** The 111 Stage 1 features (`FEATURES.md`), float32, no scaling and no
imputation; missing values are routed by each split. Pitch is the existing `pitch_is_5nm` feature.
Rows 96-1023 are used; rows 0-95 return clean.

**Model.** `q_t = softmax(F(x_t))`, `F_k = F0_k + 0.05 * sum_m f_mk`, one tree per class per iteration,
`p_deg = 1 - q_t[clean]`. These are model scores, **not calibrated state probabilities**.

**Objective.** Weighted multiclass log loss with L2 on leaf values:

    minimise  sum_t w_t ( -log q_t[y_t] )  + regularisation,     y_t = class if t >= onset else 0

**Weights** (fixed before training):
1. Clean part of a scan (clean scan, or before onset): mass `min(rows, 256)/256`, spread evenly.
2. Damaged part: mass 1 per scan. Rows within 256 of onset have relative weight 1; later rows together
   count at most as much as 256 early rows.
3. Classes rescaled to clean 0.5 and each damage class 0.125; mean weight 1.

So a long damaged segment does not count more than a short one, and early and ramping rows keep at
least half the weight of their scan. No subsampling: 92,800 rows (54,014 clean). No early stopping.

**Grouped folds.** 5 folds of 20 fitting scans, balanced by class and pitch, related sources kept
together (Stage 1 grouping). They give out-of-fold (OOF) predictions.

**Reported uncertainty** is bootstrap over scans, never rows.

## 2. Configurations and selection

| | A standard | B regularised |
|---|---|---|
| Iterations | 150 | **30** |
| Depth, leaves | 3, 8 | 3, 8 |
| Minimum rows per leaf, L2 | 500, 1.0 | 500, 1.0 |
| Persistence smoothing | none | none |

A was fixed before training. **B was chosen from fit-only diagnostics of A** and changes one thing:

| Weighted five-class log loss, A | 10 iter | 30 | 80 | 150 |
|---|---|---|---|---|
| In-sample | 0.97 | 0.66 | 0.38 | 0.22 |
| Out of fold | 1.23 | **1.18** | 1.26 | 1.39 |

The class prior alone scores 1.39, so **A at 150 iterations has no five-class skill on unseen scans**
by this measure. The alternative for B was a 32-row trailing mean. The rule, written beforehand, chose
it only if clean alarms were short spikes (median smoothed/raw peak below 0.7). The ratio was 0.76.

**Selection rule, frozen before any supervised dev prediction:** eligible if at most 1 false alarm on
the 5 dev clean scans; lowest latency among the eligible; if none is eligible, fewer false alarms.
**Neither was eligible; B was selected (2 false alarms against 3).**

## 3. Results

**Thresholds.** "Required" is the official rule on the 20 fit-clean scans. For the trees these scores are
in-sample. "OOF" (supplementary) applies the same rule to out-of-fold scores of those scans.

| | tau A | tau B |
|---|---|---|
| Required | 0.626 | 0.727 |
| OOF | 0.903 | 0.841 |

CUSUM 0.722 and baseline 0.500 are unchanged from Stage 2.

### Development (25 scans)
| Method | False alarms | Latency mean | median | valid / premature / missed | macro-F1 |
|---|---|---|---|---|---|
| NullDetector | 0/5 | 564 | 605 | 0 / 0 / 20 | 0.07 |
| Official baseline | 0/5 | 366 | 276 | 7 / 1 / 12 | 0.26 |
| CUSUM | 1/5 | 298 | 278 | 10 / 0 / 10 | 0.35 |
| GBDT A | **3/5** | 218 | 61 | 12 / 3 / 5 | 0.23 |
| **GBDT B** | **2/5** | 245 | 173 | 11 / 0 / 9 | 0.22 |
| GBDT A, OOF tau | 1/5 | 308 | 276 | 10 / 0 / 10 | 0.18 |
| GBDT B, OOF tau | 0/5 | 358 | 276 | 7 / 0 / 13 | 0.19 |

### Fitting (100 scans)
| Method | Predictions | False alarms | Latency mean | median | valid / premature / missed | macro-F1 |
|---|---|---|---|---|---|---|
| NullDetector | | 0/20 | 485 | 487 | 0 / 0 / 80 | 0.07 |
| Official baseline | | 1/20 | 314 | 212 | 35 / 6 / 39 | 0.31 |
| CUSUM | | 1/20 | 307 | 274 | 38 / 5 / 37 | 0.39 |
| GBDT A | in-sample | 1/20 | 133 | 19 | 56 / 24 / 0 | 0.99 |
| GBDT B | in-sample | 1/20 | 163 | 88 | 58 / 12 / 10 | 0.82 |
| GBDT A | **OOF** | 1/20 | 262 | 158 | 42 / 8 / 30 | 0.33 |
| GBDT B | **OOF** | 1/20 | 325 | 255 | 33 / 3 / 44 | 0.27 |

The in-sample rows measure memorisation, not performance. CUSUM and baseline numbers on fit are also
partly in-sample (their constants used these scans), which favours them against the OOF rows.

### Paired latency difference, rows (negative = trees faster)
| Comparison | Mean | 95 % interval |
|---|---|---|
| Dev, B - CUSUM (required tau, unequal false alarms) | -53 | -143 to +42 |
| Dev, B - baseline (required tau, unequal false alarms) | -121 | -227 to -38 |
| OOF, A - CUSUM | -44 | -94 to +6 |
| OOF, A - baseline | -52 | -95 to -11 |
| OOF, B - CUSUM | +18 | -23 to +63 |
| OOF, B - baseline | +11 | -22 to +47 |

Dev macro-F1, B - CUSUM: -0.12 (-0.34 to +0.11).

**Diagnostic only (threshold set on dev itself):** latency at 0 / 1 dev false alarms: CUSUM 360 / 211,
baseline 366 / 363, A 358 / 266, B 264 / 258. The ranking flips with one scan.

### By class, development: mean penalised latency (valid / premature / missed), F1
| Method | Gradual blunting | Abrupt fracture | Double tip | Debris |
|---|---|---|---|---|
| Baseline | 210 (3/0/2), 0.50 | 291 (1/1/3), 0.33 | 682 (0/0/5), 0.00 | 283 (3/0/2), 0.00 |
| CUSUM | 203 (3/0/2), 0.33 | 152 (3/0/2), 0.25 | 574 (1/0/4), 0.22 | 262 (3/0/2), 0.50 |
| GBDT A | 139 (4/1/0), 0.25 | 215 (2/1/2), 0.00 | 428 (2/0/3), 0.33 | 91 (4/1/0), 0.22 |
| **GBDT B** | 174 (3/0/2), 0.22 | 159 (2/0/3), 0.00 | 577 (1/0/4), 0.25 | 72 (5/0/0), 0.29 |

Clean-class F1: baseline 0.45, CUSUM 0.42, A 0.33, B 0.35. Medians and the OOF tables are in
`stage3_comparison.md`.

### By pixel pitch: false alarms, mean latency (valid / premature / missed)
| Method | Dev 1 nm | Dev 5 nm | OOF or fit 1 nm | OOF or fit 5 nm |
|---|---|---|---|---|
| Baseline | 0/3, 306 (3/1/6) | 0/2, 427 (4/0/6) | 1/10, 317 (15/6/19) | 0/10, 310 (20/0/20) |
| CUSUM | 0/3, 331 (3/0/7) | 1/2, 264 (7/0/3) | 0/10, 426 (8/1/31) | 1/10, 187 (30/4/6) |
| GBDT A | 2/3, 223 (5/2/3) | 1/2, 214 (7/1/2) | 1/10, 309 (15/6/19) | 0/10, 216 (27/2/11) |
| GBDT B | 1/3, 281 (4/0/6) | 1/2, 210 (7/0/3) | 1/10, 380 (9/3/28) | 0/10, 270 (24/0/16) |

### Confusion matrices (rows true, columns predicted; clean, blunting, fracture, double, debris)

    Dev, GBDT B          Dev, CUSUM           OOF, GBDT A             OOF, GBDT B
    3 0 1 1 0            4 0 0 1 0            19  0  1  0  0          19  0  0  0  1
    2 1 1 0 1            2 1 1 0 1             3  6  5  0  6           5  7  6  0  2
    3 1 0 1 0            2 0 1 2 0             5  3  6  0  6          11  3  3  0  3
    4 0 0 1 0            4 0 0 1 0            18  0  1  0  1          19  1  0  0  0
    0 2 2 0 1            2 0 1 0 2             4  2  4  2  8           9  2  3  2  4

### Runtime
| | 1 nm | 5 nm |
|---|---|---|
| Supervised detector, one core | 3.4 ms/row | 8.3 ms/row |
| CUSUM | 3.4 ms/row | 8.4 ms/row |
| Baseline | 1.7 ms/row | 7.1 ms/row |

Tree evaluation is 0.04 ms/row; the rest is feature extraction. Training on one core: A 17 s, B 4 s.
Official runner, 4 workers: fit 162 s, dev 42 s.

## 4. Scientific findings

**Overfitting.** See the in-sample and OOF rows above. A damaged scan's peak exceeds a clean scan's peak
with probability 1.00 / 0.89 / 0.65 (A: in-sample / OOF / dev) and 0.97 / 0.87 / 0.73 (B). Dev row-level
log loss (1.06 for B) is no worse than OOF (1.18); what fails on dev is the scan maximum on clean scans.

**False alarms follow appearance.** On clean scans, the mean score in the first 32 rows after warm-up,
when little can have changed, predicts the scan's peak score (rank correlation 0.85 for B on 20 OOF
scans, 0.75 for A). Absolute level features (`*__lvl32`, 21 of 111) take 32-33 % of the split gain. They
describe the surface, so the trees can learn which surfaces in fit were damaged. This is the likely
mechanism; it was not tested by retraining without them.

The dev false alarms of B are `train_091` (circular fibres, 1 nm) and `train_120` (bacteria, 5 nm). A
adds `train_013` (mixed, 1 nm). `train_120` also fooled CUSUM.

**No learned position prior found.** OOF mean score on clean scans is flat across row bins (B: 0.22,
0.28, 0.28, 0.27, 0.27), apart from a slightly lower first bin.

**Feature families** (figure `stage3_importance.png`; not causal evidence):

| Family (features) | Gain share A / B | Held-out binary loss increase when permuted, A / B |
|---|---|---|
| Radius (6) | 0.22 / 0.29 | 0.168 / 0.159 |
| Morphology (45) | 0.33 / 0.30 | 0.051 / 0.019 |
| Spectral (35) | 0.21 / 0.17 | 0.025 / 0.027 |
| Trace-retrace (20) | 0.19 / 0.19 | 0.024 / 0.020 |
| Ghost (4) | 0.05 / 0.05 | 0.051 / 0.030 |
| Pitch (1) | 0.00 / 0.00 | 0 / 0 |

**No tree splits on the pitch feature.** `band_fine` is missing exactly at 5 nm, so pitch is available
through missingness; whether the trees use it that way was not isolated.

**Radius reliance is high, especially for B.** Radius features hidden at inference (same model):

| OOF, fit scans | A: latency, valid | B: latency, valid |
|---|---|---|
| With radius | 262, 42 | 325, 33 |
| Hidden, same tau | 316, 36 | 446, 11 |
| Hidden, tau reset to 1 false alarm in 20 | 288, 38 | 377, 24 |

On the 21 fitting scans where radius is naturally missing in most rows, B detects 2 of 17 damaged ones
(latency 512); A detects 7 (341).

**Double tip: no real gain.** OOF, A and B each detect 1 of 20 (CUSUM 4/20, baseline 0/20, both on fit);
18-19 of 20 are predicted clean. Mean OOF score rises only from about 0.31 to 0.45 after onset (B),
against 0.32 to 0.75 for debris. Dev counts (A 2/5, B 1/5) come with the excess false alarms and fall to
0/5 at the OOF thresholds.

**Around onset** (`stage3_onset_profiles.png`, OOF): scores are flat before onset, so there is no sign of
anticipation. Debris and fracture rise within the first 32 rows, blunting over about 100, as expected
from the physics. Pre-onset levels (0.2 for A, 0.3 for B) are high relative to the gap to threshold.

## 5. Verification

| Check | Result |
|---|---|
| Official causality audit (decoy future rows) and prefix run | pass |
| Scan ID, source, category, onset, class, seed in `scan_info` altered | output unchanged |
| Streaming vs cached, both candidates, also with 8-row smoothing | bit-identical |
| Official gated runner vs cached, selected, 125 scans; official scoring CLI | bit-identical; match |
| Inference does not import scikit-learn | pass |
| Fresh state, two detectors interleaved | pass |
| Numpy trees vs scikit-learn with 30 % injected and all-missing values | within 1e-12 |
| Retraining reproduces saved weights; saved models reproduce predictions | exact |
| All stored outputs valid, clean during warm-up | pass |
| Only fit scans can train; calibration refused and absent from all outputs | pass |
| Weights, grouped folds, thresholds, selection rule, metric reproduction | pass |

19 tests, all pass.

## 6. Limitations
1. **5 clean dev scans.** One false alarm is 20 %. Selection between A and B rested on one scan.
2. The required in-sample threshold is **badly optimistic** for trees (0.63 v 0.90 for A).
3. Dev had already been looked at in Stage 2. Configurations were set from fit data only, but dev is no
   longer untouched.
4. OOF thresholds pool scores of five different models and are chosen on the scans they are scored on
   (equally true of the reference methods).
5. Class prediction on unseen scans is close to uninformative, above all for double tip.
6. Permutation and masking break the dependence between features; read them as sensitivity checks.
7. Surfaces are mostly synthetic; dev and cal have no real-AFM surfaces.
8. Radius and surface reconstruction are not produced.

## 7. Blockers
None for the next stage. Calibration with 5 clean cal scans remains unable to certify a 5 % false-alarm
rate (Stage 1, item 1), and this matters more for the trees than for CUSUM.

## 8. Decisions for review
1. **Which candidate to carry forward.** The frozen rule says B. The OOF evidence (80 damaged scans)
   favours A. I have kept B as selected, and did not change the rule after seeing results.
2. **Calibrate learned models out of fold**, not on scans they were trained on.
3. **Keep CUSUM as the statistical reference**; the trees have not displaced it.
4. **Candidate next changes, none evaluated on dev:**
   - Remove absolute level features to attack appearance-driven false alarms. This changes the feature
     set, so it needs your approval.
   - Add persistence: on fit OOF, a 32-row mean took A from 262 to 241 rows at 1 false alarm in 20
     (valid 42 to 48, premature 8 to 17).

## 9. Reproduction
Needs the Stage 0 environment and baseline predictions, the Stage 1 splits and cache, and the Stage 2
results.

```sh
cd $ROOT
. ./env.sh
export MPLCONFIGDIR=$P/.home/mpl
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python     # official environment
ML=$P/ml-env/bin/python                                      # project ML environment
# once, only if ml-env/ is absent:
$PY -m venv --system-site-packages ml-env
$ML -m pip install -r configs/ml-requirements.txt numpy==2.5.5 scipy==1.18.1
run() { taskset -c 0-3 nice "$@"; }

run $ML scripts/stage3_fitdiag.py     > logs/stage3_fitdiag.log      # fit only; informed B
run $ML scripts/stage3_train.py       > logs/stage3_train.log        # reads the frozen candidates
run $ML scripts/stage3_evaluate.py    > logs/stage3_evaluate.log     # dev, selection, tables
run $ML scripts/stage3_diagnostics.py > logs/stage3_diagnostics.log
run $PY scripts/stage3_stream.py      > logs/stage3_stream.log       # official runner, no sklearn
run $PY scripts/stage3_plots.py       > logs/stage3_plots.log
run $ML -m unittest -v tests.test_stage3 > logs/stage3_tests.log 2>&1
```
Stages 0-2 and the official files under `upstream/` are unchanged.
