# Stage 2 report: statistical sequential detection baseline

Date: 2026-12-14. CPU only, at most 4 workers, 1 BLAS thread per process. No gradient boosting or
Bayesian inference. **The calibration split and the official validation set were not used.**

## 0. Summary
- Selected detector: **two-sided CUSUM** on 7 channels in 5 families. Threshold is provisional.
- **Development:** mean penalised latency 298 rows against 366 for the official baseline and 564 for
  doing nothing; 1 false alarm in 5 clean scans (baseline 0 in 5).
- **The advantage over the baseline is not established.** Paired difference on 20 degraded dev scans:
  -69 rows, bootstrap 95 % interval -152 to +6. On fitting scans the two are level (307 vs 314).
- Better than the baseline at 5 nm/px, **worse at 1 nm/px**, where it is close to radius-only.
- Double tips are still largely missed.
- 20/20 Stage 2 tests pass; streaming and cached outputs are bit-identical on all 125 scans.

| Deliverable | Path |
|---|---|
| Detector | `spm/detector.py` (`spm.detector:StatisticalDetector`), `spm/stage2.py` |
| Configurations and fitted statistics | `configs/detector.json` (selected), `detector_ewma.json`, `detector_cusum.json` |
| Predictions (fit, dev) | `runs/stage2/{ewma,cusum}/`, official-runner output `runs/stage2/official_{fit,dev}/` |
| Comparison table | `reports/stage2_comparison.md`, `reports/stage2_results.json` |
| Plots | `reports/figures/stage2_trajectories.png` |
| Streaming, runtime, diagnostics | `reports/stage2_stream.json`, `reports/stage2_diagnostics.json` |
| Tests and log | `tests/test_stage2.py`, `logs/stage2_tests.log` |

## 1. Formulation

**Channels** (per-row Stage 1 values; no features added or changed):

| Channel | Family | Evidence | Why (Stage 1 fitting scans) |
|---|---|---|---|
| `app_log_radius` | radius | rise only | strongest shift; dilation by a blunter tip cannot sharpen |
| `rough` | morphology | two-sided | moves for debris and fracture, direction depends on pitch |
| `curv10_peak` | morphology | two-sided | convex tops flatten |
| `band_high` (10-40 nm) | spectral | two-sided | present at both pitches |
| `acf_len` | spectral | two-sided | correlation length grows with blunting |
| `tr_decorr` | trace-retrace | two-sided | informative at 5 nm |
| `ghost_excess96` | ghost | rise only | general autocorrelation change; **not specific to double tips** |

Left out: the temporal summaries (correlated with these, and the detector does its own accumulation),
redundant morphology (`range`, gradients, `asym`), residual spread and lag (flat in Stage 1),
`band_fine` (absent at 5 nm).

**Reference and normalisation** (pitch `p`, rows 0-95 of the current scan):

    R_j = median(x_j)          S_j = max(1.4826 MAD(x_j), sigma_j(p))
    z_j,t = asinh((x_j,t - R_j) / S_j),   t >= 96

`sigma_j(p)` is the median over fitting scans of the within-scan robust spread on clean rows. It stops a
near-constant reference from inflating later changes. A channel with fewer than 24 reference values is
off for that scan. The ghost excess is already relative to the reference, so its centre and spread come
from fitting clean rows.

**Accumulators**

    EWMA   m_t = (1-l) m_{t-1} + l z_t,  l = 2/33;          e = |m|      (rise only: max(m, 0))
    CUSUM  g+ = max(0, g+ + z_t - k),  g- = max(0, g- - z_t - k),  k = 1
           e = max(g+, g-)                                              (rise only: g+)

**Score**

    e_j~ = e_j / q_j(p)     q_j = 95th percentile of e_j on clean fitting rows (floor 0.5 EWMA, 5 CUSUM)
    F_f  = mean of e_j~ over the active channels of family f
    s_t  = mean of the two largest F_f
    p_deg = s_t / (1 + s_t)

Two families are needed, or one very strong one, so a single odd statistic does not alarm by itself.
Averaging within families avoids counting correlated channels as independent evidence.
**`p_deg` is a monotone transform of a score, not a probability of degradation.**

**Missing values** leave that channel's state unchanged; a channel not yet observed is excluded.

**Class probabilities** (crude, fit-only templates): `v_t` = signed normalised channel vector;
`T_c,p` = mean of `v` over rows y0+32 to y0+288 of fitting scans of class `c` at pitch `p`;
`P(c) = p_deg * softmax(4 cos(v_t, T_c,p))` for c = 1..4, `P(0) = 1 - p_deg`.

**Causality.** State uses rows up to `t` only. The row index decides only when the reference ends.
Scan ID, source, category, onset and simulator parameters are never read.

**Warm-up limitation.** `p_deg = 0` for rows 0-95, so nothing can be flagged there, and damage already
present in those rows would become part of the reference. The specified earliest onset is row 103.

## 2. Parameter choices

| Parameter | Value | Basis |
|---|---|---|
| Reference rows, minimum values | 96, 24 | Stage 1 |
| EWMA `l` | 2/33 | 32-row span, Stage 1 window |
| CUSUM `k`, overflow guard | 1.0, 1e6 | a priori |
| Compression | asinh | see below |
| Families in the score | 2 of 5 | a priori |
| `sigma`, ghost centre and spread, `q`, templates | per pitch | fitting split only |
| Threshold `tau` | EWMA 0.5545, CUSUM 0.7217 | official rule on 20 fit-clean scans (1 may alarm) |

**One design change, made on fitting data before any dev evaluation.** The first version clipped `z`
at 4 and capped CUSUM at 200. At 1 nm/px the clean 95th percentile equalled that ceiling, so evidence
could never exceed 1 and the detector could hardly alarm. `asinh` replaced the clip and the cap became
an overflow guard.

**Selection rule, written before dev was evaluated:** lower dev mean penalised latency, unless that
configuration has more than one extra dev false alarm. CUSUM: 297.8 with 1 false alarm. EWMA: 351.2
with 0. CUSUM selected.

## 3. Results
Latency is the official penalised one: missed or premature costs `1024 - y0`. All methods take their
threshold from the same rule on the same 20 fit-clean scans.

**Fitting and development are not equally clean.** Our statistics and templates come from fit; dev
chose between two configurations. The baseline's constants were fitted on all 150 training scans,
including dev, which favours it.

### Overall
| Split | Method | False alarms | Latency mean | median | valid / premature / missed | macro-F1 |
|---|---|---|---|---|---|---|
| fit | **CUSUM** | 1/20 (5 %) | 306.5 | 274.0 | 38 / 5 / 37 | 0.393 |
| fit | EWMA | 1/20 (5 %) | 316.2 | 280.0 | 30 / 7 / 43 | 0.272 |
| fit | Official baseline | 1/20 (5 %) | 313.9 | 212.0 | 35 / 6 / 39 | 0.310 |
| fit | NullDetector | 0/20 | 484.8 | 486.5 | 0 / 0 / 80 | 0.067 |
| dev | **CUSUM** | 1/5 (20 %) | 297.8 | 278.0 | 10 / 0 / 10 | 0.345 |
| dev | EWMA | 0/5 | 351.2 | 281.5 | 7 / 2 / 11 | 0.202 |
| dev | Official baseline | 0/5 | 366.4 | 275.5 | 7 / 1 / 12 | 0.258 |
| dev | NullDetector | 0/5 | 564.4 | 604.5 | 0 / 0 / 20 | 0.067 |

- CUSUM against baseline on dev, scan by scan: faster 8, equal 9, slower 3.
- **It wins by catching more, not by being quicker.** On valid triggers only, its median delay is 85
  rows (fit) and 137 (dev), against 82 and 92 for the baseline.

### By class: mean penalised latency (valid / premature / missed)
| Split | Method | Gradual blunting | Abrupt fracture | Double tip | Debris |
|---|---|---|---|---|---|
| fit | CUSUM | 325 (10/1/9) | 265 (11/1/8) | 358 (4/2/14) | 278 (13/1/6) |
| fit | Baseline | 224 (14/0/6) | 299 (10/4/6) | 460 (0/1/19) | 271 (11/1/8) |
| dev | CUSUM | 203 (3/0/2) | 152 (3/0/2) | 574 (1/0/4) | 262 (3/0/2) |
| dev | Baseline | 210 (3/0/2) | 291 (1/1/3) | 682 (0/0/5) | 283 (3/0/2) |

On fitting scans the baseline is clearly better on gradual blunting. Dev has only 5 scans per class.

### By pixel pitch
| Split | Method | Pitch | False alarms | Latency mean | median | valid / premature / missed |
|---|---|---|---|---|---|---|
| fit | CUSUM | 1 nm | 0/10 | 425.9 | 376.0 | 8 / 1 / 31 |
| fit | CUSUM | 5 nm | 1/10 | 187.1 | 95.5 | 30 / 4 / 6 |
| fit | Baseline | 1 nm | 1/10 | 317.3 | 255.0 | 15 / 6 / 19 |
| fit | Baseline | 5 nm | 0/10 | 310.4 | 134.0 | 20 / 0 / 20 |
| dev | CUSUM | 1 nm | 0/3 | 331.3 | 294.0 | 3 / 0 / 7 |
| dev | CUSUM | 5 nm | 1/2 | 264.3 | 278.0 | 7 / 0 / 3 |
| dev | Baseline | 1 nm | 0/3 | 305.6 | 231.0 | 3 / 1 / 6 |
| dev | Baseline | 5 nm | 0/2 | 427.1 | 281.5 | 4 / 0 / 6 |

EWMA per pitch is in `reports/stage2_comparison.md`.

### Runtime
| | 1 nm | 5 nm |
|---|---|---|
| CUSUM detector, one core | 3.5 ms/row | 8.4 ms/row |
| Official baseline, one core | 1.7 ms/row | 7.1 ms/row |

Timed on 4 dev scans while other processes loaded the machine (load average about 19). The
official runner processed fit in 164 s and dev in 43 s with 4 workers. Feature extraction is almost all
of the cost: it computes all 111 Stage 1 features although 7 channels are used.

## 4. What drives the behaviour
**Triggers.** The radius family is one of the top two in 29 of 38 valid fit triggers and 7 of 10 on dev.

**Drift before onset.** CUSUM accumulates any lasting change, including a change in the sample. In
`stage2_trajectories.png` the clean 5 nm scan `train_120` climbs steadily into a false alarm, and the
5 nm fracture scan was already rising at its onset. This is not typical: the score had reached half the
threshold by the onset row in only 3 of 38 valid fit triggers and 1 of 10 dev triggers.

**Sensitivity limit** (noise-free synthetic channels; rows from a sustained shift to the alarm, shift
in pooled clean spreads; "never" = not within 928 rows):

| CUSUM | 2 | 5 | 10 | 30 |
|---|---|---|---|---|
| 1 nm, radius only | 468 | 158 | 104 | 67 |
| 1 nm, roughness + 10-40 nm band | never | never | never | 678 |
| 5 nm, radius only | 59 | 20 | 13 | 9 |
| 5 nm, roughness + 10-40 nm band | 643 | 218 | 143 | 93 |

At 1 nm/px, clean scans drift so much that the norms `q` and the threshold are very high, leaving the
radius as the only realistic route to an alarm. EWMA is bounded by `asinh(shift)` and in the same test
never alarms on the two non-radius channels at 1 nm.

## 5. Verification

| Test | Result |
|---|---|
| Official causality audit (decoy future rows; cuts 60, 95, 150, 300), prefix run | pass |
| Scan ID, source and category changed | output unchanged |
| Streaming vs cached, both configurations (sample of fit and dev) | bit-identical |
| Official gated runner vs cached, selected detector, all 125 fit and dev scans | bit-identical |
| Official scoring CLI vs reported metrics | match |
| Fresh state; two scans interleaved | pass |
| All missing; values missing mid-scan; no reference; unknown pitch | pass |
| `p_deg` in [0, 1], class probabilities valid, zero before row 96 | pass |
| Stationary noise: no alarm; rising and falling shifts: alarm only after onset | pass |
| Official digital twin, simulated fracture: clean silent, alarm after onset | pass |
| Calibration scans absent from every Stage 2 output and refused by the loader | pass |
| Statistics, norms and threshold reproduce from fitting scans | pass |

20 tests, all pass, 157 s.

## 6. Limitations
1. **Small samples.** 20 degraded and 5 clean dev scans; one false alarm is a 20 % rate. The dev
   advantage may not survive calibration or unseen scans.
2. **Threshold is provisional.** At final calibration, 5 clean cal scans allow no alarm, so `tau` will
   sit just above the highest of five clean peaks.
3. **1 nm/px is weak**, for the reason in section 4.
4. **Sample content looks like tip damage.** CUSUM never forgets a lasting content change. Its false
   alarm rate would also grow with scans longer than 1024 rows.
5. **Double tip:** 4 of 20 fit and 1 of 5 dev scans detected. No channel targets it specifically.
6. **Class probabilities are weak** and in-sample on fit. Do not read them as diagnoses.
7. No radius or surface estimate is returned (no truth exists to score one).
8. Dev and cal contain no real-AFM surfaces.
9. Slower than the baseline.

**Blockers:** none for the next stage. Reconstruction still lacks ground truth.

## 7. Reproduction
Needs the Stage 0 environment and baseline predictions (`runs/pred_train/`) and the Stage 1 splits and
cache.

```sh
cd $ROOT
. ./env.sh
export MPLCONFIGDIR=$P/.home/mpl
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python
run() { taskset -c 0-3 nice "$PY" "$@"; }

run scripts/stage2_fit.py      > logs/stage2_fit.log       # statistics, templates, tau (fit only)
run scripts/stage2_evaluate.py > logs/stage2_evaluate.log  # fit and dev comparison, selection
run scripts/stage2_stream.py   > logs/stage2_stream.log    # official runner, about 4 min
run scripts/stage2_plots.py    > logs/stage2_plots.log     # plots and diagnostics
run -m unittest -v tests.test_stage2 > logs/stage2_tests.log 2>&1
```
`unittest discover` would also run the Stage 1 suite, which opens every feature cache, calibration
scans included. The official files under `upstream/` are unchanged.
