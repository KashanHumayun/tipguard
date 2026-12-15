# EXP01 — Causal per-line features, self-referencing and CUSUM (TRAIN only)

_2026-12-15. Val split never read. Every number comes from the scripts in this folder._

## Setup
- 17 per-line features (`src/features/line_features.py`) on `min(levelled trace, levelled retrace)`, plus a trace − retrace family. Per-row levelling only. Causality is unit-tested (`tests/test_line_features.py`, 8 tests): changing future rows leaves earlier features, z-scores and CUSUM values unchanged.
- Normalisation (`src/features/reference.py`):
  - static: median/MAD over lines 0–102;
  - rolling: window 200, gap 20;
  - none: global per-pitch train constants.
  - z is clipped at ±5 and is 0 before line 103.
- Config: `config.json` (seed 20261215). Pipeline: `compute_features.py` → `separability.py` → `cusum_cv.py` → `plots.py`. `explore_scale_floor.py` is **post-hoc**.

## Results

**1. Within-scan separability** (`results/metrics/exp01_separability_*.csv`, `results/figures/exp01_auroc_heatmap.png`)
- Strongest features: `hf_frac_nm`, `hf_frac_px`, `slope_q99`, `ac_lag1`, `grad_energy`. All change in the physically expected direction: a degraded tip loses fine detail and steep slopes.
- The effect is very large at 5 nm/px for fracture and debris (median per-scan AUROC of `hf_frac` 0.00–0.04, first 100 post-onset lines) and moderate at 1 nm/px (0.20–0.42).
- Blunting: 0.20–0.32.
- **Double tip: no feature separates it** (0.45–0.61).

**2. Trace − retrace (H3): supported.** `tr_absdiff` and `tr_std` give per-scan AUROC 0.44–0.52 in every class×pitch cell. Under the "none" normalisation they rank first in pooled AUROC, but that is a between-scan confound, not tip information.

**3. Normalisation (H4): not supported as stated.** Static referencing beats rolling (the rolling reference absorbs gradual change: pooled |AUROC − 0.5| 0.165 vs 0.129 for `slope_q99`). But 40 % of clean scans still hit |z| = 5 for the median feature.

**4. CUSUM, 5-fold stratified CV, official metric functions** (`results/metrics/exp01_cusum_cv.json`)

| Variant | FAR | valid / premature / missed | mean / median latency | Δ mean vs baseline [95 % CI] |
|---|---:|---|---|---|
| static_step | 0.10 | 41 / 12 / 67 | 361.9 / 312.0 | +40.7 [+0.4, +80.9] |
| static_drift | 0.10 | 42 / 6 / 72 | 393.6 / 326.0 | +72.4 |
| rolling_step | 0.07 | 16 / 11 / 93 | 425.8 / 368.0 | +104.6 |
| rolling_drift | 0.07 | 10 / 3 / 107 | 460.7 / 416.5 | +139.5 |
| static_step_perpitch | 0.13 | 43 / 16 / 61 | 365.3 / 317.5 | +44.1 |
| **official baseline (same folds)** | 0.07 | 50 / 13 / 57 | **321.2 / 232.0** | — |
| post-hoc: scale floor ×1 / ×2 | 0.10 | 40/10/70 · 37/12/71 | 356.6 · 365.1 | — |

- **No CUSUM variant beats the baseline**, even though the baseline has an in-sample advantage (its constants were fitted on all of train).
- The 9 "valid" double-tip triggers have latencies of 81–621 lines. That fits chance, not detection.

**Why** (`results/figures/exp01_cusum_vs_baseline.png`, `exp01_worst_clean_scans.png`):
- Most clean scans have small CUSUM peaks (median 3–10).
- A few sparse or periodic scenes (pores and beads at 1 nm/px; grating and fibres at 5 nm/px) reach 400–2500, because content entering after line 103 shifts the same statistics a blunt tip does. Many scans also saturate right after line 103 because the reference MAD is tiny.
- τ is set by the top clean peaks, so sensitivity collapses everywhere.

## Conclusions
- Self-referenced global line statistics are **scene-confounded**. Large per-scan separability doesn't survive the clean-tail calibration.
- Recommendation: build on **content-independent, one-sided tip bounds**: per-feature sharpness certificates on detected convex features (cap fit, max slope on edges, narrowest-peak width). These only update when informative features are present. Use CUSUM on those bounds rather than on raw line statistics.
- Handle double tips separately with ghost or lag-correlation features (outside this study).
- Drop trace − retrace as a tip feature.
- Caveats: train-only CV, 6 clean scans per held-out fold (FAR quantised at 1/6), 30 scans per class.
- No `src/models/cusum_detector.py` was written; the approach isn't competitive.
