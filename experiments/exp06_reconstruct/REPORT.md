# EXP-20261215-06 — Tip-radius and surface reconstruction (train, shared 5-fold CV)

_Train only; val never read. Every number comes from the scripts in this folder. Config: `config.json`._

## 1. Ground truth
- `radius_truth.py`: R_eff(y) = max(R(y), r_plat) from manifest `tip_params` for the 60 class 1–2 train scans.
  - Matches `simulator.tips.tip_schedule` + `radius_per_line` (with the plateau) to **1.9 × 10⁻⁶ nm** max.
  - Also matches the SYNTH fork's independently written `train_truth/*.npz` exactly (0 of 60 differ).
  - Stored in `data/processed/exp06/radius_truth_train.npz`.
- Facts:
  - Blunting ramps last 39–220 lines (median 130) up to R_max 11.7–35 nm; 28 of 30 reach R_max before the scan ends.
  - 10 of 30 fractures are **plateau-only** (R stays 2 nm, R_eff = plateau 6–27 nm).
- Surface truth: SYNTH/exp04 `data/processed/synth/train_truth/` (analytic scans only, regenerated bit-exactly from `surface_seed`). **Coverage: 105 degraded analytic train scans; SimuScan/afMLevel excluded.**

## 2. Radius RMSE (nm, rows y ≥ y0, classes 1–2, n = 60) — `radius_eval.py`

| Estimator | Scenario | mean | median | blunting | fracture | 1 nm | 5 nm |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 do nothing | — | 20.40 | 19.82 | 20.51 | 20.29 | 19.53 | 21.27 |
| E1 official baseline finalize | c | 11.17 | 9.25 | 8.96 | 13.38 | 11.22 | 11.11 |
| E2 prior curve | a / b / c | 7.95 / 14.32 / 14.38 | 6.75 / 12.14 / 12.14 | | | | |
| E3 bound calibrated | a / b / c | 8.49 / 12.91 / 13.08 | 6.52 / 11.06 / 11.06 | | | | |
| E4 bound + prior shrink | a / b / c | **6.91** / 13.24 / 13.38 | 5.98 / 11.67 / 11.67 | 5.54 (a) | 8.29 (a) | | |
| **E5 learned offline** | **d** | **8.40** | **5.96** | 6.66 | 10.15 | 7.85 | 8.96 |
| E5b log target | d | 9.53 | 7.01 | | | | |

Scenarios: (a) oracle onset and class; (b) baseline trigger, oracle class; (c) baseline trigger and predicted class; (d) no trigger and no class.

- **E5 vs baseline (paired): −2.77 nm, 95 % CI [−4.40, −1.22]; better on 35 of 60 scans.**
- **Trigger-dependent estimators (b/c) are worse than the baseline.** A late or missing trigger leaves R0 on scored rows; with the baseline's trigger, the oracle-class gain mostly vanishes (14.3 vs 7.95). The baseline itself back-dates its radius by its window lag.
- E5 sidesteps the detector entirely. That is legitimate: `finalize()` sees the whole scan, and radius is scored on true classes 1–2 only, so a model trained only on class 1–2 scans and applied to every scan is the right target.
- Oracle a-scenario numbers (6.9–8.0) show what better onset timing would add.
- Worst cases: large-R fractures on smooth bacteria scenes (no certifiable features) and plateau fractures, where the cap certificate over-estimates R_eff (e.g. scan_train_046, grating, 5 nm/px).

## 3. Surface RMSE (nm, official `surface_rmse`, 105 degraded analytic scans) — `surface_eval.py`

| Method | mean | median | blunt | fract | double | debris |
|---|---:|---:|---:|---:|---:|---:|
| S0 mean(trace, retrace) (default) | 4.11 | 2.87 | 3.45 | 4.55 | 3.34 | 5.18 |
| S2 levelled + R0 erosion | 3.74 | 2.74 | 3.11 | 4.15 | 2.87 | 4.90 |
| S1 official baseline | 3.22 | 2.15 | 2.00 | 3.52 | **2.87** | 4.65 |
| **S3 levelled + E5-radius erosion** | **2.92** | **1.85** | **1.83** | **2.72** | 2.96 | **4.30** |
| S4 true-radius erosion (oracle; classes 1–2 only) | 1.73 | 0.90 | 1.46 | 2.03 | — | — |

- **S3 vs S1 (paired): −0.30 nm, 95 % CI [−0.52, −0.10]; better on 62 of 105 scans.**
- S3 is slightly worse on double tips (2.96 vs 2.87): E5 predicts a blunt radius for a tip that is sharp apart from its ghost. Classes 3–4 need a ghost- or debris-aware kernel.
- Twin check (`tests/test_reconstruction.py`): on noise-free twin scenes, erosion with the true tip cuts surface RMSE 4–7×. On ≤ 128 px crops the official `level_image` fails, because bead-dominated medians wreck the levelling (11.5 vs 4.6 nm raw); it is fine at ≥ 384 px.

## 4. Implementation — `src/models/reconstruction.py`
- `reconstruct(trace_lines, retrace_lines, pitch, trigger_line, class_id, bounds=None, model=None)` returns `{tip_radius_per_line, surface}`.
  - `bounds`: per-line cert/flank bounds, which a streaming detector can pass in.
  - `model`: a fitted E5 regressor. With none, it falls back to E3 from the trigger.
- Runtime per 1024² scan (M5, 2 threads): 8.1 s with precomputed bounds, 14.3 s computing them. Fitting E5 on 59 scans: 105 s.
- Tests: `tests/test_reconstruction.py` (4 pass).

## 5. Caveats
- Train-only CV with n = 60 (radius) and 105 (surface).
- The per-line bounds come from exp03's cache (`data/processed/exp03/bounds_train`, read-only dependency on `src/features/tip_bounds.py`).
- A deployable E5 needs a fitted model artifact. Fit it on all train class 1–2 scans (optionally plus val at the very end) and ship it with the code (`*.joblib` is git-ignored, so decide how to distribute it).
- It's unclear how reconstruction is graded on the hidden test, since the CSV has no columns for it.
- Surface truth exists only for analytic scenes.

Figures: `results/figures/exp06_radius_examples.png`, `results/figures/exp06_radius_rmse.png`.
Metrics: `results/metrics/exp06_radius_per_scan.csv`, `exp06_radius_summary.json`, `exp06_surface_per_scan.csv`, `exp06_surface_summary.json`.
