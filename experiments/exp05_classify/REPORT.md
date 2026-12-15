# EXP05 — Degradation-type classification (classes 1–4)

_2026-12-15. TRAIN only (120 degraded + 30 clean); val never read. Shared folds (`configs/cv_folds_train.json`). Settings pre-declared in `config.json`; all numbers come from `run.py` (`results/metrics/exp05_classify.json`)._

## Method
- 19 descriptors per scan, computed from lines ≤ 1023 relative to a **change line** c (`src/models/classifier.py`), plus a pitch flag:
  - robust post − pre shift of 9 exp01 features;
  - official certificate (`apparent_log_radius`): change, informative-line change, and **rise fraction** (early/late post level, ≈ 1 for a step, < 0.5 for a ramp);
  - rise fraction of hf / max slope;
  - hf trend;
  - 2D slope-autocorrelation "ghost" gain and offset;
  - left/right slope asymmetry;
  - slow-axis slope.
- Models: LR_oracle (trained at c = y0); LR_aug (trained at c ∈ {y0, +25, +50, +100}); HGB_aug (secondary).
- Test conditions:
  - oracle: c = y0;
  - lag50: c = y0 + 50;
  - baseline_trigger: c = the official baseline trigger at the per-fold τ. Untriggered scans become class 0, which gives the realistic 5-class macro-F1.

## Results (held-out, pooled over 5 folds)

| Model | 4-way acc, oracle (1 / 5 nm) | 4-way acc, lag50 | Macro-F1, ideal detector* | Macro-F1 with baseline detections | 4-way acc on 63 triggered |
|---|---|---|---|---|---|
| LR_oracle | **0.525** (0.45 / 0.60) | 0.425 | **0.617** | 0.275 | 0.333 |
| LR_aug | 0.492 (0.42 / 0.57) | 0.450 | 0.583 | 0.322 | 0.444 |
| HGB_aug | 0.450 (0.42 / 0.48) | 0.450 | 0.555 | **0.335** | 0.460 |
| Official baseline classifier | — | — | — | 0.289 | 0.444 |

\* Ideal detector = perfect detection at y0, no false alarms. This is the upper bound classification can reach with these descriptors. Chance 4-way accuracy is 0.25.

**Most discriminative descriptors** (Kruskal–Wallis H at c = y0):
1. `cert_rise` (45.5): ramp vs step. Blunting is at or below 0.5; fracture and debris are about 1.
2. `cert_delta` (38.3): the apex-radius certificate rises for blunting, fracture and debris, but stays about 0 for **double tip**, whose second apex leaves the main radius unchanged.
3. `dz_hf_frac_nm` (17.5), `dz_rough_local` (17.1), `rise_slope_q99` (16.5).

Ghost and asymmetry descriptors are weak (H 3.7–9.0).

## Findings
1. **Detection is the bottleneck for macro-F1, not typing.** With perfect detection, the same descriptors give macro-F1 ≈ 0.58–0.62. With the baseline's detections, 57 of 120 degraded scans are untriggered, and the score is 0.32–0.34. That is about +0.03–0.05 over the baseline's own classifier (0.289), and **no CI was computed**, so treat it as indicative only.
2. **Fracture is the hardest class** (oracle LR_aug: 6/30 correct). It's confused with debris (10) and double tip (8). Both fracture and debris are step changes with a radius jump; a chisel plateau looks like an extended lobe.
3. Blunting is identified well at the true onset (19/30) but degrades with lag (12/30 at +50). A trigger 50 lines late misses the start of the ramp, and blunting is then confused with fracture.
4. **5 nm/px is easier than 1 nm/px** at the oracle (0.57–0.60 vs 0.42–0.45).
5. Lag augmentation trades oracle accuracy for robustness: LR_aug is better than LR_oracle under realistic triggers (0.444 vs 0.333).

## Deliverables
- `src/models/classifier.py`:
  - `ClassAccumulator` (per-line state, lines ≤ y);
  - `descriptors(change_line)`;
  - `TypeClassifier` (JSON-serialisable LR);
  - `class_probs(p_deg, probs4)` for `Detector.step`.
- `tests/test_classifier.py`: 4 tests pass, including a decoy-future causality test and a check that streaming matches the offline path.
- Deployable model: LR_aug fitted on **all** train degraded scans, `data/processed/exp05/type_classifier_LR_aug_alltrain.json`. Standardised coefficients are in `results/metrics/exp05_lr_coefficients.json`.
- Figures: `results/figures/exp05_descriptor_distributions.png`, `results/figures/exp05_confusion.png`.
- Caches: `data/processed/exp05/cert/` (official certificate per line, 150 scans) and `data/processed/exp05/descriptors.npz`.

## Caveats
- n = 30 per class (15 per pitch); CV only, no CI on the F1 differences. The baseline classifier's constants were fitted on all train (in-sample), while ours are CV.
- Many `dz_*` descriptors saturate at ±20, because the pre-window MAD is tiny on some scenes. Clipping loses information, and a scale floor or rank-based shift may help.
- Ghost descriptor: the post − pre autocorrelation difference is confounded by scene changes between windows. exp02's dedicated ghost features may be stronger and should replace it.
- Runtime: the streaming accumulator calls `apparent_log_radius` (~0.7 ms/line) plus exp01 features per line. Descriptors are computed once at the last line.
- `replot.py` regenerates the figures. The first run's distribution figure listed the first 8 descriptors instead of the top 8, and has been fixed.
