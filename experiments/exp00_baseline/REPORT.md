# EXP-20261215-00 — Official baseline reproduced on train

**Config:** `config.json` · **Script:** `analyze.py` (`PYTHONPATH=. .venv/bin/python experiments/exp00_baseline/analyze.py`)
**Predictions:** `data/processed/pred_baseline_train/` (150 × .npz, official `score.py run`, prediction-gated, 4 workers, 2 min wall time)
**Metrics:** `results/metrics/exp00_baseline_train.json` · **Figures:** `results/figures/exp00_*.png`
**Split:** train only (150). Val untouched. No selection was performed (fixed official detector), so no internal dev split was needed.

## Reproduction
τ calibrated on the 30 train clean scans (official `metrics.calibrate_threshold`, FAR target 0.05, allowed = 1) is **0.5000257**. This is identical to the organizer's value. All metrics match `workstreams/WP4_validation/baseline_t009_scores.json → baseline_train_tau_from_train` **exactly**, despite a different platform (macOS arm64; NumPy 2.5.5 vs 2.2.6). ⚠ The baseline constants were fitted on train by the organizers, so these numbers are **in-sample**.

| | All | 1 nm/px | 5 nm/px |
|---|---:|---:|---:|
| FAR (clean) | 1/30 = 3.3 % | 1/15 = 6.7 % | 0/15 |
| Valid / premature / missed (of 120) | 49 / 12 / 59 | 19 / 12 / 29 | 30 / 0 / 30 |
| Latency mean / median (lines) | 323.8 / 238.0 | 332.2 / 280.0 | 315.4 / 174.0 |
| Valid-only latency median | 83 | 112 | 80 |
| Macro-F1 | 0.289 | 0.222 | 0.343 |

Per class, mean / median latency: blunting 209.8 / 145.5 · fracture 323.9 / 231.0 · **double tip 504.1 / 510.0** · debris 257.3 / 136.5.
Per-class F1: clean 0.49, blunting 0.46, fracture 0.29, **double tip 0.00**, debris 0.21.
Runtime: 3.07 s/scan mean (2.57 median, 7.9 max) → ≈ 3 ms/line, with 4 parallel workers on the M5.

## Diagnosed failure modes (computed from the predictions)
1. **Warm-up blindness.** p_deg is exactly 0 before line 238 on every scan (median first non-zero line 331). For onsets in [103, 240), 11 of 16 are missed, at mean latency 629.
2. **Forgetting.** 42 of 49 valid triggers fall back below τ by the last line, because the reference adapts to the damaged tip.
3. **Scene-driven premature alarms.** 12, all at 1 nm/px, on fibres, pores and beads, 17–602 lines before onset.
4. **Double tips are invisible to an apex-radius statistic** (F1 = 0; 27/30 predicted clean).
5. Worst cases are early-onset misses: e.g. scan_train_068 (double tip, y0 = 108, missed, 916 lines) and scan_train_149 (fracture, y0 = 127).

## Implications (hypotheses, not results)
- A reference fixed on the guaranteed-clean lines 0–102, plus a non-forgetting accumulator (CUSUM), directly targets failure modes 1 and 2.
- Mode 3 needs features that scene content can't mimic (one-sided sharpness bounds), or a reference that can follow scene changes without following tip changes.
- Mode 4 needs ghost/self-similarity features.
