# EXP08 — Audit / red team (train only; val and hidden never read)

Scripts: `recompute.py`, `causality_audit.py` (`rerun` mode), `robustness.py`, `time_d3.py`; test `tests/test_audit_harness.py`.
Outputs: `results/metrics/exp08_{recompute,causality_audit,robustness,d3_timing}.json`, `results/figures/exp08_tau_bootstrap.png`.

## 1. Harness recomputation — PASS
An independent re-implementation (official formulas only) reproduces the leaderboard **exactly** for official_baseline (2/30 FA, 50/13/57, 321.25/232.0) and exp02_ghost_corr_pos (2/30, 25/12/83, 388.9/357.5). Folds are perfectly stratified: 3 scans per class×pitch per fold, covering all 150.

## 2. Causality — PASS for all, with 1 pending
Official `audit_causality`, decoy rows after cuts 150/400/700, 5 scans (all classes, both pitches) per component:
- pass 5/5: bound_cusum_combined, ghost_corr_tracker, peakdrop_tip_tracker, exp01 line-feature CUSUM, ClassAccumulator descriptors, **TipGuardD3**.
- Positive control: the official PeekingDetector with leaking rows → CausalityError (2/2), so the audit is effective.
- Three transient ClassAccumulator failures coincided with `src/models/classifier.py` being edited concurrently. They pass on re-run.
- **Pending:** `src/models/learned_detector.py:LearnedDetector` has no trained model yet (`model=None`; AttributeError at line 219). Re-audit once exp09 ships its model.
- Caveat: the audit is vacuous when outputs are constant (bound_cusum on scan_train_001, D3 on scan_train_010 never left 0).
- No detector code reads labels or `sample_category`/`sample_source` (grep).

## 3. τ fragility
- Bootstrap of the clean calibration set (n = 24 or 40 drawn from 30): P(FAR on the 30 clean > 5 %) ≈ 0.49–0.55 for both methods. LOO-clean FAR = 2/30 = 6.7 % for both. **Meeting FAR ≤ 5 % on an unseen clean set is roughly a coin flip at the calibrated τ.**
- Calibration noise alone moves mean latency by: baseline 5–95 % 320–328 lines; ghost 363–397.
- Fold-seed noise (30 reseeded 5-fold CVs): baseline 321–331 (SD 2.7), FA 2–4/30; ghost 371–398 (SD 6.4).
- A stricter τ (0 allowed, above the highest calibration clean peak) is almost free. Baseline: FA 2 → 1, premature 13 → 9, mean 321.3 → 320.6. Ghost: FA 2 → 1, premature 12 → 5, mean +6.6.

## 4. Generalisation
- Leave-one-category-out (τ only; neither method trains): baseline pooled 328.3 (CV 321.2), FA 3/30; ghost 382.3 (CV 388.9), FA 2/30. **No collapse.**
- Real-image bases are the hardest. afMLevel mean latency: baseline 479 vs 311 on analytic (2/8 valid); ghost 576 (0/8). Bacteria: baseline 0/16 valid.
- Ghost is a scene specialist: grating 19/20 valid, mean 20.7 lines; near-useless on fibres and pores.
- A learned detector (D3) must still be LOCO-tested: it trains, so scene leakage is possible.

## 5. Label assumptions — all hold on train
- Onset ∈ [108, 921]; clean onsets −1; detach −1; scan_angle 0; pitch ∈ {1, 5}.
- Cap radius non-decreasing after onset (120/120) and unchanged before onset. Blunting changes first at y0 + 1 (30/30); fracture at y0 (20/30). **10/30 fractures are plateau-only (radius_nm = 2.0, plateau 7–19 nm)**, so the cap radius never changes and the scored R_eff = max(R, r_plat). exp06 handles this correctly (`radius_truth.py:19`).
- first_observable never precedes onset.
- Miss penalty ranges 103–916 lines. Onsets < 300 carry 32 % of the total penalty, so **early-onset detection is worth more than its share**.
- The "lines 0–102 clean" prior breaks if: n_lines ≠ 1024 (the code hard-codes 103 — `tipguard_d3.py` REF_END, `tipbound_cusum.py` ref_end, exp01/exp03 configs; should be derived from n_lines); the tip is already degraded at engage; onset < 10 % (always possible on real instruments); or a 90° / partial rescan. Real-instrument claims must not rely on it.

## 6. Power
Paired SD of the per-scan latency difference vs baseline ≈ 241–256 lines. **Minimum detectable mean-latency difference (80 % power, α = 0.05): ≈ 62–66 lines on train CV (n = 120); ≈ 107–114 lines on val (n = 40).**

## 7. Findings needing action
- **D3 leaderboard τ mismatch:** `experiments/exp03_tipbound/register_leaderboard.py:50` passes only per-line P to `cv_eval.evaluate`, which recomputes τ from training-fold **outer**-OOF scores (`src/evaluation/cv_eval.py:65-71`), not the nested τ the entry's notes claim.
  - D3 k3 under nested τ: FA 0/30, 71/9/40, mean 226.0, median 116.5.
  - Leaderboard (outer-OOF τ 0.15–0.27): FA 2/30, 77/15/28, mean 200.6.
  - Both beat the baseline (321.2) by more than the MDD.
- For trained methods, outer-OOF τ uses scores from models trained on the held-out fold: a mild indirect leak.
- TipGuardD3 runtime: 57–70 ms/line single-pass (about 20× the baseline). Its leaderboard ms/line is empty.

## Recommendations
1. Add an optional `calib_p_deg_by_fold` argument to `cv_eval.evaluate` so trained methods are scored with nested τ, and report both τ protocols for them.
2. Final submission τ: calibrate on **cross-fitted** (OOF) scores of the 40 train + val clean scans, never on in-sample scores of a model trained on them, and add a margin (e.g. allowed = 1 instead of 2, or τ above the max clean OOF peak). The cost is small; premature/FA risk drops.
3. Only claim differences larger than ~65 lines (train CV). Don't choose between methods on val (MDD ≈ 110).
4. Derive the reference length from n_lines (`floor(0.1·n) + 1`) instead of the constant 103.
5. Run LOCO and analytic-vs-real breakdowns for every trained candidate before adopting it.
