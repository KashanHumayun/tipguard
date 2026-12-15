# EXP22: full frozen pipeline (bagD + type classifier + E5 reconstruction), official train 5-fold CV

Train only; official val never read. Code: `run.py` (CV), `build_full.py` (final bundle + verification). Metrics: `results/metrics/exp22_integrate.json`, `exp22_build_full.json`, `exp22_surface_per_scan.csv` (git-ignored); leaderboard entry `exp22_tipguard_full`.

Setup: p_deg = frozen bagD (k 1, clip 5, s0 10), unchanged. Class = exp05 LR_aug trained per fold on the other 4 folds' degraded scans, applied at the bagD trigger line (as exp11, which used exp09 triggers). Radius/surface = exp06 E5 (per-fold model) scored with the official `radius_rmse` / `surface_rmse`.

## Detection (reproduced, asserted in run.py)
Mean latency 162.0 (median 50.5), false alarms 2/30, valid/premature/missed 90/13/17. Delta vs official baseline -159.3 [-201.6, -120.9].

## Type classification
Macro-F1 **0.519** (bootstrap 95 % CI [0.442, 0.588], 2000 resamples, seed 20261215). F1 clean/blunt/fract/double/debris = 0.747/0.576/0.308/0.333/0.633. 4-way accuracy on the 103 triggered degraded scans 0.515.
Confusion (rows true 0..4, cols predicted): [28,0,0,2,0] [2,17,7,1,3] [2,7,8,8,5] [12,2,4,9,3] [1,3,3,4,19].
EXP11 (exp09 triggers) gave 0.459; bagD triggers 103 of 120 degraded scans (exp09: 99), which is the difference. The CIs overlap.

## Radius and surface (E5, per-fold models)
- Radius RMSE (official definition, rows >= onset, classes 1-2, n = 60): mean 8.40, median 5.96 nm (blunting 6.66, fracture 10.15). Official baseline 11.17 / 9.25. Paired difference -2.77 nm [-4.40, -1.22]; better on 35/60.
- Surface RMSE (official definition, 105 degraded analytic scans with verified truth): mean 2.92, median 1.85 nm. Official baseline 3.22 / 2.15. Paired -0.30 nm [-0.52, -0.10]; better on 62/105. By class (ours vs baseline): blunting 1.83 vs 1.99, fracture 2.71 vs 3.52, double 2.96 vs 2.87, debris 4.30 vs 4.65.
These equal the exp06 numbers, as expected: E5 does not depend on the detector.

## Final bundle (build_full.py -> data/processed/final/tipguard_full.pkl)
bagD file untouched (bytes compared before/after). Classifier = LR_aug on all 150 train scans (identical to exp05's saved all-train model, max abs coefficient difference 0). E5 = HGB regressor on the 60 class 1-2 train scans. `tau_internal` = 0.707608 (official calibrate_threshold on the 30 train clean peaks); it only defines the change line used by the type descriptors.
Verified on scans 010, 038, 005, 032: online p_deg vs offline <= 1.1e-16, full detector vs bagD-only detector p_deg exactly equal; official `audit_causality` passes (cuts 300/600; also with the classifier run every 50 lines, cuts 150/300/600/899); streaming bounds equal the exp03 cache exactly on 010, 005, 032 (038 has no finite certificate lines, comparison undefined); streaming descriptors vs offline <= 2e-6.
Timing on this machine while another heavy job was running (so pessimistic; bagD alone was 9.4 ms/line in exp21): 15.6 to 35.2 ms/line for step() (mean 28.2), finalize 0.08 to 0.98 s.

## Caveats
- The CV uses the offline cached p_deg path; the deployed class decision uses a fixed `tau_internal` for the change line, whereas CV used the fold tau (0.7047 / 0.7076, nearly the same). The full online CV of the classifier was not run (cost).
- The leaderboard entry is registered with trained=True and calibration peaks equal to the plain training-fold clean peaks (valid because bagD never saw official data; only the classifier uses official labels). Its tau protocol column reads "nested" for that reason.
- Class probabilities are meaningful only at the last line (the only line the scorer reads); earlier lines carry placeholders.
- Radius and surface are scored on train-only truth (analytic scenes for surface). The validation truth archives are not present in this tree, so exp23 will report radius/surface only if they exist.
