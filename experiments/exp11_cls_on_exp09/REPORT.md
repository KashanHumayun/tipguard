# EXP11 - exp05 type classifier on exp09 triggers
Train only (150 scans), shared folds, val never read. Classifier trained per fold on the other 4 folds' degraded scans (lags 0/25/50/100 after true onset, as in exp05), applied at the exp09 trigger line; untriggered -> class 0. Detector p_deg from exp09_synth_hgb; trained=False (detector never saw official data; classifier does not affect tau). Bootstrap over scans, 2000 resamples, seed 20261215. Code: run.py; output results/metrics/exp11_cls_on_exp09.json, leaderboard entries exp11_exp09+LR / +HGB.

| Variant | Macro-F1 (95% CI) | F1 clean/blunt/fract/double/debris | 4-way acc on 99 triggered degraded |
|---|---|---|---|
| exp09 + LR_aug | **0.459** (0.385-0.527) | 0.709/0.500/0.226/0.235/0.623 | 0.455 |
| exp09 + HGB_aug | 0.396 (0.323-0.465) | 0.709/0.327/0.308/0.154/0.484 | 0.364 |
Reference: official baseline 0.289; exp05 + baseline detections 0.322-0.335; exp05 perfect-detection bound 0.555-0.617.

Confusion matrices (rows true 0..4, cols predicted 0..4)
LR: [28,0,1,1,0] [3,14,7,2,4] [2,9,6,8,5] [16,0,5,6,3] [0,3,4,4,19]
HGB: [28,0,1,1,0] [3,9,7,3,8] [2,9,8,7,4] [16,1,4,4,5] [0,6,2,7,15]

Findings: exp09 triggers 99/120 degraded scans (vs 63 for baseline), lifting LR macro-F1 to 0.459, roughly 0.17 above baseline (CIs do not overlap 0.289's point only marginally: lower bound 0.385) and ~0.10-0.16 below the oracle bound. HGB, best with baseline triggers in exp05, is worse here (0.396); the ranking of classifiers is not stable and the CI overlap means LR vs HGB is not resolved. Double tip is the weak class: 16/30 are missed (class 0 predicted) by the detector and only 6 are typed correctly; fracture is also poorly typed (6/30). Clean F1 is identical across variants as it depends only on the detector.
