# Stage 7 comparison: official validation (50 scans: 40 degraded, 10 clean), frozen Stage 6 thresholds

| Detector | τ | FAR (k/10) [Wilson 95 %] | Mean lat. | Median lat. | Δ mean vs baseline | Δ median vs baseline | valid / premature / missed | exact onset | macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| Official baseline | 0.4865 | 10 % (1/10) [2, 40] | 278.3 | 176.5 | +0.0 % | +0.0 % | 17 / 1 / 22 | 0 | 0.250 |
| CUSUM | 0.7904 | 10 % (1/10) [2, 40] | 314.0 | 277.0 | -12.8 % | -56.9 % | 14 / 3 / 23 | 0 | 0.285 |
| GBDT A | 0.8813 | 10 % (1/10) [2, 40] | 240.9 | 176.5 | +13.4 % | +0.0 % | 20 / 2 / 18 | 0 | 0.289 |
| GBDT B | 0.833 | 0 % (0/10) [0, 28] | 357.8 | 277.0 | -28.5 % | -56.9 % | 9 / 2 / 29 | 0 | 0.219 |
| Bayesian filter B | 0.9975 | 20 % (2/10) [6, 51] | 309.0 | 251.0 | -11.0 % | -42.2 % | 16 / 2 / 22 | 0 | 0.301 |
| Change-only GBDT | 0.8732 | 10 % (1/10) [2, 40] | 274.1 | 176.5 | +1.5 % | +0.0 % | 18 / 4 / 18 | 0 | 0.301 |
| BO fusion (Stage 5B) | 0.2511 | 10 % (1/10) [2, 40] | 233.7 | 162.5 | +16.0 % | +7.9 % | 24 / 3 / 13 | 0 | 0.361 |
| Physics-informed BO (Stage 6A) | 0.2511 | 10 % (1/10) [2, 40] | 157.5 | 106.0 | +43.4 % | +39.9 % | 30 / 3 / 7 | 11 | 0.456 |
| NullDetector (reference) | 4.941e-324 | 0 % (0/10) [0, 28] | 429.2 | 384.0 | -54.2 % | -117.6 % | 0 / 0 / 40 | 0 | 0.067 |

Δ = percentage latency reduction relative to the official baseline (positive = faster). FAR meets the 5 % target only at 0/10.

## Paired latency vs baseline (40 degraded scans; scan-level bootstrap, 10,000 resamples; negative = faster)

| Detector | mean diff [95 %] | faster / equal / slower |
|---|---|---|
| CUSUM | +35.7 [-8.3, +79.2] | 8 / 20 / 12 |
| GBDT A | -37.4 [-99.1, +20.3] | 14 / 18 / 8 |
| GBDT B | +79.5 [+13.2, +153.1] | 7 / 20 / 13 |
| Bayesian filter B | +30.7 [-19.2, +86.5] | 10 / 17 / 13 |
| Change-only GBDT | -4.2 [-54.2, +46.2] | 15 / 17 / 8 |
| BO fusion (Stage 5B) | -44.6 [-96.5, +3.5] | 15 / 15 / 10 |
| Physics-informed BO (Stage 6A) | -120.8 [-194.9, -54.9] | 24 / 8 / 8 |
| NullDetector (reference) | +150.9 [+80.8, +228.9] | 0 / 23 / 17 |
| 6A minus 5B | -76.2 [-138.7, -28.4] | 11 faster / 0 slower |

## Per class: mean / median penalised latency (valid / premature / missed; exact onset)

| Detector | gradual blunting | abrupt fracture | double tip | debris pickup |
|---|---|---|---|---|
| Official baseline | 233 / 139 (7/0/3; 0) | 236 / 168 (4/1/5; 0) | 414 / 448 (0/0/10; 0) | 230 / 132 (6/0/4; 0) |
| CUSUM | 308 / 202 (5/0/5; 0) | 264 / 232 (3/1/6; 0) | 414 / 448 (0/1/9; 0) | 271 / 275 (6/1/3; 0) |
| GBDT A | 235 / 126 (7/0/3; 0) | 273 / 197 (3/2/5; 0) | 305 / 291 (2/0/8; 0) | 150 / 94 (8/0/2; 0) |
| GBDT B | 348 / 208 (3/0/7; 0) | 333 / 221 (3/1/6; 0) | 366 / 354 (1/0/9; 0) | 384 / 313 (2/1/7; 0) |
| Bayesian filter B | 338 / 276 (4/0/6; 0) | 232 / 211 (6/0/4; 0) | 414 / 448 (0/1/9; 0) | 251 / 228 (6/1/3; 0) |
| Change-only GBDT | 267 / 149 (6/2/2; 0) | 237 / 146 (5/1/4; 0) | 364 / 354 (1/0/9; 0) | 228 / 187 (6/1/3; 0) |
| BO fusion (Stage 5B) | 198 / 140 (9/0/1; 0) | 249 / 154 (5/1/4; 0) | 358 / 354 (1/2/7; 0) | 130 / 94 (9/0/1; 0) |
| Physics-informed BO (Stage 6A) | 198 / 140 (9/0/1; 0) | 139 / 116 (6/1/3; 3) | 220 / 92 (5/2/3; 4) | 73 / 56 (10/0/0; 4) |
| NullDetector (reference) | 415 / 384 (0/0/10; 0) | 434 / 307 (0/0/10; 0) | 414 / 448 (0/0/10; 0) | 454 / 396 (0/0/10; 0) |

## F1 by class (clean, gradual blunting, abrupt fracture, double tip, debris pickup)

| Detector | clean | gradual blunting | abrupt fracture | double tip | debris pickup |
|---|---|---|---|---|---|
| Official baseline | 0.44 | 0.46 | 0.18 | 0.00 | 0.17 |
| CUSUM | 0.43 | 0.27 | 0.00 | 0.14 | 0.59 |
| GBDT A | 0.49 | 0.32 | 0.27 | 0.00 | 0.38 |
| GBDT B | 0.41 | 0.35 | 0.17 | 0.00 | 0.17 |
| Bayesian filter B | 0.40 | 0.17 | 0.46 | 0.00 | 0.48 |
| Change-only GBDT | 0.49 | 0.44 | 0.15 | 0.00 | 0.42 |
| BO fusion (Stage 5B) | 0.56 | 0.42 | 0.15 | 0.22 | 0.44 |
| Physics-informed BO (Stage 6A) | 0.69 | 0.38 | 0.29 | 0.48 | 0.44 |
| NullDetector (reference) | 0.33 | 0.00 | 0.00 | 0.00 | 0.00 |

## Per pitch: mean latency (valid/premature/missed); clean false alarms

| Detector | 1 nm/px | 5 nm/px |
|---|---|---|
| Official baseline | 259 (8/1/11); FA 1/5 | 298 (9/0/11); FA 0/5 |
| CUSUM | 343 (4/0/16); FA 0/5 | 285 (10/3/7); FA 1/5 |
| GBDT A | 285 (8/1/11); FA 1/5 | 197 (12/1/7); FA 0/5 |
| GBDT B | 303 (5/0/15); FA 0/5 | 412 (4/2/14); FA 0/5 |
| Bayesian filter B | 285 (9/2/9); FA 1/5 | 333 (7/0/13); FA 1/5 |
| Change-only GBDT | 281 (8/2/10); FA 1/5 | 267 (10/2/8); FA 0/5 |
| BO fusion (Stage 5B) | 231 (12/0/8); FA 1/5 | 237 (12/3/5); FA 0/5 |
| Physics-informed BO (Stage 6A) | 154 (16/0/4); FA 1/5 | 161 (14/3/3); FA 0/5 |
| NullDetector (reference) | 406 (0/0/20); FA 0/5 | 453 (0/0/20); FA 0/5 |

## Clean scans that alarmed

- Official baseline: scan_val_005
- CUSUM: scan_val_001
- GBDT A: scan_val_005
- GBDT B: none
- Bayesian filter B: scan_val_001, scan_val_005
- Change-only GBDT: scan_val_005
- BO fusion (Stage 5B): scan_val_005
- Physics-informed BO (Stage 6A): scan_val_005
- NullDetector (reference): none

## Confusion matrices (rows true, columns predicted; clean, blunting, fracture, double tip, debris)

- Official baseline: [[9, 1, 0, 0, 0], [3, 6, 0, 0, 1], [5, 4, 1, 0, 0], [10, 0, 0, 0, 0], [4, 5, 0, 0, 1]]
- CUSUM: [[9, 0, 0, 1, 0], [5, 2, 1, 1, 1], [6, 2, 0, 1, 1], [9, 0, 0, 1, 0], [3, 1, 1, 0, 5]]
- GBDT A: [[9, 0, 0, 1, 0], [3, 3, 2, 1, 1], [5, 2, 2, 0, 1], [8, 0, 1, 0, 1], [2, 4, 0, 1, 3]]
- GBDT B: [[10, 0, 0, 0, 0], [7, 3, 0, 0, 0], [6, 2, 1, 0, 1], [9, 0, 1, 0, 0], [7, 2, 0, 0, 1]]
- Bayesian filter B: [[8, 0, 0, 1, 1], [6, 1, 0, 1, 2], [4, 0, 3, 1, 2], [9, 0, 0, 0, 1], [3, 1, 0, 1, 5]]
- Change-only GBDT: [[9, 0, 0, 1, 0], [2, 4, 1, 1, 2], [4, 1, 1, 1, 3], [9, 0, 1, 0, 0], [3, 3, 0, 0, 4]]
- BO fusion (Stage 5B): [[9, 0, 0, 1, 0], [1, 4, 1, 2, 2], [4, 2, 1, 1, 2], [7, 0, 1, 2, 0], [1, 3, 0, 2, 4]]
- Physics-informed BO (Stage 6A): [[9, 0, 0, 1, 0], [1, 4, 1, 2, 2], [3, 2, 2, 1, 2], [3, 1, 1, 5, 0], [0, 4, 0, 2, 4]]
- NullDetector (reference): [[10, 0, 0, 0, 0], [10, 0, 0, 0, 0], [10, 0, 0, 0, 0], [10, 0, 0, 0, 0], [10, 0, 0, 0, 0]]

## Runtime (4 workers)

| Detector | wall s | s / scan |
|---|---|---|
| Official baseline | 64 | 4.5 |
| CUSUM | 80 | 5.9 |
| GBDT A | 81 | 5.9 |
| GBDT B | 81 | 6.0 |
| Bayesian filter B | 81 | 6.0 |
| Change-only GBDT | 81 | 6.0 |
| BO fusion (Stage 5B) | 84 | 6.2 |
| Physics-informed BO (Stage 6A) | 84 | 6.2 |
| NullDetector (reference) | 3 | 0.0 |
