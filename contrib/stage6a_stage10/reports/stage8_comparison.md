# Stage 8 comparison (validation scans; post-validation ablations)

**Protocol A** = Stage 6 thresholds (5 clean calibration scans), identical to Stage 7: validation is independent of the thresholds.
**Protocol B** = official pooled calibration (30 train + 10 val clean scans): the 10 val clean scans are inside the calibration set, so val FAR is in-sample. Latency uses only degraded val scans, which never entered the calibration.

### Protocol A: Stage 6 thresholds (post-validation ablations; the baseline, 5B and 6A rows reproduce Stage 7 exactly)

| Detector | τ | FAR (k/10) [Wilson 95 %] | Mean | Median | Δ mean vs baseline | valid / premature / missed | exact onset | macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Official baseline | 0.4865 | 10 % (1/10) [2, 40] | 278.3 | 176.5 | +0.0 % | 17 / 1 / 22 | 0 | 0.250 |
| Geometric rule alone | 4.941e-324 | 0 % (0/10) [0, 28] | 289.2 | 245.0 | -3.9 % | 12 / 0 / 28 | 12 | 0.083 |
| Baseline + geometric | 0.4865 | 10 % (1/10) [2, 40] | 191.1 | 109.5 | +31.4 % | 25 / 1 / 14 | 12 | 0.249 |
| Fixed 60/40 fusion | 0.2922 | 10 % (1/10) [2, 40] | 241.6 | 167.5 | +13.2 % | 24 / 2 / 14 | 0 | 0.381 |
| Fixed 60/40 + geometric | 0.2922 | 10 % (1/10) [2, 40] | 161.4 | 100.5 | +42.0 % | 30 / 2 / 8 | 12 | 0.455 |
| BO fusion (5B) | 0.2511 | 10 % (1/10) [2, 40] | 233.7 | 162.5 | +16.0 % | 24 / 3 / 13 | 0 | 0.361 |
| BO fusion + geometric (6A) | 0.2511 | 10 % (1/10) [2, 40] | 157.5 | 106.0 | +43.4 % | 30 / 3 / 7 | 11 | 0.456 |

### Protocol B: official pooled calibration (40 clean scans)

| Detector | τ | FAR (k/10) [Wilson 95 %] | Mean | Median | Δ mean vs baseline | valid / premature / missed | exact onset | macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Official baseline | 0.5 | 10 % (1/10) [2, 40] | 283.2 | 184.0 | +0.0 % | 16 / 1 / 23 | 0 | 0.251 |
| Geometric rule alone | 4.941e-324 | 0 % (0/10) [0, 28] | 289.2 | 245.0 | -2.1 % | 12 / 0 / 28 | 12 | 0.083 |
| Baseline + geometric | 0.5 | 10 % (1/10) [2, 40] | 191.4 | 109.5 | +32.4 % | 25 / 1 / 14 | 12 | 0.249 |
| Fixed 60/40 fusion | 0.2922 | 10 % (1/10) [2, 40] | 241.6 | 167.5 | +14.7 % | 24 / 2 / 14 | 0 | 0.381 |
| Fixed 60/40 + geometric | 0.2922 | 10 % (1/10) [2, 40] | 161.4 | 100.5 | +43.0 % | 30 / 2 / 8 | 12 | 0.455 |
| BO fusion (5B) | 0.2511 | 10 % (1/10) [2, 40] | 233.7 | 162.5 | +17.5 % | 24 / 3 / 13 | 0 | 0.361 |
| BO fusion + geometric (6A) | 0.2511 | 10 % (1/10) [2, 40] | 157.5 | 106.0 | +44.4 % | 30 / 3 / 7 | 11 | 0.456 |

### Per class, protocol A: mean / median latency (valid/premature/missed; exact onset)

| Detector | gradual blunting | abrupt fracture | double tip | debris pickup |
|---|---|---|---|---|
| Official baseline | 233 / 139 (7/0/3; 0) | 236 / 168 (4/1/5; 0) | 414 / 448 (0/0/10; 0) | 230 / 132 (6/0/4; 0) |
| Geometric rule alone | 415 / 384 (0/0/10; 0) | 237 / 197 (3/0/7; 3) | 264 / 136 (5/0/5; 5) | 240 / 210 (4/0/6; 4) |
| Baseline + geometric | 233 / 139 (7/0/3; 0) | 135 / 134 (5/1/4; 3) | 264 / 136 (5/0/5; 5) | 132 / 72 (8/0/2; 4) |
| Fixed 60/40 fusion | 206 / 151 (8/0/2; 0) | 255 / 155 (5/1/4; 0) | 349 / 354 (2/1/7; 0) | 156 / 99 (9/0/1; 0) |
| Fixed 60/40 + geometric | 206 / 151 (8/0/2; 0) | 143 / 122 (6/1/3; 3) | 210 / 43 (6/1/3; 5) | 87 / 61 (10/0/0; 4) |
| BO fusion (5B) | 198 / 140 (9/0/1; 0) | 249 / 154 (5/1/4; 0) | 358 / 354 (1/2/7; 0) | 130 / 94 (9/0/1; 0) |
| BO fusion + geometric (6A) | 198 / 140 (9/0/1; 0) | 139 / 116 (6/1/3; 3) | 220 / 92 (5/2/3; 4) | 73 / 56 (10/0/0; 4) |

F1 by class, protocol A (clean, gradual blunting, abrupt fracture, double tip, debris pickup)

- Official baseline: [0.44, 0.46, 0.18, 0.0, 0.17]
- Geometric rule alone: [0.42, 0.0, 0.0, 0.0, 0.0]
- Baseline + geometric: [0.55, 0.35, 0.18, 0.0, 0.17]
- Fixed 60/40 fusion: [0.55, 0.47, 0.17, 0.22, 0.5]
- Fixed 60/40 + geometric: [0.67, 0.42, 0.29, 0.4, 0.5]
- BO fusion (5B): [0.56, 0.42, 0.15, 0.22, 0.44]
- BO fusion + geometric (6A): [0.69, 0.38, 0.29, 0.48, 0.44]

### Per class, protocol B: mean / median latency (valid/premature/missed; exact onset)

| Detector | gradual blunting | abrupt fracture | double tip | debris pickup |
|---|---|---|---|---|
| Official baseline | 234 / 144 (7/0/3; 0) | 255 / 197 (3/1/6; 0) | 414 / 448 (0/0/10; 0) | 230 / 132 (6/0/4; 0) |
| Geometric rule alone | 415 / 384 (0/0/10; 0) | 237 / 197 (3/0/7; 3) | 264 / 136 (5/0/5; 5) | 240 / 210 (4/0/6; 4) |
| Baseline + geometric | 234 / 144 (7/0/3; 0) | 135 / 134 (5/1/4; 3) | 264 / 136 (5/0/5; 5) | 132 / 72 (8/0/2; 4) |
| Fixed 60/40 fusion | 206 / 151 (8/0/2; 0) | 255 / 155 (5/1/4; 0) | 349 / 354 (2/1/7; 0) | 156 / 99 (9/0/1; 0) |
| Fixed 60/40 + geometric | 206 / 151 (8/0/2; 0) | 143 / 122 (6/1/3; 3) | 210 / 43 (6/1/3; 5) | 87 / 61 (10/0/0; 4) |
| BO fusion (5B) | 198 / 140 (9/0/1; 0) | 249 / 154 (5/1/4; 0) | 358 / 354 (1/2/7; 0) | 130 / 94 (9/0/1; 0) |
| BO fusion + geometric (6A) | 198 / 140 (9/0/1; 0) | 139 / 116 (6/1/3; 3) | 220 / 92 (5/2/3; 4) | 73 / 56 (10/0/0; 4) |

F1 by class, protocol B (clean, gradual blunting, abrupt fracture, double tip, debris pickup)

- Official baseline: [0.43, 0.48, 0.18, 0.0, 0.17]
- Geometric rule alone: [0.42, 0.0, 0.0, 0.0, 0.0]
- Baseline + geometric: [0.55, 0.35, 0.18, 0.0, 0.17]
- Fixed 60/40 fusion: [0.55, 0.47, 0.17, 0.22, 0.5]
- Fixed 60/40 + geometric: [0.67, 0.42, 0.29, 0.4, 0.5]
- BO fusion (5B): [0.56, 0.42, 0.15, 0.22, 0.44]
- BO fusion + geometric (6A): [0.69, 0.38, 0.29, 0.48, 0.44]

### Factorial table: mean latency (lines)

| Base detector | protocol | no geometric rule | + geometric rule |
|---|---|---|---|
| none (NullDetector: all missed) | A | 429.2 | 289.2 |
| official baseline | A | 278.3 | 191.1 |
| fixed 60/40 fusion | A | 241.6 | 161.4 |
| BO fusion (5B / 6A) | A | 233.7 | 157.5 |
| none (NullDetector: all missed) | B | 429.2 | 289.2 |
| official baseline | B | 283.2 | 191.4 |
| fixed 60/40 fusion | B | 241.6 | 161.4 |
| BO fusion (5B / 6A) | B | 233.7 | 157.5 |

### Contributions to the 6A improvement over the official baseline (lines of mean latency; positive = faster; 95 % scan-level bootstrap)

Shapley-style split (averaging the two orders of each factor), so the three parts add to the total exactly.

| Component | protocol A | protocol B |
|---|---|---|
| **Total (baseline − 6A)** | +120.8 [+54.9, +194.9] | +125.7 [+59.5, +199.8] |
| Geometric (physics) rule | +81.8 [+32.5, +144.4] | +84.0 [+34.6, +146.8] |
| Fusion of frozen components (fixed 60/40, no BO) | +33.2 [-9.7, +79.1] | +35.8 [-6.8, +81.5] |
| Bayesian-optimised weights (BO vs fixed 60/40) | +5.9 [-2.1, +13.0] | +5.9 [-2.1, +13.0] |

Marginal effects (not averaged):

| Effect | protocol A | protocol B |
|---|---|---|
| G alone vs NullDetector | +140.0 [+66.8, +228.1] | +140.0 [+66.8, +228.1] |
| +G on baseline | +87.2 [+35.2, +151.4] | +91.8 [+39.0, +156.1] |
| +G on fixed 60/40 | +80.1 [+31.0, +143.3] | +80.1 [+31.0, +143.3] |
| +G on BO fusion | +76.2 [+28.4, +138.7] | +76.2 [+28.4, +138.7] |
| fixed 60/40 vs baseline (no G) | +36.8 [-11.5, +87.4] | +41.6 [-6.1, +91.3] |
| fixed 60/40 vs baseline (with G) | +29.6 [-11.5, +73.5] | +29.9 [-11.1, +73.8] |
| BO vs fixed 60/40 (no G) | +7.8 [-1.0, +16.9] | +7.8 [-1.0, +16.9] |
| BO vs fixed 60/40 (with G) | +4.0 [-4.1, +10.5] | +4.0 [-4.1, +10.5] |

Paired differences (negative = first is faster):

| Pair | protocol A | protocol B |
|---|---|---|
| 6A − 5B | -76.2 [-138.7, -28.4]; 11 faster / 0 slower | -76.2 [-138.7, -28.4]; 11 faster / 0 slower |
| 6A − fixed 60/40+G | -4.0 [-10.5, +4.1]; 18 faster / 1 slower | -4.0 [-10.5, +4.1]; 18 faster / 1 slower |
| 6A − baseline+G | -33.6 [-81.1, +9.6]; 13 faster / 9 slower | -33.9 [-81.3, +9.3]; 13 faster / 9 slower |
| 5B − baseline | -44.6 [-96.5, +3.5]; 15 faster / 10 slower | -49.5 [-100.7, -1.7]; 16 faster / 9 slower |

### Clean val scans that alarmed

- Official baseline: A ['scan_val_005']; B ['scan_val_005']
- Geometric rule alone: A none; B none
- Baseline + geometric: A ['scan_val_005']; B ['scan_val_005']
- Fixed 60/40 fusion: A ['scan_val_005']; B ['scan_val_005']
- Fixed 60/40 + geometric: A ['scan_val_005']; B ['scan_val_005']
- BO fusion (5B): A ['scan_val_005']; B ['scan_val_005']
- BO fusion + geometric (6A): A ['scan_val_005']; B ['scan_val_005']
