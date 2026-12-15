# Empirical (official) FAR vs population FAR under the official threshold rule

The official `metrics.calibrate_threshold(peaks, 0.05)` lets k = floor(0.05·n) of the n calibration clean scans alarm. It sets τ just above the (k+1)-th largest clean peak.

On the calibration scans themselves, the empirical FAR is k/n ≤ 5 % by construction. This is the official "FAR ≤ 5 %" that the scorer reports.

For a new, unseen clean scan, assume exchangeable clean peaks with a continuous distribution (no ties). The new scan alarms exactly when its peak ranks among the top k+1 of the n+1 scans. So the expected population FAR is

  **E[FAR_population] = (k+1)/(n+1)**,

for any detector and any score distribution. It is a property of the rank-based rule, not of the model.

| Calibration set | n | k | (k+1)/(n+1) |
|---|---|---|---|
| Official submission (train + val clean) | 40 | 2 | **3/41 = 7.32 %** |
| Official-train CV fold (other folds' clean scans) | 24 | 1 | 2/25 = 8.0 % |
| synthB / synthD (100 clean) | 100 | 5 | 6/101 = 5.94 % |
| synthE (200 clean) | 200 | 10 | 11/201 = 5.47 % |
| synthF (400 clean, sealed) | 400 | 20 | 21/401 = 5.24 % |
| Strict (k = 0) | n | 0 | 1/(n+1) |

**Checks.**
- A Monte Carlo of the official function with 40 i.i.d. continuous clean scores (200,000 draws) gives 7.31 %.
- Our resampling study (`a12_calib_stability.py`; 1,000 draws of 40 clean scans per synth set; FAR measured on the held-out clean scans) measured 7.1–7.5 % for bagD, Fusion, w = 0.25 and maxqq alike. The 90th percentile is 13–15 %, because a single draw's held-out FAR is a random variable around 3/41.

**Consequences.**
- (1) An "official FAR ≤ 5 %" at n = 40 corresponds to about 7.3 % expected FAR on unseen clean scans.
- (2) The gap is the same for every detector, so it does not affect comparisons between detectors calibrated the same way.
- (3) Latency at the official operating point depends on which 40 clean scans are drawn. The SD across draws is 6–15 lines in our development sets, which is comparable to the differences between candidates.
- (4) Reports should state both numbers: the empirical calibration FAR (≤ 5 %, by construction) and the expected population FAR ((k+1)/(n+1)).
