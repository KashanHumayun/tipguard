# R1: physical detection limits (EXP22, `experiments/exp22_research/r1_limits.py`)

Outputs: `results/metrics/exp22_r1_per_scan.csv`, `exp22_r1_summary.json`, `exp22_r1_whiteness.csv`.
Sets: synthB (400 degraded scans) and official TRAIN analytic degraded scans (105 of 120; the 15 afMLevel/SimuScan scans cannot be regenerated and appear as N/A rows). synthC was not touched.

## Observation model and what each tier knows
Official twin: `obs_c(y,x) = parachute(ideal_y)(x) + background(y,x) + offset_c(y) + sigma_s*eps`, c = trace/retrace. Drift, tilt, bow and parachute are **deterministic** given the confounders (not random per line). Random parts: one 1/f offset per line and channel (constant along x) and iid sensor noise sigma_s (0.02-0.15 nm).
- **T0** (privileged floor): `first_observable_line - onset` (max |D| > 0.3 nm); unobservable scans are excluded from the mean (T0all counts them as missed).
- **T1** ("optimal under the stated observation model with privileged surface/tip knowledge"; not a limit). Knows surface, actual tip schedule, nominal tip, confounders, line rate, sigma_s; not the noise. Per line: exact Gaussian LLR on trace+retrace (independent noise), line offset projected out (flat-prior nuisance), `llr=(|P(obs-N)|^2-|P(obs-G)|^2)/(2 sigma^2)`; Page CUSUM from line 0, no k, no clip, p=S/(S+10). Calibration on matched healthy twins (A1): tau(5%) = official `calibrate_threshold` of the twin peaks, strict = next float above max.
- **T1b** (supplementary, added because T1 has a structural flaw, see caveats): same, but the alternative is the tip at the line of largest |D| held for the whole scan, so it does not know the onset.
- **T2**: bagD frozen (k=1, clip 5). synthB tau from the 100 clean peaks (5% and strict); official train via `cv_eval._rows` with fold taus. Asserted: 162.0 mean, 90/13/17.

Whiteness check (3 scans per set, both channels, `exp22_r1_whiteness.csv`): residual (dataset obs - background - noise-free G) after line-mean projection has std/expected = 0.9987-1.0013, lag-1 correlation along x and y within +-0.003, KS p 0.06-0.94, and matches my replica of the noise to <= 1e-6 nm (float32 rounding). So the noise model is reproduced exactly and the residual is white with the stated sigma.

## Headline (mean latency in lines; valid/premature/missed)
| set | T0 (observable) | T1 5% | T1 strict | T1b 5% | T1b strict | T2 (bagD) 5% | T2 strict |
|---|---|---|---|---|---|---|---|
| synthB all (400) | 7.1 | 9.2 (397/0/3) | 9.3 | 30.9 (384/13/3) | 20.0 (397/0/3) | 150.0 (311/9/80) | 191.7 (288/1/111) |
| train analytic (105) | 6.0 | 14.8 (103/0/2) | 14.9 | 30.8 (101/2/2) | 27.9 (102/1/2) | 136.0 (83/9/13) | n/a |

Per class (T0 / T1 5% / T1b 5% / T2 5%), synthB: blunting 8.6 / 6.2 / 57.2 / 113.4; fracture 0.0 / 0.0 / 3.7 / 117.0; double tip 9.9 / 19.7 / 51.6 / 322.1; debris 9.9 / 11.0 / 11.0 / 47.4.
Train analytic: blunting 16.5 / 14.9 / 53.8 / 104.2; fracture 1.5 / 1.5 / 1.5 / 121.9; double tip 4.6 / 42.5 / 65.2 / 291.6; debris 0.0 / 0.0 / 0.0 / 24.4.
T1 can beat T0 because T0 requires |D| > 0.3 nm while the LLR integrates sub-threshold differences. T1/T1b detect all but 3 (synthB) or 2 (train) degraded scans, namely the unobservable ones (T0 N/A: 6 synthB, 3 train).
Sanity: T1 detects every observable event (394/394 synthB, 102/102 train) vs bagD 311 and 83; no event is detected by bagD only. T1b 383 vs 311 on synthB (bagD only: 3), 101 vs 83 on train (bagD only: 0).

## Headroom T2 - T1 at 5% (lines; contribution = group sum / set size, they add to the total)
| group | synthB n, mean gap, contrib | train n, mean gap, contrib |
|---|---|---|
| (i) double tips missed by bagD | 53, 465.7, 61.7 (T1 valid 51) | 10, 368.2, 35.1 (T1 valid 8) |
| (ii) other missed by bagD | 27, 373.1, 25.2 (T1 valid 26) | 3, 463.0, 13.2 (3) |
| (iii) delayed valid detections | 311, 57.3, 44.6 | 82, 63.7, 49.8 |
| (iv) bagD premature alarms | 9, 411.3, 9.3 (T1 valid 9, T1 premature 0) | 9, 272.1, 23.3 (9, 0) |
| rest (T2 valid and not later) | 0 | 1, -26.0, -0.2 |
| total | 140.7 | 121.2 |
With T1b the totals are 119.1 (synthB) and 105.2 (train); groups (i)-(iv) contribute 55.7/23.9/36.3/6.7 and 32.4/12.3/43.5/19.0. "Recoverable" here only means T1 detects validly where bagD does not or is late; it is not a promise a practical detector can reach it.

## R4 stopping rule (official train)
10 observable double tips are missed by bagD; 8 are regenerable (2 are afMLevel/SimuScan, N/A). T1 detects **8 of 8** validly with delay < 300 (delays 0-1; also at strict tau). Rule threshold (>= 6 of 10): met even counting the 2 N/A as failures. Onset-agnostic T1b: 7 of 8 (one premature), also >= 6. Caveat: T1 is onset-informed, and these scans are mostly large-D events (max |D| 2-50 nm; scan_train_021 has 0.66 nm and is the one T1b misses), so the verdict says the information is physically present in the observations, not that a practical detector can extract it.

## Caveats
- T1 "actual" has G == N exactly before onset, so llr is exactly 0 and premature alarms/false alarms are impossible by construction. The calibration is therefore almost non-binding (twin peaks are 0 for >= 95% of scans; train tau(5%) is the smallest positive double, 5e-324, synthB 0.032). Read T1 as a privileged near-floor (T1 ~ T0 plus a few lines), not as a calibrated detector. T1b is the fairer reference: its twin peaks are non-zero, tau(5%) 0.040 (synthB) and 0.103 (train).
- T1b's alternative uses the true peak-damage tip (still privileged knowledge of class and magnitude) and a flat-prior offset nuisance; the 1/f offset correlation across lines is not exploited.
- Twin peaks use one twin per degraded scan (400/105), not the clean scans, per A1. Train T1 taus come from the 105 analytic twins only. bagD's train outcomes use per-fold taus from the 30 clean train scans (official protocol), so T1 and T2 thresholds are calibrated differently.
- Train non-analytic degraded scans (15) are N/A for T1/T1b but included in the T2 official numbers (162.0); the T2 columns above restrict to the 105 analytic ones.
