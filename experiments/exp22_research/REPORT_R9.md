# R9: stratified false-alarm calibration of frozen bagD (A7, A7.1): NO-GO

Code: `generate_synthCal.py`, `r9_eval.py` (committed before results, d44d2ee). Output: `results/metrics/exp22_r9.json`, `results/logs/exp22_r9.log`.

**Data roles**
- Fit: synthCal (600 new clean analytic scans, 12 pitch × category cells × 50, seed 2026121670).
- Development and selection: synthB plus obsTrain healthy scans.
- Not read: official train, obsTest, synthC, val.

## Results on synthB (τ = official 5 % calibration on synthB clean peaks)

| variant (best λ on synthB) | mean | strict | valid/prem/miss | obsTrain healthy alarms | Δ mean vs bagD [95 % CI] | recovered prem. | new prem. | new misses | added delay (both valid) |
|---|---|---|---|---|---|---|---|---|---|
| bagD | 149.97 | 191.71 | 311/9/80 | 5/240 | — | — | — | — | — |
| V1 global | 149.97 | 191.71 | identical | 5 | 0 (sanity check: monotone transform = bagD) | 0 | 0 | 0 | 0 |
| V2 resolution | 155.96 | 194.28 | 305/7/88 | 12 | +6.0 [−2.2, 14.4] | 4 | 4 | 12 | +3.1 |
| V3 category | 225.85 | 225.85 | 264/0/136 | 9 | +75.9 [60.2, 92.4] | 4 | 0 | 51 | +57.2 |
| V4 hierarchical (λ = 10) | 149.61 | 189.00 | 307/3/90 | 12 | −0.4 [−12.1, 10.4] | 4 | 1 | 15 | +1.7 |
| V5 evidence normalisation (λ = 20) | **136.40** | 184.84 | 318/6/76 | **49** | **−13.6 [−24.7, −3.8]** | 3 | 2 | 8 | −3.0 |

Full λ grids are in the log:
- V4 λ = 50 has the best strict score (167.5) but mean 151.0.
- V5 λ = 0–20 gives 136–139, with 49–55 healthy alarms on obsTrain.

**Go rule (A7):** ≥ 10 lines better, strict not worse, obsTrain healthy alarms not worse.
- V5 meets the first two criteria and fails the third by a factor of 10 (49 vs 5 alarms; S0 5/60, S1 10/60, S2 19/60, S3 15/60).
- **No finalist.** bagD stays.

## Why it fails

1. **The premature budget is small.**
   - bagD has only 9 premature alarms on synthB. Removing them all is worth about 10–13 lines.
   - Any stratified threshold that removes them also raises the threshold in high-clean-peak strata (1 nm/px bacteria, fibres, pores), which creates misses.
   - Example: V4 λ = 10 recovers 4 premature alarms and creates 15 new misses.
   - This agrees with M4/M5: the premature share is roughly 2–3 lines from general excess, not a large reservoir.
2. **Quantiles are too uncertain with 50 clean scans per cell.**
   - At the 5 % level a cell has about 2.5 exceedances.
   - 9 of 12 cells have bootstrap 95th-percentile CI half-widths above 0.05 in p. Example: 5 nm linear fibres, 0.14–0.57.
   - Gratings never produce a positive CUSUM (peak = 0 in all 100 scans), so their CDF is degenerate. This is why the category-only variant collapses.
3. **Normalisation gains on synthB but breaks under domain shift.**
   - V5 rescales evidence by stratum. On obsTrain (density-masked analytic scenes, a shift from synthCal) the rescaling inflates evidence on healthy scans.
   - This is exactly the failure the healthy-alarm gate was set up to catch.
   - **What we can say:** the −13.6-line gain is real on in-distribution synthetic data.
   - **What we cannot say:** that it is safe.

**Exposure-matched expected premature** (M5, from synthCal clean trajectories of the same stratum):
- bagD: 15.6 expected vs 9 observed. synthCal clean scans alarm more often at synthB's τ, because synthCal is category-balanced and over-represents noisy 1 nm/px cells.
- V4: 7.1 expected.
- V5: 14.6 expected.

## Statement for the write-up

- Stratified calibration by public metadata (resolution, category) did not improve the frozen detector under our pre-registered safety gate.
- Per-category evidence normalisation improved development latency by 13.6 lines, but raised healthy-tip false alarms tenfold under a moderate domain shift, so it was rejected.
- This is a negative result, reported as such.
