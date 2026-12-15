# R13: competition-aligned evidence learning (A9): NO-GO

Code: `r13_survival.py`, `r13_report.py`, `tests/test_r13_survival.py` (14 unit tests passing; all committed before results). Results: `results/metrics/exp22_r13.json`, `exp22_r13_report.json`; logs `exp22_r13.log`, `exp22_r13_report.log`.

**Setup**
- Identical causal network for both arms: Linear 83 → 64, GELU, GRU 64, Linear 64 → 1; 30,401 parameters.
- Identical data: 3,820 permitted pool scans, same preprocessing and hold-out split; seeds 0–2.
- Identical limits: 60 epochs maximum, patience 8.
- Epochs used: standard 28/35/38; aligned 13/23/39. Final dual λ 4.1/4.5/6.0.
- Selection set: synthD (fresh, 500 scans). Official deterministic evaluator only.

## Gate (synthD, official 5 % calibration)

| | mean (valid/prem/miss) | Δ vs bagD [95 % CI] | strict | obsDev healthy alarms |
|---|---|---|---|---|
| bagD | 166.7 (305/8/87) | — | 207.8 | 16 |
| standard (BCE + CUSUM) | 180.9 (319/5/76) | +14.1 [1.9, 26.4] | 283.3 | 13 |
| aligned (E[L] + λ·P_FA, cumulative hazard) | 211.4 (267/17/116) | +44.6 [26.7, 63.2] | 526.8 (all missed) | 21 |

- **Both arms fail.** Aligned vs standard: +30.5 [16.2, 45.7]. The new loss is worse than standard training.
- synthB (secondary): standard 143.6 (−6.4 [−20.8, 8.3] vs bagD's 150.0); aligned 212.3.
- **Dev-set sampling note:** bagD itself scores 150.0 on synthB and 166.7 on synthD, two 500-scan draws from the same generator. Differences under about 15 lines between dev sets are within sampling variation.

## Requested checks
1. **Exactness vs the official scorer:** unit-tested. The deterministic limit equals `metrics.latency` to 1e-6, and the expected penalty matches Monte Carlo of the official scorer.
2. **Stability over 1,024 lines:** unit-tested (log-space survival; finite loss and gradients for logits up to ±80).
3. **Scan-level false-alarm term:** P_FA = 1 − Π(1 − h) per clean scan, matched by Monte Carlo. The trained models met the 5 % target on average: stochastic clean P_FA on synthD = 0.0505.
4. **Transfer to deterministic first crossing:**
   - Per-scan Spearman between the surrogate E[L] and the official deterministic latency = 0.90, so the surrogate ranks scans consistently.
   - Deterministic mean (211.4) is lower than the surrogate's expectation (270.1).
   - **But the better surrogate did not produce better deterministic performance than standard training.**
5. **Isolation:** same parameter count (checked), data, split, seeds and limits. The effects are separated in the full 2 × 2 below.
6. **Trade-offs vs bagD (5 % τ):**

| | recovered missed | new missed | recovered premature | new premature | delay change, events valid in both |
|---|---|---|---|---|---|
| standard | 27 | 16 | 4 | 1 | +19.0 lines (median 33 → 57.5) |
| aligned | 13 | 48 | 4 | 13 | +6.4 (median 29 → 31) |

- Aligned vs standard: aligned detects shared events 13.9 lines faster, but has 50 new misses and 13 new premature alarms.
- At strict τ, aligned misses everything (see saturation).
- **Mean delay by class (bagD / standard / aligned):**
  - blunting 124.5 / 143.8 / 168.9;
  - fracture 152.2 / 177.1 / 226.1;
  - double tip 333.3 / 307.2 / 347.3;
  - debris 57.0 / 95.3 / 103.1.
- The standard GRU is the only model better than bagD on double tips (−26), but it is worse elsewhere.

## Diagnostics
- **Constant hazard giving 5 % FA:** 5.01e-5 per line over 1,024 lines, or 5.57e-5 over the 921 active lines (h = 0 before line 103).
- **Clean-scan cumulative hazard Λ = −log S** is extremely heavy-tailed:

| line | median Λ | 95th pct | max |
|---|---|---|---|
| 500 | 0.00025 | 0.00044 | 10.3 |
| 900 | 0.0005 | 2.70 | 108 |
| 1023 | 0.00058 | 16.4 | 508 |

  - The mean hazard per active line is 9.4e-3, dominated by a few clean scans with exploding hazard. Most clean scans sit far below the constant-hazard budget.
- **False-alarm timing:**
  - deterministic clean-FA lines: bagD 370–967, standard 705–910, aligned 503–935;
  - the stochastic clean alarm time has median line 798 (q10 435, q90 955).
  - Alarms concentrate late, consistent with no-reset accumulation.
- **Onset strata (mean delay):**

| onset | bagD | standard | aligned |
|---|---|---|---|
| early (103–399) | 214.8 | 232.2 | 277.7 |
| mid (400–699) | 173.3 | 184.5 | 221.3 (10 premature) |
| late (700–1023) | 84.2 | 97.1 | 96.2 |

- **Full 2 × 2 (training loss × deployment rule), synthD:**

| | CUSUM rule | cumulative-hazard rule |
|---|---|---|
| standard loss | **180.9**, strict 283.3, healthy 13 | 526.8 (degenerate: per-line probabilities are not hazards, so all scans saturate) |
| aligned loss | 262.9, strict 329.9, healthy 6 | 211.4, strict 526.8, healthy 21 |

  - Loss effect under CUSUM: +82 (aligned worse).
  - Rule effect for the aligned loss: cumulative hazard better by 52, as designed.
- **Saturation:**
  - 281 of 500 synthD scans reach p = 1.0 exactly in float64, including 4 clean scans; τ = 1 − 1.3e-7.
  - Re-evaluating on Λ (same order, no saturation) gives identical 5 % results. **The 5 % result is not a saturation artefact.**
  - The strict collapse (τ = 1.0000000000000002) reflects real outliers: clean scans with Λ up to 508. It is not only float ties.

## Mechanism and verdict
- **The scan-level constraint 1 − e^{−Λ} saturates.** Once a clean scan is "lost" (Λ ≫ 1), its gradient e^{−Λ} vanishes. The optimiser then satisfies the 5 % average by sacrificing a few clean scans completely while pushing hazards up elsewhere. The result is a heavy-tailed hazard, more premature alarms, and a collapse at the strict threshold.
- **The objective is correct but poorly conditioned** for a deterministic max-peak evaluator, which is governed by the worst clean scans.
- **Within the time-box, no candidate.** bagD remains the detector; R14 used the standard objective by rule (A9).
- A tail-sensitive constraint (e.g. on Λ quantiles) is a possible future direction. It was not run here, per the no-retry policy.
