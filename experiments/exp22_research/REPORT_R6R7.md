# R6 × R7 factorial single-model pilot (A8): gate not met, no scale-up

Code: `r6r7_factorial.py`. Results: `results/metrics/exp22_r6r7_factorial.json`, log `results/logs/exp22_r6r7_factorial.log`.

**Setup**
- One HGB per cell, with bagD member hyperparameters and the member-0 training recipe. Training lines are matched: 2.73M vs 2.71M.
- DNA-like data: R7 level E on new surfaces (dnaTrain 160 scans / dnaDev 80, seed 2026121691).
- Each cell uses its own CUSUM (k = 1, h = 10) and its own 5 % τ from the evaluated set's clean scans.

| cell | dnaDev mean (1 / 5 nm/px) | valid/prem/miss, clean FA | synthB mean (valid/prem/miss), FA |
|---|---|---|---|
| ref (41 features, existing data) | 402.5 (337.1 / 468.0) | 11/2/47, 1 | 141.6 (314/16/70), 5 |
| R6 features | 370.3 (272.6 / 468.0) | 15/1/44, 1 | 142.7 (318/16/66), 5 |
| R7 DNA-like data | 351.3 (234.6 / 468.0) | 18/1/41, 1 | 151.9 (307/13/80), 5 |
| R6 + R7 | 344.0 (251.8 / 436.3) | 20/1/39, 1 | 146.3 (312/12/76), 5 |

**2 × 2 effects** (paired scan bootstrap, 95 % CI; negative = faster):

| effect | dnaDev | synthB |
|---|---|---|
| feature (R6) | −19.8 [−37.4, −3.7] | −2.2 [−10.1, 5.3] |
| training distribution (R7) | −38.8 [−68.8, −10.4] | **+6.9 [0.7, 12.9]** |
| interaction | +25.0 [−11.7, 64.3] (sub-additive) | −6.7 [−14.9, 1.6] |

**A8 gate**
- Combined vs ref: −58.5 lines (needed ≥ 20). Met.
- Combined vs the best single cell (R7): −7.3 (needed ≥ 10). **Not met.**
- synthB change of the combined cell: +4.7 (needed ≤ +5). Met.
- **No scale-up to 9-member retraining.**

## Interpretation
- **Both interventions help on DNA-like scenes, but mostly through the same information.** The positive interaction means the two are largely redundant rather than complementary: the feature effect is −32 alone, but only −7 on top of DNA data.
- **DNA-like training data costs about 7–10 lines on the analytic development set** (R7 alone +10.3 [2.3, 18.3]). This is a real distribution trade-off.
- **At 5 nm/px every cell except the combined one misses all DNA events** (468 = all missed; combined 436). This is consistent with the R7 observability finding: most of these events are physically unobservable.
- **Official-population relevance is small.** Only 2 missed 1 nm/px afMLevel DNA scans (1,384 penalty lines) are within reach.
- Statement for the write-up: emulated-DNA results are synthetic; no real-instrument claim.
