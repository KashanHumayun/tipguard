# A10: bagD + GRU evidence fusion. Pre-registered single test on fresh synthE: PASSES (finalist)

Rule fixed before data existed (A10, da211a3): x = 0.5·x_bagD + 0.5·x_GRU (saved R13 standard nets, unchanged), then the unchanged CUSUM.
- Fresh data: synthE, 1,000 scans (800 degraded / 200 clean), seed 2026121710; obsE, 280 scans, seed 2026121711.
- Result files: `results/metrics/exp22_a10_fusion.json`, `results/logs/exp22_a10.log`.

| | bagD | fusion | paired Δ [95 % CI] |
|---|---|---|---|
| official 5 % calibration: mean | 163.8 (600/15/185), FA 10 | **144.9** (659/12/129), FA 10 | **−18.9 [−26.3, −11.5]** |
| strict τ: mean | 258.9 (495/0/305) | **233.4** (571/0/229) | **−25.5 [−32.3, −19.2]** |
| obsE healthy alarms (of 160) | 14 | 12 | |

**By class:**
- double tip 306.3 → **247.9**;
- fracture 152.3 → 142.2;
- debris 62.3 → 57.0;
- blunting 134.2 → 132.3.

**By pitch:** 1 nm/px 223.2 → 208.3; 5 nm/px 104.4 → 81.4.

**Trade-offs:**
- 63 bagD misses recovered vs 8 new misses;
- 7 premature alarms recovered vs 4 new;
- clean false alarms 10 vs 10 (6 shared).

**Gate (A9/A10):** ≥ 10 lines better with CI < 0 ✓; strict not worse ✓; healthy ≤ bagD + 3 ✓. **Finalist.**

**Next (A10):** one synthC evaluation (bagD + fusion) under the §2 margins, then official CV as a confirmatory check. synthC and official validation are unopened as of this commit.
