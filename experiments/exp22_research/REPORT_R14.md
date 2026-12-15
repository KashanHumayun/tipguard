# R14 feasibility pilot: reference-conditioned raw-window CNN for double tips (A9): NO-GO

Code: `r14_pilot.py` (committed before results, 4253b3a). Result: `results/metrics/exp22_r14_pilot.json`, log `results/logs/exp22_r14_pilot.log`.

**Setup**
- Training: 40,368 windows (10,272 double-tip positive) from 1,682 permitted pool scans (double tips + clean).
- Hold-out window AUC rose from 0.69 to 0.78 over the pre-registered 12-epoch cap, and was still improving at the cap.
- Runtime: 21 min for training plus r4Dev scoring on MPS.

**Pilot endpoint:** r4Dev, 60 matched double/twin pairs + 30 repetitive negatives, 137,722 lines.

| quantity | value |
|---|---|
| AUC bagD evidence | 0.8696 |
| AUC bagD + R14 (stacked, grouped by surface) | 0.8758 |
| **ΔAUC** | **+0.006 [−0.004, 0.018]** (needed ≥ 0.03 with CI > 0) |
| AUC of R14 score alone | 0.8145 |
| repetitive negatives, 95th pct of R14 score | −0.167 |
| double-tip lines, median R14 score | −0.307 (needed: repetitive p95 < double median) |

**Verdict: both criteria fail. No scale-up.**

**Interpretation**
- The CNN learns a real signal from raw windows: AUC 0.81 alone. But it is largely the same information bagD's features already carry.
- Like R4, it scores repetitive clean surfaces higher than real double tips.
- This is **consistent with**, but not implied by, the M1 stationary-image ambiguity: under M1's assumptions a double tip makes the image equal to a dilated surface S ⊕ K, which a periodic or repetitive surface can imitate.
- M1 does **not** establish that every learned surface prior or temporal model must fail. It shows that a stationary image alone cannot resolve the ambiguity without prior information.
- This pilot, and the earlier ghost / opening / onset statistics, did not capture the onset change discriminatively enough. Other architectures or priors remain untested.
- The model was still improving at the epoch cap. A longer run is not part of the pre-registered pilot. It would not address the repetitive-negative failure, which is the physical confound.
