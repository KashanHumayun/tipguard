# TipGuard DT2 v1

A causal add-on for double tips in low-relief scans at 5 nm/px. Start with CLAUDE_HANDOFF.md for the full team comparison. This archive contains implementation, checks and summary results. Supply raw scans, the team evidence and the organizer simulator locally as needed. No model weights, raw images or sealed data are included.

## Live use

Use dt2.py alone after the existing PS40 + DT1 detector and before checking the classification trigger. It needs NumPy and SciPy. Create a fresh instance per scan, then pass every aligned pair of height rows in nm starting at zero. Each row has 1,024 samples in the same x order. Pass the original height channels without a second flip. Keep the parent running on every line.

~~~python
from dt2 import DT2

addon = DT2(pixel_size_nm)
for y, (trace, retrace, ps40_dt1_score) in enumerate(stream):
    score = addon.step(y, trace, retrace, ps40_dt1_score)
    slow_flag, fast_flag = addon.flags
    emit(score)
~~~

A double tip can generate a second, lower image of a ridge at a consistent displacement. DT2 estimates lateral bow and noise from rows 0 through 102. In trailing 32-row windows it counts supported displacement and height-drop pairs, penalizing missing partners. The slow path combines six non-overlapping blocks at a common displacement with a cutoff of 0.36. The fast path combines four blocks spaced 16 rows apart at a common displacement and height drop. It subtracts half the positive reverse-direction support and uses a cutoff of 0.44. The four blocks span 80 rows.

At a flag the current score is raised to at least 0.90. No earlier row changes. The first 103 rows build the reference without triggering. DT2 passes 1 nm/px data through unchanged and switches off for the rest of a scan once a row's smoothed relief reaches 10 nm. The code only needs the pitch, sequential rows and parent score. replay_dt2 is for batch diagnostics.

## What was measured

| Development evaluation | Parent | With slow path | With both paths |
|---|---:|---:|---:|
| Analytic train subset, full detector, 105 degraded | 70.24 | 67.44 | 65.46 |
| Fresh 5 nm/px double tips, raw branches, 120 degraded | 418.35 | 251.28 | 217.51 |
| Matched healthy twins with alarms | 0/120 | 0/120 | 0/120 |
| Healthy stress cases with alarms | 24/96 | 24/96 | 24/96 |

The train subset contains 132 of 150 scans. The full parent uses cached bagD and GRU evidence plus Prime05, Seam40 and DT1. At the 5% calibration setting, held-out clean alarms stayed at 3/27, premature alarms stayed at 7, and misses fell from 6 to 3. The 5% constraint applies to calibration scans. The observed held-out rate exceeds 5%. The paired mean change was −4.78 lines with a descriptive 95% interval of [−11.07, −0.31]. Four scans improved and none worsened. Removing the two largest savings leaves a 0.97-line mean improvement. The 18 unavailable scans and their influence on thresholds remain unmeasured.

| Scan | Onset | Parent trigger | Slow trigger | Both paths trigger |
|---|---:|---:|---:|---:|
| 021 | 743 | Miss | 927 | 815 |
| 051 | 294 | 418 | 383 | 351 |
| 085 | 767 | Miss | 895 | 831 |
| 089 | 570 | Miss | 991 | 991 |

The synthetic tests use only Seam40 + DT1 raw flags as the parent. They focus on linear and circular fibre surfaces and exclude learned evidence. The first test, shift, checked the slow path on 96 fresh pairs and 48 stress cases. It was reused for fast-path development. The second test, quick, checked the fixed addition on 120 new pairs and 96 stress cases. Against slow alone, 56 valid detections came earlier and four misses were recovered. There were no new clean or premature alarms. DT2 flagged five stress scans that already triggered the parent. Repeating patterns can mimic a second tip. Neither study establishes real-instrument performance.

Results use first crossings and charge misses and premature alarms the remaining scan length from onset. JSON count arrays give clean alarms, valid, premature and missed in that order. The intervals use 4,000 paired scan resamples with fixed calibrated thresholds and omit selection uncertainty. The train subset has been explored repeatedly. The targeted checks are separate from the team's sealed confirmation.

## Reproduce

From the extracted folder run these checks with Python 3, NumPy and SciPy. Use shasum -a 256 -c SHA256SUMS on macOS or sha256sum -c SHA256SUMS on Linux.

~~~bash
python test_dt2.py
~~~

For regeneration, set BUNDLE to the extracted team research bundle containing official_reference/code and 01_cv_results. Set DEV to the extracted tipguard_dev_v2 directory. Use the team's simulator environment and a fresh working directory for generated files. The full regeneration stores about 6 GiB or more depending on array precision. Only the analytic subset can be regenerated from that bundle.

~~~bash
for split in scan_train shift quick
do
  python regenerate.py --bundle "$BUNDLE" --dest raw --split "$split"
  python replay.py --raw raw --dest cache --split "$split" --audit
  python score_dt2.py --bundle "$BUNDLE" --dev "$DEV" --raw raw --cache cache --split "$split" --out "$split.json"
done
~~~

Compare scan_train.json with results/analytic.json and the other outputs with their matching results files. The bundle option checks the official calibration, triggers and penalties on the analytic replay. The audit compares both DT2 flags and score combination on every row. The three release tests cover a controlled height pair, suffix changes, bypass and input errors. The timings in results/verification.json cover only DT2 in this workspace. The official live audit and end-to-end timing remain for the team.
