# TipGuard — Prime05 + Seam40 with a row extension, v1

Read CLAUDE_HANDOFF.md first. This exploratory package includes two unchanged parent readouts and one new companion. It needs the frozen standard Fusion B and G values and raw, aligned heights in nm, 1024 rows by 1024 columns, at 1 or 5 nm per pixel. It contains no parent weights, organizer source, scan data or private identifiers.

## Integration

Use a fresh set of objects for every scan. Import as siblings or change to your repository's relative imports.

~~~python
from prime05 import Prime05
from seam40 import Seam40
from row_extension import RowExtension

base = Prime05()
guard = Seam40()
extra = RowExtension(pixel_size_nm)

# Each step, in order from row zero, with the original upstream warm-up.
# B and G are the raw parent evidences. Use zero placeholders before 103.
p0 = base.step(y, B, G)
parent = guard.step(y, row_trace, row_retrace, p0)
p_deg = extra.step(y, row_trace, row_retrace, parent)
jump, bead, blur = extra.flags
~~~

Feed only the emitted score to the type trigger. Keep the parent accumulator separate. Do not latch, backdate or reapply CUSUM to the extension. When one of the flags fires, the current score is at least 0.90. Use one official threshold for this score. The value 0.90 is a ranking choice and has no guarantee of calibrated probability. Rows 0–102 emit zero.

- Jump checks isolated positive row steps in a low-relief 1 nm/px scan. It averages over 11 columns and waits until two rows after the candidate transition. The first possible output is row 105.
- Bead uses smoothed local maxima in both axes. Multiple nearby pairs of dome-like peaks with consistent displacement and relative heights support a double tip. It waits for the full spatial window and uses only the first 103 rows to estimate the background. Every vote is reported at its actual availability time.
- Blur compares cross-channel curvature power with gradient power over a trailing 16-row window, relative to a clean reference. Three dips in four rows are required. The neighborhood radius is two pixels at 1 nm/px and one at 5 nm/px. Low relief is estimated conservatively from rows already seen. A region losing texture may mimic blur.

## Checks

~~~bash
shasum -a 256 -c SHA256SUMS
python check_extension.py
python check_extension.py --dev /path/to/tipguard_dev_v2 --cache /path/to/extra_train.npz --analytic-only
python check_extension.py --dev /path/to/tipguard_dev_v2 --cache /path/to/extra_train.npz
~~~

For the optional last two commands prepare a local npz with scan_id (unique Unicode array), flags (bool N × 1024 × 3, in jump/bead/blur order), and support (float64 N × 1024, the original Seam40.support recorded after each step, zero through row 104). The checks enforce complete coverage. They use the current and prior rows for the incremental rule. The helper flags_for_scan can generate flags on permitted local training caches without fitting or querying a model. Each scan starts with empty state. A one-row jump output is never moved back to the alleged onset.

## Scope of the results

The input came from the user's privately supplied digital twin and public training labels, plus stored standard bagD and GRU evidence. The 132 analytic training scans include 105 damaged and 27 clean. The 18 other scans were unavailable in raw form. Thresholds were calibrated per detector on the clean examples of the other four folds. The independent scorer cross-check used the organizer functions for calibration, first crossing and latency.

| Analytic train CV | Mean | Median | Clean alarms / valid / early / misses | Strict mean |
|---|---:|---:|---|---:|
| Prime05 + Seam40 | 87.82 | 4 | 3 / 90 / 7 / 8 | 87.41 |
| With the three signals | 69.67 | 2 | 3 / 92 / 7 / 6 | 68.94 |

Double tips improved from 193.92 to 125.42, gradual blunting from 104.96 to 104.36, fracture from 41.81 to 37.65, and debris stayed at 6.12. Of 105 degraded scans, ten improved, 95 tied, none worsened. Two improvements contributed 1,307 of 1,906 saved lines. The paired difference of −18.15 lines has a descriptive interval of [−39.31, −2.72] from 4,000 paired resamples holding fold thresholds fixed. It does not account for model selection. The held-out 3/27 clean alarm rate is 11.1%. The challenge's 5% calibration limit refers to the calibration clean scans.

Many candidate statistics were explored on the pilot. An initial jump implementation incorrectly allowed an alarm during the reference prefix. A clean row 64 raised strict thresholds in four folds. The issue was corrected after inspection by requiring row 105 for a step centered on row 103. The corrected four-signal rule had means 73.06 and strict 71.95. A Fourier echo detector caused a premature alarm at a cost of 359 lines, while saving three elsewhere. It was removed after seeing training results. The three-signal rule therefore represents a post hoc choice. The parent stays frozen. The blur channel saved only 22 total lines beyond jump and bead on this subset.

After this choice, 144 new analytic surfaces were simulated using the team's digital twin, with identical surface and nuisance settings for healthy, gradual and double-tip twins. This checks only incremental raw evidence because the two neural and tree evidence streams were unavailable for new scenes. Against raw Seam40 alone, valid detections rose from 56 to 72 of 144 double tips, and from 1 to 28 of 144 blunting events. Premature triggers stayed at zero. Clean alarms rose from zero to one of 144. This cannot predict the full combined effect or verify the team gates. The 132 analytic training scans were used repeatedly for development. No sealed or validation sets were opened.

The live implementation matched all three independently computed batch flags on 1,068 scans across analytic train, pilot, repeat and fresh controls. The 132-scan median extra processing time was 0.218 ms per row using scan averages under concurrent replay. This excludes the parent, reader, classification and reconstruction. Dense high-relief scenes can produce many peak pairs. Profile the full pipeline. In results, "parent" means Prime05 + Seam40 in analytic tables and raw Seam40 in raw-only tables. "simple" is the supplied extension. "both" or "corrected" includes the discarded echo channel.
