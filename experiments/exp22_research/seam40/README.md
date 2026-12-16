# Prime05 + Seam40 v1

Development handoff for Team MicroMind. This package supplies the two causal score updates, synthetic pilot code, independent numerical checks and aggregate results. It omits scans, organizer code, parent weights and identifiers. Read CLAUDE_HANDOFF.md first. The only runtime dependency for the readouts is NumPy.

## Integration

Use the original Fusion parents and their own feature warm-up. Keep the first 103 rows in the raw buffer path. Use the existing row order and pixel alignment, without reversing retrace. Use heights in nm. For each scan, create new objects and call them on every acquired row. B and G are the current raw prior-corrected logits from the original frozen bagD and standard GRUs. Do not use the pending hybrid.

~~~python
from prime05 import Prime05
from seam40 import Seam40

# Once at scan start
base, guard = Prime05(), Seam40()

# In the live step, after the current row has arrived
# On warm-up rows use B = G = 0 for this readout only.
p0 = base.step(y, B, G)
p_deg = guard.step(y, row_trace, row_retrace, p0)
# Use p_deg directly for this row and in the downstream trigger logic.
~~~

The guard removes a row-wise differential offset before taking the lower of trace and retrace. Each successive vertical difference is median-centered over columns. Among the five most recent differences, consider the center one, ending at row y−2. For each column subtract 1.25 times the largest absolute value of the four surrounding differences and a 0.2 nm floor. Clip to [0,1] and sum across 1024 columns, giving R. This favors an isolated simultaneous upward step over a normal slope. If R ≥ 40 use max(p0, R/(R+10)), otherwise p0. The earliest guard output is row 105. At row y only data up to y have been used. Report at y, never y−2. The guard output is a one-row score, not a latched alarm. Apply the single official first-crossing rule. Treat these numbers as scores, not calibrated posterior probabilities. The scale and cutoff were studied for this simulator, image width and units.

## Local checks

~~~bash
shasum -a 256 -c SHA256SUMS
python check.py
python check.py --dev /path/to/tipguard_dev_v2 --support /path/to/train_support.npz --analytic-only
python check.py --dev /path/to/tipguard_dev_v2 --support /path/to/train_support.npz
~~~

The first Python command uses generated toy jumps. The other two need local inputs described in the handoff. check.py assumes the original five folds and computes separate official-style thresholds from the other folds' clean peaks. Missing support records fail the check. It never substitutes zeros for missing real-derived rows. The paired percentile intervals resample affected scans 4,000 times at fixed fold thresholds. They do not cover threshold uncertainty or exploratory selection.

## Results and limitations

Of the 150 training scans, only the 132 analytic ones could be regenerated using the shared seeds and digital twin. The 18 remaining scenes include 15 degraded and 3 clean scans. The results here use those 132 analytic scenes only, with 105 degraded and 27 clean. They are exploratory, including repeated use of upstream development data. Counts are clean false alarms, valid detections, premature triggers and misses, respectively.

| Method | Mean penalty | Median | Counts | Strict mean |
|---|---:|---:|---|---:|
| Fusion | 128.30 | 48 | 3 / 84 / 7 / 14 | 126.86 |
| Prime05 | 121.90 | 47 | 3 / 87 / 7 / 11 | 125.65 |
| Prime05 + Seam40 | 87.82 | 4 | 3 / 90 / 7 / 8 | 87.41 |

The combined paired change vs Prime05 was −34.09 lines, descriptive 95% interval [−58.45, −14.68]. All five folds improved. Of 105 degraded scans, 43 improved, 62 tied and none worsened. Three recovered misses contributed 1,261 saved lines and earlier detection on mutually valid scans saved 2,318. No analytic clean support reached 40. Recalibrating each detector therefore yielded identical fold thresholds for Prime05 and the combined rule. The 3/27 held-out false alarm rate is 11.1%. The 5% condition applies to the calibration rows of clean scans aggregated by scan peak. It is not a guarantee on held-out data.

Class-mean penalties fell from 104.35 to 41.81 for fracture, 234.88 to 193.92 for double tips and 41.64 to 6.12 for debris. Gradual blunting stayed at 104.96. No evidence yet on real instrument transfer. A true surface discontinuity can generate the same response. Report this risk and test the healthy stress sets before selection.

We checked the actual organizer calibrate_threshold, predicted_onset and latency implementations against the paired calculation for all 132 scans at both operating points. Replaying all 135,168 rows through both readouts with cached B and G and regenerated raw heights matched the vectorized calculation exactly. Median readout time was about 88 microseconds per line, measured as the median of scan averages under concurrent replay. This excludes the upstream models, feature extraction and classifier. The official end-to-end audit and F1 remain unverified.

## Raw-signal pilot

A seven-way exploratory screen on 36 new analytic surfaces paired with three abrupt events each selected the spatial support statistic. Its pilot-calibrated cutoff of 28.026048091752457 caught 74/108 within three lines. To protect the combined score the pilot maximum healthy support of 36.06 was rounded up to 40. That reduced fast detections to 65/108 with zero clean and premature triggers. The rule was specified before reading the repeat metrics and scoring the analytic training subset. The repeat generation was already in progress. This was an exploratory local decision, not a registered team result.

Across 72 fresh surfaces with 216 events, the unchanged lower cutoff caught 149/216 within three lines with 3/72 clean alarms and four premature alarms. The combined rule's cutoff of 40 alone caught 136/216, with one clean and one premature alarm. Each surface contributes three dependent damaged scans. Blunting was excluded. The repeat evaluated the raw statistic only. No combined detector was evaluated on those new surfaces. The separate results using thresholds refit on the repeat sample are diagnostic.

To recreate these controls from the pilot directory, set TBUNDLE to an absolute path to the older research bundle containing official_reference/code/simulator. Use the team's private copy internally. The generation code uses six CPU processes. In a separate scratch directory copy the pilot scripts, then run them there.

~~~bash
mkdir -p tmp
python seam.py
python readseam.py seam
python -c "from seam import generate; generate(6,61220269913570,'tmp/seam2.npz')"
python repeat.py
~~~

The research codes in pilot are for scoring only. Inference uses only prime05.py and seam40.py. No official validation, hidden or sealed confirmation data were used. The existing A12 confirmation gate remains pending.
