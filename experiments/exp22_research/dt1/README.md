# TipGuard DT1 v1

A causal double-tip companion to Prime05 + Seam40. Experimental handoff for Team MicroMind. The ZIP includes the score readouts, a fast development replay, scripts that use your own local research bundle, and measured results. It omits the organizer's simulator, all raw data, feature caches, neural weights and sealed seeds.

## One instance per scan

Call in order on all rows, including rows 0 to 102. Both trace and retrace must already be aligned in x, 1024 columns, float32 heights in nm, 1 or 5 nm per pixel. The parent still controls its feature warm-up. When PS40 is already running, only the last step is new.

~~~python
from dt1 import DT1
from prime05 import Prime05
from seam40 import Seam40

prime, seam, companion = Prime05(), Seam40(), DT1(pixel_size_nm)
for y, (trace, retrace, bag_llr, gru_llr) in enumerate(stream):
    p0 = prime.step(y, bag_llr, gru_llr)
    parent = seam.step(y, trace, retrace, p0)
    p_deg = companion.step(y, trace, retrace, parent)
    record_current_score(y, p_deg)
~~~

The flags are jump1, jump5, pair and corr in that order. On a flagged row the returned score is max(parent, 0.90). All other rows retain the parent. Use the same single official first-crossing rule. Scores are rankings. Never backdate a trigger or latch this addition. No label, category, source, scan identity or future row is used at inference.

- The low-relief branch stops once a smoothed row reaches 10 nm of relief. At pitch 1 it looks for a large positive jump relative to both surrounding slopes and estimated noise. At pitch 5 it subtracts negative from positive evidence after capping contributions per 32-column sector. Both report the center jump two lines later. Median centering can suppress broad uniform shifts.
- Paired peaks vote for a consistent signed translation with similar height drop across spatially separated, disjoint pairs. Grating-like periodicity in a completed 16-row block disables only the pair branch. Its frequency bands depend on simulator geometry. A repeating pattern can still trigger the detector.
- At pitch 5, a low-relief image also supports a spatial correlation test. It requires a consistent offset across tiles of three completed 32-row blocks, using a trimmed average. It fires at a block boundary.

## What was measured

The 132 regenerated analytic training scans include 105 degraded and 27 clean. With the original folds and a 5% calibration limit, PS40 went from 87.82 to 70.24 mean penalty lines. The paired change was -17.58 with a descriptive 95% bootstrap interval of [-38.73, -2.19]. Double-tip mean fell from 193.92 to 128.42 on 26 cases. Nine of 105 improved and none worsened. Two scans supplied 1,307 of 1,846 saved lines. Blunting was unchanged. The held-out fold false alarms were 3/27 for both methods. This does not establish a population false-alarm rate of 5%. The other 18 train scans were unavailable. No validation result is claimed.

The separate simulator check used 120 new healthy/double-tip pairs, 96 healthy changing surfaces and 288 healthy density controls. Only Seam40 was available as a baseline for those new scans. Valid detections were 51 to 68, mean penalty 287.68 to 230.90, with two clean alarms in each arm. The 96 controls had 12 alarms in both arms. One extra alarm occurred on a grating in 288 density controls. These are new local simulations and are distinct from the team's obs sets. The paired bootstrap uses 4,000 scan resamples with fixed fold thresholds and does not account for search or calibration variability.

## Reproduction

Tested with Python, NumPy 2.3.5 and SciPy 1.17.0. Use a fresh directory, around 7 GB temporary space, and the original local bundle and v2 evidence export. Use a new cache directory if code or inputs change. The regeneration script skips previously generated scans. The simulator inputs are resolved from your local research bundle.

~~~bash
shasum -a 256 -c SHA256SUMS
python verify.py
python regenerate.py --bundle /path/to/tipguard_bundle
python batch.py
python score.py --dev /path/to/tipguard_dev_v2 --bundle /path/to/tipguard_bundle
python stream.py --sets scan_train
python verify.py --compare live batch
python parity.py --out local_timing.json
~~~

The streaming and cached implementations matched on all 135,168 analytic rows, plus 28 selected new scans covering activations and controls. The self-test checks row order and future-suffix changes. A wide step affecting most columns was suppressed by median centering. The positive-control test uses a localized jump. sample_timing.json times the incremental DT1 call only, on this CPU. The official end-to-end engineering audit remains with the team. This package was reconstructed from recorded rules and original simulator seeds after a workspace reset. The original aggregate scores, affected train scans and development control counts reproduced. File hashes cover this delivered revision.
