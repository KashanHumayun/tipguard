# Team MicroMind · DT2 evaluation

Evaluate one fixed addition to PS40 + DT1. Keep the existing detector, learned weights and the A16 rejection intact. Track Azza's geometric rule separately so that the incremental effect of DT2 is identifiable. Work on development data only. Keep official validation, hidden data, synthC, obsTest, synthF and obsF closed. No push or submission.

1. Before full-train scoring, record your comparison and decision criteria in the next available team amendment. Disclose the earlier 132-scan analysis and synthetic screening. DT2 is a development candidate.
2. Run the checksum and smoke tests in README.md. Confirm the analytic subset first. At 5% the parent is 70.238095 and the candidate 65.457143. New first crossings are 815, 351, 831 and 991 on scans 021, 051, 085 and 089. The subset has its own fold calibration. Do not copy its thresholds to the full evaluation.
3. On all 150 training scans, reproduce the team's approximately 90.7 parent first. Compare the frozen parent with the combined slow and fast paths using the same folds. Calibrate each arm separately on fold-training clean scans. Use the official first-alarm penalty at 5% and at the strict calibration point. Report valid, premature, missed and clean counts, mean, median, paired intervals, and each changed event. Separate effects of recalibration from direct flags by applying the parent thresholds for diagnostics. Report the 18 other scans separately and remove the two largest wins in a sensitivity analysis.
4. Replay the full detector on synthB, synthD and synthE and the existing development stress sets. Report by class, source, pitch and surface scenario. Include isolated DT2 flags, overlaps, added alarms, earlier alarms on already-triggered healthy scans, and per-set results. Pay special attention to low-relief repetitive healthy textures. Keep raw-branch-only scores separate.
5. Check SO-HGB with fold isolation at the new triggers. Leave E5 independent. If the detector remains competitive, run the official causality and blind-input checks, streaming parity and complete quiet-machine timings including row 102, block boundaries and final classification. Bring the results back before touching sealed data.

## Use the existing DT1 cache

The DT1 parent NPZ needs unique Unicode scan_id (N,), float64 support (N,1024), and bool flags or dt1 (N,1024,4). The raw folder needs a single .npy per 5 nm/px scan named scan_train_021.npy or scan_train_021_3.npy, in shape (2,1024,1024) with aligned trace and retrace in nm. For other storage formats use the loader below.

Run from the extracted directory with fresh output paths. DEV is the extracted tipguard_dev_v2 root containing meta/train_scans.csv and data/train.npz.

~~~bash
python add_dt2.py --dev "$DEV" --parent "$DT1_CACHE" --raw "$RAW" --out train_dt2.npz
python score_dt2.py --dev "$DEV" --train-npz train_dt2.npz --analytic-only --out subset.json
python score_dt2.py --dev "$DEV" --train-npz train_dt2.npz --out full_cv.json
~~~

If your cache uses another layout, call the helper from your own script with this directory on the Python import path. The loader receives a scan ID and returns the two aligned height images. Only 5 nm/px scans are loaded.

~~~python
from add_dt2 import extend
extend(dt1_cache_path, dev_root, load_aligned_train_scan, "train_dt2.npz")
~~~

If there is no DT1 cache, replay.flags_for_scan(trace, retrace, pitch, audit=True) returns support, dt1 and dt2 for each scan. Stack by scan and save these fields together with scan_id in a single NPZ for score_dt2.py. Use the team's official runner as the final check. The standalone scorer uses the frozen development evidence and unchanged parent rule.
