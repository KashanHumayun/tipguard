# Team MicroMind · DT1 development handoff

Please independently test one fixed candidate, PS40 + DT1, against unchanged PS40. Keep the team's lead and A16 verdict intact during the evaluation. Work on development only. No official validation, synthC, synthF, obsF or hidden test. No push. Record your evaluation plan and comparison criteria under the next available research amendment before scoring. Report any overlap with previously inspected data. DT1 was chosen after experiments on the simulator and earlier train diagnostics.

1. Check SHA256SUMS, run verify.py, then compare the four flags and trigger indices on the 132 analytic train scans. The 5% replay target is 87.8190476190 to 70.2380952381. See results.json for exact per-scan changes. The two largest are 113 and 068. Check once more without the two largest wins. The current score reduction there is 5.2330 lines.
2. Run all 150 training scans with the team's unchanged folds, official first-crossing loss, fold-specific calibration and strict operating point. Report paired CIs, changes by class, source and pitch, new premature alarms, healthy false alarms, missed events and calibration effects. Check the 18 other scans separately. No assumed 90.7 target or threshold adjustment.
3. Compare on synthB, D and E at both operating points and pool by degraded scan. Evaluate the original obs development stress sets using your existing rules. Supply a manifest count by set, scenario and sample_source. Keep S0 separate if excluded. Count raw DT1 activations, incremental alarms, and shared alarms separately, including the grating subset. Test SO-HGB at the new triggers with fold isolation.
4. Only if justified, audit the combined detector with the official runner, suffix changes, blind input and timing on a quiet machine. Check per-line p95, p99 and max including row 102 and 32-row boundaries. Freeze before any team confirmation. This handoff does not authorize opening the sealed sets.

For the local cross-check, pass a team-built npz to score.py. It should contain scan_id shaped (N,) of unique Unicode strings, support shaped (N,1024) of Seam40 float64 support, and flags shaped (N,1024,4) of boolean DT1 flags. Use one scan per row, with N=150, in any order. Run with --analytic-only to select the 132-scan subset.

~~~bash
python score.py --dev /path/to/tipguard_dev_v2 --train-npz /path/to/train_flags.npz --out full_cv.json
~~~

Use fast.replay(t,r,p) for cached raw scans. Its return order is support, flags. Use dt1.DT1.step in the actual streaming detector. For all comparisons keep the old Jump, Bead and Blur extension disabled. Keep the original PS40 classifier trigger path except that its current score is the combined score. Leave E5 independent. DT1 has no learned parameters.
