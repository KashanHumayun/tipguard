# TipGuard · Development only

Preserve Arm C, PS40 + DT1 + Azza's geometric rule, and the audited bundle. Run these optional experiments separately while the existing audits and deliverables proceed. Do not select or tune a rule on the official validation set. Leave the team confirmation data untouched.

## First priority · N1 as a possible replacement for DT2

The DT2 slow statistic gets its first six-block window at line 191. It includes three blocks from the earliest part of the scan. Positive evidence at this point can reflect texture that was present from the start. N1 subtracts the matching clean-prefix statistic. It uses no source, ID, category or class during inference. It can only suppress DT2 flags. It cannot remove a false alarm coming from another component.

1. Record your evaluation plan before looking at the results. This is post hoc to the earlier Arm D failure. Apply the same full safety criteria as in the previous factorial. Keep the two known failures as diagnostics only.
2. Run python smoke_test.py from this directory. Import inspect_addons from the extracted folder in a fresh process. To avoid file-name collisions, do not mix the original project's top-level modules with the short research module names. Check the original DT2 flag arrays for parity.
3. On scan_train_038 and scan_train_012 run the following against the locally available aligned height arrays before committing to a heavier run. The old first flag should be 191. Inspect both old and corrected paths all the way to row 1023. A delayed false alarm on 038 still matters. For 012 the true onset is 561.
   
~~~python
from inspect_addons import quick_check
old_flags, n1_flags, diagnostic = quick_check(trace, retrace, 5)
print(diagnostic)
~~~

4. For N1 compare Arm C with max(C, 0.90 * n1_flags.any(axis=1)). Do not also include DT2. For E1 compare Arm C with max(C, 0.90 * e1_flags) separately. Use np.maximum for arrays. Fit no new thresholds beyond the team's official calibration. If testing both together, declare that arm before scoring.
5. On all 150 training scans and the development sets, report mean latency, paired differences and intervals, counts of clean, premature, missed and valid detections, source and class breakdowns, and both threshold settings. Report the threshold itself, including whether it crosses 0.90. Separate direct changes from recalibration. Include the healthy stress sets. Keep explicit counts for all real-derived cases including unaffected ones.
6. Only consider a change if independently supported by the full evaluation. Recheck SO-HGB on new triggers and rerun the live, blind-input and quiet timing audits if warranted. The reference code here has no access to Azza's branch. No push, messages, external sharing or submission.

## Second priority · E1 blunting alarm

The included e1_model.npz is trained on synthetic strips. It only supplies the optional E1 score. The main team's bagD, GRU, SO-HGB and E5 weights remain local. The improvement on the 132-scan subset is concentrated in two events. Do not assume it transfers to Arm C or real-derived surfaces. Check it on ordinary and challenging clean cases before considering it. Do not use the G1 and G2 diagnostics for deployment.

## How to run

For offline development, load_scan must take a unique ID and return two aligned 1024 by 1024 height arrays in nm. For existing full-scan training caches the following call creates a small file with scan_id and three separate boolean matrices dt2, n1 and e1. Match rows by ID. Use a fresh path.

~~~python
from inspect_addons import build_flags
build_flags(scan_ids, pitches, load_scan, "candidate_flags.npz")
~~~

For streaming, create one state per scan. Use one output at a time in the correct arm before the classifier observes the current detection score. The two paths are independent and both take the unmodified Arm C score for the individual comparisons. Windows are reported at the current row only.

~~~python
from inspect_addons import N1, E1Model
from e1 import E1
n1 = N1(pixel_size_nm)
e1 = E1(pixel_size_nm, E1Model())
for y, (trace_row, retrace_row, c_score) in enumerate(stream):
    n1_score = n1.step(y, trace_row, retrace_row, c_score)
    e1_score = e1.step(y, trace_row, retrace_row, c_score)
~~~
