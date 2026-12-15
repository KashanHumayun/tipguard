# EXP12 counterfactual physics (SIMULATION EVIDENCE ONLY; analytic synthetic surfaces, not real-instrument evidence)

Frozen exp09 model (no tuning) and official baseline. tau_synth = `metrics.calibrate_threshold` on synthA clean peaks (n=20, FAR 5%): exp09 tau=0.8761, baseline tau=0.4673 (a 20-scan calibration; coarse). Master seed 2026121512; seeds checked disjoint from official train and all synth manifests (val labels not opened). 1000 scans, raw scans not stored (only p_deg curves, `data/processed/exp12/scores/`, 8 MB). exp09 scored through the offline path; online `step()` via the official harness matched it exactly (max diff 0.0 on 2 scans). Scripts: `common.py plan.py run.py calib.py analyze.py`; numbers in `results/metrics/exp12_summary.json`.

## A. Matched pairs (60 surfaces = 6 categories x 2 pitches x 5; clean twin + 4 kinds at onset 400)
Same surface, confounders and noise seed; tip params from `sample_tip_schedule`, onset fixed at 400. All 240 degraded scans have first_observable_line >= 0.

| | exp09 | baseline |
|---|---|---|
| clean-twin false alarms (n=60) | 2 (both 1 nm/px) | 5 (all 1 nm/px) |
| degraded valid detections (n=240) | 182 (75.8%), 0 premature | 99 (41.3%), 8 premature |
| median latency (valid) | 35 lines | 94 lines |
| mean p_deg gain after onset vs twin | +0.65 (end-of-scan gain > 0 in 77.5%) | +0.08 |

Per kind (n=60 each; exp09 valid / baseline valid): blunting 54 / 40; fracture 46 / 22; double tip 23 / 3; debris 59 / 34.
Per pitch (n=30 per kind x pitch), exp09 valid: blunting 24 (1nm) / 30 (5nm); fracture 19/27; double 8/15; debris 29/30.
Per category (n=40 each), exp09 valid: grating 40, circular_fibers 33, beads 32, linear_fibers 28, pores 26, bacteria 23 (baseline bacteria 0/40). Kind x category in the JSON (cells n=10).
The paired design shows p_deg rises only when the tip differs; before onset the pairs are bit-identical.

## B. Sample-change control (clean tip throughout; surface switches at row 400; n=40)
exp09 alarm rate (any line >= tau): **16/40**; 15 new alarms after the switch, 1 before. By type: category switch **13/20** (4/10 at 1 nm/px, 9/10 at 5 nm/px; median latency of alarm ~57 lines after the switch), same-category reseed 3/10, height step (+5, +15 nm) **0/10**. Baseline: 12/40 (category switch 10/20, reseed 1/10, step 1/10).
**This is a real weakness.** A scene change to a different surface category is flagged nearly as often as a degraded tip is detected (13/20 = 65% vs 75.8% for A-degraded), so the detector responds to a change in texture statistics, not only to the tip. A pure height jump is correctly ignored. Surfaces swapped in this way are an artificial stress (an abrupt, whole-image change of sample type), but they show the response is not tip-specific. Same-category reseeds alarm 3/10 versus 2/60 on unstitched clean twins.

## C. Dose-response (10 surfaces per pitch, onset 400, exp09 at tau; n=20 per value; clean twin false alarms 0/20)
Valid detections / 20 (median latency, lines):
- blunting max radius nm: 4: 5, 6: 5, 10: 15, 15: 17, 25: 17, 35: 19 (4 and 6 nm are partly unobservable: 16-17/20 observable)
- fracture radius nm: 3: 4, 5: 5, 10: 15, 20: 17, 40: 19; plateau nm: 2: 2, 5: 6, 10: 11, 20: 15
- debris lobe scale: 0.25: 12, 0.5: 14, 1: 14, 2: 15, 4: 17 (latency falls 81 to 41)
- double tip, separation 5/10/20/40 nm at dz 0/1/3 nm: 6,10,10,13 / 5,7,10,11 / 5,4,6,8 (observable at dz=3: 12/20 only).
Detection rises monotonically with severity for blunting, fracture and debris. Double tip: detection is weak (0.25-0.65) and only mildly increases with separation, and **decreases** with dz.
Double-tip observability (first observable line, 0.3 nm criterion): 208/240 observable, 32 invisible, all 32 at dz=3 nm on low-relief surfaces (circular and linear fibers, relief few nm, second apex 3 nm below never touches). Invisibility is set by dz relative to relief, not by lateral separation (separation columns identical in the map). Detected given observable: 95/208 (45.7%); invisible: 0/32 (no detector can be expected to fire). Best-detected categories for double tips: grating (24/24), circular fibers at >=20 nm; worst: pores at <=10 nm and bacteria. See `results/figures/exp12_double_tip_observability_map.png`.

## Figures
`results/figures/exp12_paired_pdeg_example.png`, `exp12_AB_bars.png`, `exp12_dose_response.png`, `exp12_double_tip_observability_map.png`.

## Caveats
tau from only 20 clean scans (exp09 FAR on the 60 clean twins is 2/60, baseline 5/60); no confidence intervals; B surface switches are synthetic; first_observable_line uses our reconstruction of the official definition; C uses fixed ramp of 100 lines for blunting and plateau-only fractures keep the base radius.
