# TipGuard · exploratory development replay

**Keep the frozen C+N1 result unchanged.** This package is a post-validation research comparison on saved development outputs. It includes two small fitted postprocessors for independent replication. It does not contain the input archives, raw scans, original detector weights, the official simulator or validation data. No claim is made for a new official score.

## Finding

The original maximum of learned and physical scores matched every uploaded row bit for bit. All 22 physical alerts on healthy or pre-onset rows were isolated events on simulated bacteria surfaces. Of these, 21 scored below 0.90. Such events must be Seam40-only because DT1 and N1 score 0.90 and the geometric branch scores 0.999. The 22 include 11 healthy and 11 pre-onset alerts. They do not all determine the first combined trigger. This diagnosis used the same development sets as the test, so treat subsequent effects as exploratory.

The first rule holds a physical event below 0.90 for at most 16 rows including the current row. A second event or current Prime05 score of at least 0.25 confirms it at the current time. Scores at or above 0.90 pass through immediately. The second rule discounts learned odds when a small gradient-boosted classifier judges the current evidence history weak. It uses only pitch and up to 64 current or previous bagD and GRU evidence values. Features, fitting and thresholds are specified in the plan files. The two components address different sources of premature alarms.

## How to read the numbers

The original per-set calibration is reproduced on synthB, synthD and synthE. This is the protocol behind the previously reported 74.58. Each set uses its own clean peaks.

| Mean penalized lines | synthB | synthD | synthE | Weighted over 1,600 degraded |
|---|---:|---:|---:|---:|
| Frozen C+N1 | 59.53 | 82.31 | 78.25 | 74.58 |
| Both changes, recalibrated | 62.12 | 77.68 | 76.09 | 73.00 |

The second comparison uses two development blocks of 200 clean and 800 degraded ordinary scans plus 120 healthy stress controls and 120 degraded stress scans each. The 80 S0 controls are separate. One block uses synthB + synthD + obsDev, the other uses synthE + obsE. Each model trains only on the opposite block. The test averages exactly over all 40-clean-scan calibration samples within each block. Values below are expectations, so scan counts can be fractional. They are not observed official false-alarm rates.

| Policy | Mean lines | Clean FAR outside calibration | Healthy S1–S3 alarms /240 | Premature /1,600 | Missed /1,600 |
|---|---:|---:|---:|---:|---:|
| C+N1 | 76.21 | 7.32% | 24.55 | 28.39 | 127.85 |
| Weak-event confirmation with independent floor | 75.54 | 4.74% | 22.11 | 19.12 | 131.68 |
| Both changes, recalibrated | 73.08 | 7.32% | 25.06 | 23.45 | 125.91 |
| Both changes, unchanged C+N1 threshold | 80.04 | 3.19% | 17.11 | 10.76 | 151.48 |
| Both changes, extra safety floor | 78.29 | 2.72% | 19.35 | 8.74 | 148.76 |

The recalibrated method improves mean delay by 3.13 lines in the 40-clean experiment. The conditional paired interval is −5.11 to −1.32. It misses the stress reduction target. The last row passes the exploratory safety screen at the cost of 2.08 mean lines and about 21 additional misses. Its mean stress latency on degraded scans rises from 210.03 to 215.14. The last two policies are alternative operating points. Neither is the prescribed automatic calibration of the new final scores. The extra floor applies to the discounted learned branch alone, using an auxiliary threshold from the opposite block, while physical alerts retain the new pre-floor calibration threshold.

The expected 7.32% reflects the rank rule (two allowed out of 40, averaging 3/41 outside calibration for continuous exchangeable scores). It is not the measured 2/10 from official validation. Conditional bootstrap intervals resample degraded scans given already fitted models and development score distributions. They do not include model choice, training variability or new domain uncertainty. The outcome of a particular 40-clean draw may differ. The 5,000 draws in combined.json measure calibration sensitivity only. These were batch caches, so the two new postprocessors still require end-to-end live testing.

## Fast handoff

For a fresh, diagnostic-only replication use the team's frozen detector on new ordinary and healthy-stress simulations. Do not touch locked sets or change the submitted detector. Before scoring, use both supplied postprocessors as separate arms and report both. Do not pick a better one after seeing results. Model one was fitted on B + D + obsDev and scored on E + obsE. Model two reverses those roles. No final production model has been chosen.

1. Import Probe and load_model from stream.py. Load each research_models JSON (one.json or two.json), create Probe(pixel_size_nm, model) separately for each scan.
2. On every row starting at zero call probe.step(y, bagD_llr, gru_llr, prime, physical). These are the original pre-clip logits, the original Prime05 score and the independent maximum of physical guard scores. Do not give the probe labels, surface family, future rows or a masked version of the physical stream.
3. The first return value is the recalibrated candidate score. The second return value is the safety score. Apply official calibration to the first stream for both columns. Use the same threshold for the second score as a separately labeled safety analysis. Independently calibrate the original C+N1. Report latency, FAR on separate clean scans, premature alarms, misses, stress controls and timing. A new performance claim needs a fresh test.
4. The postprocessors have no influence on the frozen bundle. This experiment did not reassess macro-F1, which can change when triggers move.

## Regeneration

Use Python 3.12 with NumPy 2.3.5 and scikit-learn 1.8.0. DEV points to extracted tipguard_dev_v2 and LIVE to tipguard_dev_scores/data. Work in a new directory for results. Output files are created exclusively.

~~~bash
python run_all.py "$DEV" rerun --live "$LIVE"
python probe.py "$DEV" "$LIVE" rerun/physical.json
python combo.py "$DEV" "$LIVE" rerun/combined.json
python check.py "$DEV" "$LIVE" "$OFFICIAL_CODE" rerun/models
~~~

OFFICIAL_CODE is the directory containing evaluation/metrics.py. The optional last command verifies 12 saved per-set comparisons with the official scoring functions on development data and 46 postprocessor step replays against batch predictions. It reads no validation scans. The full directory holds the first screens. physical.json and combined.json hold the two follow-ups. For the split safety floor, ordinary_per_set scores are diagnostic calculations with a different threshold from the 40-scan averaging study. Do not mix the denominators.
