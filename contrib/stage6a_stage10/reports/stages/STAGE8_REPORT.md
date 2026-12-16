# Stage 8: Official pooled calibration and ablations

Challenge 3.10. CPU only, 4 workers. Stage 6A stays the primary methodology (approved after Stage 7).
No model was retrained, no fusion weight, half-life or geometric-rule constant was changed, and no
hidden-test data was read. Stage 7 results are preserved untouched (`reports/stage7_*`, `STAGE7_REPORT.md`;
their hashes are re-checked in `configs/stage8_frozen.json` and in `tests/test_stage8.py`).

**Labelling used throughout.**
- **Protocol A** = Stage 6 thresholds (5 clean calibration scans). Validation is independent of them. This
  is the Stage 7 protocol.
- **Protocol B** = **official pooled calibration**: 30 train + 10 val clean scans. The 10 val clean scans
  are *inside* the calibration set, so val FAR under B is in-sample.
- **Post-validation ablations**: every detector except the official baseline, 5B and 6A (the three Stage 7
  detectors) is new in Stage 8, was run after validation outcomes were known, and is reported for
  attribution only. None is a candidate for selection.

## 0. Summary

- **Pooled calibration changes almost nothing for the primary detector.** For 5B, 6A and fixed 60/40 the
  pooled threshold equals the Stage 6 threshold exactly (6A: 0.251134925586616). Only the baseline moves
  (0.4865 to 0.5000, the README value). 6A's validation result is therefore identical under both protocols:
  mean latency 157.5, median 106.0, FAR 1/10, 30 / 3 / 7, 11 exact onsets, macro-F1 0.456.
- **The geometric (physics) rule accounts for about two thirds of 6A's gain over the baseline.** Of the
  120.8-line improvement under protocol A, the order-averaged split is geometric rule +81.8 lines (68 %,
  95 % interval +32.5 to +144.4), fusion of the frozen components +33.2 (27 %, interval -9.7 to +79.1) and
  Bayesian-optimised weights **+5.9 (5 %, interval -2.1 to +13.0)**.
- **The Bayesian optimisation of the fusion weights adds little that can be told apart from zero on these
  validation scans.** Fixed 60/40 plus geometric reaches 161.4 lines and macro-F1 0.455, against 157.5 and
  0.456 for 6A. 6A minus fixed 60/40 plus geometric is -4.0 lines (interval -10.5 to +4.1; faster on 18
  scans, slower on 1).
- **The geometric rule is exact where it fires and silent on clean scans.** It never fired on any of the
  40 public clean scans (peak 0 on all 40) or on the validation clean scans.
- **False alarms remain above 5 % on held-out clean scans.** The pooled rule lets 2 of 40 clean scans alarm
  (5.0 % pooled). Both are held-out scans (val 005 and dev 120), so the realised rate on the 20 clean scans
  the models did not train on is 2/20 = 10 % for 5B, 6A and fixed 60/40 (section 3).

## 1. Calibration requirements against the released specification (step 1)

| Requirement | Source | What the released files say | How Stage 8 complies |
|---|---|---|---|
| Calibration set | `README.md` section 4; `SPEC_challenge_3_10.md` section 4; `NOTE_evaluation_harness.md` | tau is calibrated on **train + val clean scans (40 scans)**, D-016 | 30 public train clean + 10 val clean |
| Target and rule | same; `metrics.calibrate_threshold` | smallest tau with clean FAR <= 5 %; with n scans, floor(0.05 n) may alarm, tau is the next float above the highest peak that must stay silent | n = 40, 2 may alarm. Computed with `metrics.calibrate_threshold` and cross-checked against the official CLI `score.py calibrate` with one `--pred`/`--labels` pair per split |
| Onset, class, latency | spec section 4 | first row with `p_deg >= tau`; class from the last row; missed or premature costs `N - y0` | unchanged official scorer |
| Per-detector threshold | README | the command is run per detector | each detector's own pooled tau |
| Check value | `README.md` example | baseline tau = 0.5000257179162494 | reproduced exactly (asserted in the script and in a test) |
| Hidden-test calibration | spec; harness note | pooled calibration for the blind test is organizer-kept (T-009b handoff, not distributed) | not available here; no hidden-test data accessed |

Two points the spec leaves unspecified, both handled as follows:
- It does not say whether detectors fitted on the training scans may use them for calibration. I applied
  the rule as written, with the deployed detector streamed on the clean scans (section 3 gives the
  consequence for in-sample scans).
- The spec's text counts premature triggers as false alarms, while `score.py` computes FAR on clean scans
  only. I report both (FAR on clean scans; premature alarms in the outcome counts).

## 2. Method

- **New files only** (existing implementations are preserved): `spm/ablation.py`,
  `configs/stage8_fixed6040.json`, `scripts/stage8_*.py`, `tests/test_stage8.py`. `configs/stage8_frozen.json`
  holds the protocol and file hashes, and was written before any Stage 8 scan was streamed.
- **Detectors** (all through the official gated runner, 4 workers):

| Name | Definition |
|---|---|
| Official baseline | `evaluation.baseline:BaselineDetector` |
| Geometric rule alone | `p = 0.999` on rows where G > 2 nm, else 0 (class probabilities carry no evidence) |
| Baseline + geometric | baseline output with the unchanged Stage 6A rule applied |
| Fixed 60/40 fusion | Stage 5B fusion with weights (GBDT A, change-only, CUSUM) = (0, 0.6, 0.4), Stage 5B half-life, centres and models unchanged. Definition taken from the Stage 6B comparator; not optimised |
| Fixed 60/40 + geometric | the above with the unchanged rule |
| BO fusion (5B) | `spm.fusion:FusionDetector`, Stage 7 outputs |
| BO fusion + geometric (6A) | `spm.geometric:GeometricFusionDetector`, Stage 7 outputs |

- **Data streamed.** The 30 public train clean scans for every detector (calibration data), and the 50
  validation scans for the four new detectors. Baseline, 5B and 6A validation outputs are the Stage 7 files.
- **Thresholds from clean-scan peaks only.** `scripts/stage8_calibrate.py` never reads degraded outcomes.
  Checks that passed: the fresh runs reproduce the Stage 6 thresholds for the baseline, 5B and 6A (protocol A);
  the official CLI equals my calculation for all seven detectors under protocol B; the baseline's pooled tau
  equals the README value.
- **Scoring.** The official `score.py score --per-scan`; I recompute outcomes, latency and FAR from the
  predictions and assert they match for every detector and protocol. Protocol A rows for the baseline, 5B
  and 6A are asserted equal to the stored Stage 7 results.
- **Intervals** are scan-level bootstrap (10,000 resamples of the 40 degraded scans), which understates
  uncertainty because scans share sources.

## 3. Pooled calibration

| Detector | tau, protocol A (5 clean cal. scans) | **tau, protocol B (pooled 40)** | clean scans at or above tau (B) |
|---|---|---|---|
| Official baseline | 0.486485 | **0.500026** | 2 |
| Geometric rule alone | 5e-324 | 5e-324 | 0 |
| Baseline + geometric | 0.486485 | 0.500026 | 2 |
| Fixed 60/40 fusion | 0.292242 | 0.292242 | 2 |
| Fixed 60/40 + geometric | 0.292242 | 0.292242 | 2 |
| BO fusion (5B) | 0.251135 | 0.251135 | 2 |
| BO fusion + geometric (6A) | 0.251135 | 0.251135 | 2 |

**Why B equals A for the fusion detectors.** In the pooled set the two highest clean peaks are
`scan_val_005` and dev `scan_train_120`, which the rule lets alarm. The third highest is calibration scan 049,
which also set the Stage 6 threshold. For 5B the peaks are 0.400, 0.317 and 0.251. So the pooled threshold sits
on the same scan; it is a coincidence of the ordering, not an algorithmic equivalence.

**What this means for false-alarm control.**
- The 20 fit-clean scans were used to train the models, so their peaks are in-sample and low: the maximum
  peak on fit-clean scans is 0.096 for 5B and 0.103 for fixed 60/40, against 0.317, 0.251 and 0.400 for the
  maximum on dev, calibration and validation scans. The pooled rule therefore constrains the threshold only
  through the 20 held-out clean scans.
- On those 20 held-out clean scans, 2 alarm (10 %) for 5B, 6A and fixed 60/40; this is the realised rate, with
  a Wilson 95 % interval of about 3 to 30 %. It is consistent with Stage 6B/6C's simulated rates.
- The official rule gives pooled FAR 5.0 % (2/40) by construction. It does not demonstrate 5 % on unseen
  scans for detectors trained on those scans.
- The geometric rule never fired on any of the 40 public clean scans (all peaks 0), so it did not change any
  calibration peak: each "+G" detector has the same tau as its base.
- The baseline's constants were fitted by the organisers on all 150 training scans, so its calibration is
  not an independent estimate either.

## 4. Results

Validation scans: 40 degraded (10 per class) and 10 clean. Latency is penalised and in scan lines.
"vs baseline" is the reduction in mean latency relative to the official baseline *under the same protocol*.

### Protocol A: Stage 6 thresholds (post-validation ablations; baseline, 5B and 6A reproduce Stage 7 exactly)

| Detector | FAR (k/10) | Mean | Median | vs baseline | valid / premature / missed | exact onset | macro-F1 |
|---|---|---|---|---|---|---|---|
| Official baseline | 10 % (1/10) | 278.3 | 176.5 | 0 | 17 / 1 / 22 | 0 | 0.250 |
| Geometric rule alone | 0 % (0/10) | 289.2 | 245.0 | -3.9 % | 12 / 0 / 28 | 12 | 0.083 |
| Baseline + geometric | 10 % (1/10) | 191.1 | 109.5 | +31.4 % | 25 / 1 / 14 | 12 | 0.249 |
| Fixed 60/40 fusion | 10 % (1/10) | 241.6 | 167.5 | +13.2 % | 24 / 2 / 14 | 0 | 0.381 |
| Fixed 60/40 + geometric | 10 % (1/10) | 161.4 | 100.5 | +42.0 % | 30 / 2 / 8 | 12 | 0.455 |
| BO fusion (5B) | 10 % (1/10) | 233.7 | 162.5 | +16.0 % | 24 / 3 / 13 | 0 | 0.361 |
| **BO fusion + geometric (6A)** | 10 % (1/10) | **157.5** | **106.0** | **+43.4 %** | **30** / 3 / **7** | 11 | **0.456** |

### Protocol B: official pooled calibration (val clean scans are in the calibration set)

| Detector | FAR (k/10, in-sample) | Mean | Median | vs baseline | valid / premature / missed | exact onset | macro-F1 |
|---|---|---|---|---|---|---|---|
| Official baseline | 10 % (1/10) | 283.2 | 184.0 | 0 | 16 / 1 / 23 | 0 | 0.251 |
| Geometric rule alone | 0 % (0/10) | 289.2 | 245.0 | -2.1 % | 12 / 0 / 28 | 12 | 0.083 |
| Baseline + geometric | 10 % (1/10) | 191.4 | 109.5 | +32.4 % | 25 / 1 / 14 | 12 | 0.249 |
| Fixed 60/40 fusion | 10 % (1/10) | 241.6 | 167.5 | +14.7 % | 24 / 2 / 14 | 0 | 0.381 |
| Fixed 60/40 + geometric | 10 % (1/10) | 161.4 | 100.5 | +43.0 % | 30 / 2 / 8 | 12 | 0.455 |
| BO fusion (5B) | 10 % (1/10) | 233.7 | 162.5 | +17.5 % | 24 / 3 / 13 | 0 | 0.361 |
| **BO fusion + geometric (6A)** | 10 % (1/10) | **157.5** | **106.0** | **+44.4 %** | **30** / 3 / **7** | 11 | **0.456** |

The only rows that differ between the protocols are the baseline and baseline + geometric, whose pooled
threshold is slightly higher. Every FAR above is on the same single scan, `scan_val_005`; under B that scan is
one of the two the pooled rule allows to alarm. Per-class latency, per-class F1 and confusion matrices are in
`reports/stage8_comparison.md`.

### Per class under protocol A (mean latency; valid / premature / missed; exact onset)

| Detector | Gradual blunting | Abrupt fracture | Double tip | Debris pickup |
|---|---|---|---|---|
| Official baseline | 233 (7/0/3; 0) | 236 (4/1/5; 0) | 414 (0/0/10; 0) | 230 (6/0/4; 0) |
| Geometric rule alone | 415 (0/0/10; 0) | 237 (3/0/7; 3) | 264 (5/0/5; 5) | 240 (4/0/6; 4) |
| Baseline + geometric | 233 (7/0/3; 0) | 135 (5/1/4; 3) | 264 (5/0/5; 5) | 132 (8/0/2; 4) |
| Fixed 60/40 + geometric | 206 (8/0/2; 0) | 143 (6/1/3; 3) | 210 (6/1/3; 5) | 87 (10/0/0; 4) |
| BO fusion (5B) | 198 (9/0/1; 0) | 249 (5/1/4; 0) | 358 (1/2/7; 0) | 130 (9/0/1; 0) |
| **6A** | 198 (9/0/1; 0) | 139 (6/1/3; 3) | 220 (5/2/3; 4) | 73 (10/0/0; 4) |

F1 (clean / blunting / fracture / double tip / debris), protocol A: baseline 0.44 / 0.46 / 0.18 / 0.00 / 0.17;
5B 0.56 / 0.42 / 0.15 / 0.22 / 0.44; fixed 60/40 + geometric 0.67 / 0.42 / 0.29 / 0.40 / 0.50;
**6A 0.69 / 0.38 / 0.29 / 0.48 / 0.44**.

### Figures

- `reports/figures/stage8_latency_vs_far.png`: operating points under protocols A and B.
- `reports/figures/stage8_decomposition.png`: sequential path baseline, +geometric, +fusion (fixed 60/40),
  +BO weights. It shows one ordering; the order-averaged split with intervals is below.

## 5. Contributions of physics-informed detection and Bayesian-optimised fusion

### Mean latency (lines), protocol A (protocol B differs only in the baseline column)

| Base detector | without geometric rule | with geometric rule |
|---|---|---|
| none (NullDetector: everything missed) | 429.2 | 289.2 |
| official baseline | 278.3 (B: 283.2) | 191.1 (B: 191.4) |
| fixed 60/40 fusion | 241.6 | 161.4 |
| BO fusion (5B / 6A) | 233.7 | 157.5 |

### Order-averaged split of the baseline-to-6A improvement (lines, positive = faster; 95 % interval)

The two orders of each factor are averaged, so the three parts add to the total exactly (tested).

| Component | Protocol A | Protocol B |
|---|---|---|
| **Total (baseline minus 6A)** | +120.8 [+54.9, +194.9] | +125.7 [+59.5, +199.8] |
| Geometric (physics) rule | +81.8 [+32.5, +144.4] (68 %) | +84.0 [+34.6, +146.8] (67 %) |
| Fusion of the frozen components, fixed 60/40 (no BO) | +33.2 [-9.7, +79.1] (27 %) | +35.8 [-6.8, +81.5] (28 %) |
| Bayesian-optimised weights (BO against fixed 60/40) | +5.9 [-2.1, +13.0] (5 %) | +5.9 [-2.1, +13.0] (5 %) |

### Marginal effects (protocol A; protocol B is the same except where noted)

| Effect | Lines [95 %] |
|---|---|
| Geometric rule alone against NullDetector | +140.0 [+66.8, +228.1] |
| Add geometric rule to the baseline | +87.2 [+35.2, +151.4] (B: +91.8) |
| Add geometric rule to fixed 60/40 | +80.1 [+31.0, +143.3] |
| Add geometric rule to BO fusion | +76.2 [+28.4, +138.7] |
| Fixed 60/40 against baseline, no geometric rule | +36.8 [-11.5, +87.4] |
| BO against fixed 60/40, no geometric rule | +7.8 [-1.0, +16.9] |
| BO against fixed 60/40, with geometric rule | +4.0 [-4.1, +10.5] |

**Reading.**
1. **Physics is the dominant and the only statistically clear contribution.** The rule helps every base
   detector by 76 to 92 lines, with intervals that exclude zero, and it never makes any scan slower
   (6A minus 5B: -76.2 lines [-138.7, -28.4], 11 faster, 0 slower). It acts through exact-onset alarms on
   abrupt events: 12 of the 30 abrupt-class scans (fracture 3, double tip 5, debris 4) are detected on the
   onset row, and gradual blunting is unaffected.
2. **Fusion of the frozen components helps but is not separable from zero.** Moving from the baseline to
   fixed 60/40 saves about 37 lines without the rule and 30 with it, but the intervals include zero. Its
   clearest benefit is classification: macro-F1 0.38 (no rule) against 0.25 for the baseline.
3. **Bayesian optimisation of the weights adds 4 to 8 lines, with an interval that includes zero.** On these
   validation scans the BO-selected weights are not clearly better than the hand-set 60/40 mix. This agrees with
   Stage 5B's nested check (most of the in-sample gain at the nominal operating point was selection optimism)
   and with Stage 6B, where fixed 60/40 was only slightly slower than 5B (+6 to +23 lines).
4. **The physics rule alone is not a detector.** It misses 28 of 40 degraded scans (all of gradual blunting),
   has no class evidence (macro-F1 0.083, every alarm is labelled blunting) and is slower than the baseline
   on average. Its value comes from combining with a learned or statistical score. The combination is
   stronger than either part: 6A is 33.6 lines faster than baseline + geometric (interval -81.1 to +9.6).
5. **Exact-onset detections.** G alone gives 12; 6A gives 11. The 12th scan (`scan_val_048`, double tip, onset
   909) is one where 5B alarmed earlier, at row 897, so 6A scores it premature while the rule alone is exact.
   The rule cannot undo an earlier alarm.

## 6. Comparison of 5B and 6A under consistent protocols

| | Protocol A | Protocol B |
|---|---|---|
| 5B: tau / FAR / mean / valid-premature-missed / F1 | 0.2511 / 1/10 / 233.7 / 24-3-13 / 0.361 | identical |
| 6A: tau / FAR / mean / valid-premature-missed / F1 | 0.2511 / 1/10 / 157.5 / 30-3-7 / 0.456 | identical |
| 6A minus 5B | -76.2 lines [-138.7, -28.4] | identical |
| Baseline mean latency (for scale) | 278.3 | 283.2 |

5B and 6A share one threshold and one false-alarm profile under both protocols, so the 6A gain does not come
from a different operating point.

## 7. Limitations

- **Post-validation, 10 clean and 40 degraded scans.** The ablations were added after validation, so they are
  for attribution only. FAR resolution is 10 points, intervals are scan-level and too narrow, and per-class
  rows have 10 scans.
- **Val is part of protocol B's calibration.** B's val FAR is in-sample, so protocol B tells us what the official
  rule would give, not how well it controls false alarms. There is no independent set left among the public
  scans for a pooled-calibration test.
- **Held-out false-alarm rate is about 10 %** for the fusion detectors (section 3); the 5 % target is met only
  nominally on the pooled set.
- **The 60/40 weights come from Stage 6B**, fixed there before this stage and not re-optimised, so BO's
  contribution is measured against one specific, reasonable alternative. A different hand-set mix could differ.
- **The geometric rule depends on the simulator's imaging model.** Its 2 nm margin was checked against the
  simulator's confounders only; 40/40 public clean scans never fired, which is consistent with that.
- **Class output.** The geometric rule has no class evidence, and 6A's class comes from the 5B distribution.
- **Reconstruction** is not scored (no ground truth). **Hidden-test pooled calibration** is organiser-kept and
  not reproduced.

## 8. Verification and integrity

| Check | Result |
|---|---|
| Baseline pooled tau = README value 0.5000257179162494 | exact |
| Protocol A taus for baseline, 5B, 6A = Stage 6 thresholds (fresh runs) | exact |
| Official `score.py calibrate` = `metrics.calibrate_threshold`, 40 clean scans, 7 detectors | exact |
| Outcomes, latency and FAR recomputed from predictions = official scorer, 7 detectors x 2 protocols | exact (assertions) |
| Protocol A baseline, 5B, 6A = stored Stage 7 results | exact |
| Rule consistency on all 50 val scans: fired rows identical for G alone and 6A; unfired rows identical to 5B and fixed 60/40 | pass |
| Contribution split sums to the total | exact |
| `tests/test_stage8.py` | 8/8 pass |
| Prior artifacts (4,287 files), upstream package (246 files), Stage 6 freeze, Stage 7 outputs | unchanged |
| Hidden test data; `runs/validation`; degraded calibration scans | not accessed / not created |

## 9. Deliverables and reproduction

| Item | Path |
|---|---|
| Ablation detectors, fixed 60/40 config | `spm/ablation.py`, `configs/stage8_fixed6040.json` |
| Frozen protocol and hashes | `configs/stage8_frozen.json`, `scripts/stage8_freeze.py` |
| Streaming | `scripts/stage8_run.py`, `runs/stage8/{train_clean30,val}/<detector>/`, `reports/stage8_runtime.json` |
| Thresholds | `scripts/stage8_calibrate.py`, `configs/stage8_thresholds.json`, `reports/stage8_calibration.json` |
| Results and tables | `scripts/stage8_report.py`, `reports/stage8_results.json`, `reports/stage8_comparison.md` |
| Figures | `reports/figures/stage8_latency_vs_far.png`, `reports/figures/stage8_decomposition.png` |
| Tests and logs | `tests/test_stage8.py`, `logs/stage8_*.log` |

```sh
cd $ROOT && . ./env.sh
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python; export MPLCONFIGDIR=$P/.home/mpl
run() { taskset -c 0-3 nice "$@"; }
run $PY scripts/stage8_freeze.py
run $PY scripts/stage8_run.py       > logs/stage8_run.log        # about 11 min
run $PY scripts/stage8_calibrate.py > logs/stage8_calibrate.log
run $PY scripts/stage8_report.py    > logs/stage8_report.log
run $PY -m unittest -v tests.test_stage8 > logs/stage8_tests.log 2>&1
```

## 10. Decisions for review

1. **Submission threshold for 6A.** Pooled calibration gives 0.251134925586616, the same as Stage 6, so the
   choice of protocol does not matter for the primary detector. Whether a more conservative threshold is
   wanted is a separate decision (Stage 6B option a) that would need its own frozen protocol.
2. **How to describe the Bayesian-optimisation contribution.** The evidence here supports "physics rule
   dominant, fusion helpful, BO weights a small and statistically uncertain refinement".
3. **Whether to continue modelling or stop here.** A further step would need its own protocol; I started none.

Stage 8 is complete; stopping for review.
