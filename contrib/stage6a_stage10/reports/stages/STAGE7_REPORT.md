# Stage 7: Official validation of the frozen detectors

Challenge 3.10. CPU only, 4 workers. No model was retrained, no parameter or threshold was changed, and
no validation outcome fed back into any choice. All earlier implementations and results are preserved
(section 7). Official pooled train/validation calibration for the blind-test submission was **not**
performed and stays separate from this evaluation.

## 0. Summary

- **Hash issue resolved** (section 1). The earlier "0 matches" was my error: the hash list uses
  project-root-relative paths and I ran the check from `upstream/`. From the root, 246/246 upstream
  files match, and all 50 validation containers authenticate through the official reader.
- **Geometric check: PASS** (section 2). The maximum G on any row of the five clean calibration scans is
  0.36 nm against the 2 nm margin, and 6A's peaks equal 5B's on all five. Stage 6A therefore uses the
  Stage 6 policy threshold unchanged (0.2511), and the fallback clause of the instructions did not apply.
- **Stage 6A is the best detector on every headline measure except false alarms.** On the 40 degraded
  validation scans it has mean latency 157.5 lines against 278.3 for the official baseline (-43.4 %),
  median 106 against 176.5, 30 valid / 3 premature / 7 missed, macro-F1 0.456, and 11 exact-onset
  alarms (no other detector has any).
- **No detector that matters meets the 5 % FAR target.** Every detector except GBDT B and the
  NullDetector alarmed on at least one of the 10 clean scans. 6A and 5B alarm on one (10 %,
  Wilson 95 % interval 2-40 %); the Bayesian filter on two. GBDT B has 0/10 but is slower than the baseline.
- **The gain of 6A over 5B is the geometric alarm and nothing else.** 6A is faster on 11 scans and slower
  on none (paired -76.2 lines, 95 % interval -138.7 to -28.4). Clean-scan behaviour is identical.

## 1. Data integrity (step 1)

| Check | Result |
|---|---|
| `sha256sum -c logs/upstream_sha256_before.txt` from the project root | 246 OK, 0 failures (includes the 50 `.afmr` and `manifest.json` of `data/gated/val`) |
| Manifest SHA-256 of the 50 validation containers | 0 mismatches |
| Official reader (`open_rows`) on all 50 scans via `scripts/verify.py` | 50/50 authenticate, shape 1024x1024, float32, finite, 1024 rows each |
| Gated and label manifests | 50 and 50 entries, IDs match, 10 scans per class (`logs/stage7_verify.log`) |
| Earlier artifacts (4,287 files, `logs/stage6c_prior_artifacts_sha256_before.txt`) | all unchanged |

Labels are at `upstream/data/release/val/manifest_val.json`. Radius and surface truth arrays do not
exist in the package, so reconstruction was not scored.

## 2. Geometric alarm on the clean calibration scans (step 2)

`scripts/stage7_geometric_check.py`, `reports/stage7_geometric_check.json`. Only the five clean
calibration scans were read, through the prediction-gated reader.

| Scan | Pitch | Max G (nm) | Margin left (nm) | Rows above 2 nm | 6A peak = 5B peak |
|---|---|---|---|---|---|
| 032 | 1 nm | -2.10 | 4.10 | 0 | yes (0.1813) |
| 049 | 5 nm | -15.51 | 17.51 | 0 | yes (0.2511) |
| 064 | 5 nm | -5.46 | 7.46 | 0 | yes (0.0201) |
| 074 | 5 nm | -5.18 | 7.18 | 0 | yes (0.0580) |
| 116 | 1 nm | +0.36 | 1.64 | 0 | yes (0.0902) |

Overall maximum 0.36 nm (scan 116, the 1 nm scan with the least margin). **PASS.** 6A therefore uses
tau = 0.251134925586616.

## 3. Protocol

`configs/stage7_frozen.json` was written before any validation scan was streamed. It holds the nine
thresholds and the SHA-256 of the threshold, 6A and fusion files. `scripts/stage7_validate.py` re-checks
them before and after the run, and refuses to overwrite.

- **Detectors:** official baseline, CUSUM, GBDT A, GBDT B, Bayesian filter B, change-only GBDT, BO fusion
  (5B, `spm.fusion:FusionDetector`), physics-informed BO (6A, `spm.geometric:GeometricFusionDetector`),
  and the NullDetector as a reference.
- **Thresholds:** Stage 6 calibrated values (next float above the highest of 5 clean calibration peaks).
- **Execution:** official gated runner, 4 workers, then the official `score.py score --per-scan`.
- **Verification of the metrics:** `scripts/stage7_report.py` recomputes first-crossing onset, outcomes,
  latency and FAR from the stored predictions and asserts they equal the official report for all nine
  detectors.
- **Causality:** enforced by the prediction-gated container (row y+1 is released only after the
  prediction for row y). The runner's replay audit applies only to raw public inputs and is `None` for
  gated runs. Per-detector audits were done in Stages 2-6A.
- **Percentage improvement** is (baseline mean - detector mean) / baseline mean, so positive is faster.

## 4. Results (50 scans: 40 degraded, 10 clean)

| Detector | tau | FAR (k/10) [Wilson 95 %] | Mean lat. | Median lat. | vs baseline (mean / median) | valid / premature / missed | exact onset | macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Official baseline | 0.4865 | 10 % (1/10) [2, 40] | 278.3 | 176.5 | 0 / 0 | 17 / 1 / 22 | 0 | 0.250 |
| CUSUM | 0.7904 | 10 % (1/10) [2, 40] | 314.0 | 277.0 | -12.8 % / -56.9 % | 14 / 3 / 23 | 0 | 0.285 |
| GBDT A | 0.8813 | 10 % (1/10) [2, 40] | 240.9 | 176.5 | +13.4 % / 0.0 % | 20 / 2 / 18 | 0 | 0.289 |
| GBDT B | 0.8330 | **0 % (0/10)** [0, 28] | 357.8 | 277.0 | -28.5 % / -56.9 % | 9 / 2 / 29 | 0 | 0.219 |
| Bayesian filter B | 0.9975 | 20 % (2/10) [6, 51] | 309.0 | 251.0 | -11.0 % / -42.2 % | 16 / 2 / 22 | 0 | 0.301 |
| Change-only GBDT | 0.8732 | 10 % (1/10) [2, 40] | 274.1 | 176.5 | +1.5 % / 0.0 % | 18 / 4 / 18 | 0 | 0.301 |
| BO fusion (5B) | 0.2511 | 10 % (1/10) [2, 40] | 233.7 | 162.5 | +16.0 % / +7.9 % | 24 / 3 / 13 | 0 | 0.361 |
| **Physics-informed BO (6A)** | 0.2511 | 10 % (1/10) [2, 40] | **157.5** | **106.0** | **+43.4 % / +39.9 %** | **30** / 3 / **7** | **11** | **0.456** |
| NullDetector (reference) | ~5e-324 | 0 % (0/10) | 429.2 | 384.0 | -54.2 % / -117.6 % | 0 / 0 / 40 | 0 | 0.067 |

Full tables (per pitch, F1 by class, confusion matrices, runtime) are in `reports/stage7_comparison.md`.

**Paired latency against the baseline** (40 degraded scans, scan-level bootstrap, 10,000 resamples;
negative = faster):

| Detector | mean difference [95 %] | faster / equal / slower |
|---|---|---|
| GBDT A | -37.4 [-99.1, +20.3] | 14 / 18 / 8 |
| Change-only GBDT | -4.2 [-54.2, +46.2] | 15 / 17 / 8 |
| BO fusion (5B) | -44.6 [-96.5, +3.5] | 15 / 15 / 10 |
| **6A** | **-120.8 [-194.9, -54.9]** | 24 / 8 / 8 |
| 6A minus 5B | -76.2 [-138.7, -28.4] | 11 faster / 0 slower |

Only 6A separates from the baseline; the others' intervals include zero (CUSUM, Bayesian filter and
GBDT B are slower than the baseline, and GBDT B significantly so).

### Per class: mean / median latency (valid / premature / missed; exact onset)

| Detector | Gradual blunting | Abrupt fracture | Double tip | Debris pickup |
|---|---|---|---|---|
| Baseline | 233 / 139 (7/0/3; 0) | 236 / 168 (4/1/5; 0) | 414 / 448 (0/0/10; 0) | 230 / 132 (6/0/4; 0) |
| Change-only GBDT | 267 / 149 (6/2/2; 0) | 237 / 146 (5/1/4; 0) | 364 / 354 (1/0/9; 0) | 228 / 187 (6/1/3; 0) |
| BO fusion (5B) | 198 / 140 (9/0/1; 0) | 249 / 154 (5/1/4; 0) | 358 / 354 (1/2/7; 0) | 130 / 94 (9/0/1; 0) |
| **6A** | 198 / 140 (9/0/1; 0) | **139 / 116** (6/1/3; 3) | **220 / 92** (5/2/3; 4) | **73 / 56** (10/0/0; 4) |

F1 by class (clean / blunting / fracture / double tip / debris): baseline 0.44 / 0.46 / 0.18 / 0.00 / 0.17;
5B 0.56 / 0.42 / 0.15 / 0.22 / 0.44; **6A 0.69 / 0.38 / 0.29 / 0.48 / 0.44**. The other detectors are in
the comparison file. Per pitch, 6A's mean latency is 154 at 1 nm/px and 161 at 5 nm/px (5B: 231 and 237).

### Figures

- `reports/figures/stage7_latency_vs_far.png`: left, each detector at its frozen threshold; right, a
  threshold sweep for the baseline, change-only, 5B and 6A. **The sweep is diagnostic only**; it was not
  used to choose or adjust anything, and with 10 clean scans FAR has 11 attainable levels.
- `reports/figures/stage7_per_class.png`: per-class latency for the same four detectors.

## 5. Interpretation

1. **The validation result agrees with the development evidence.** 6A's mean latency was 149 (OOF) and
   146 (dev) and is 157.5 here, against 278 for the baseline on the same scans.
2. **6A's advantage is the geometric alarm firing at the onset row.** It produces all 11 exact-onset
   detections (fracture 3, double tip 4, debris 4), and none for gradual blunting, where 6A equals 5B
   exactly (198 / 140). The 11 scans where 6A is faster over 5B account for its whole difference.
3. **Double tip improved the most** (mean latency 414 for the baseline, 358 for 5B and 220 for 6A; F1
   0.00, 0.22 and 0.48). Part of this is the abrupt-onset rule catching double-tip events with enough
   relief, as in Stage 6A. It is 10 scans, so treat the F1 as indicative.
4. **False alarms are not controlled at 5 %.**
   - One clean scan, `scan_val_005`, alarms for the baseline, GBDT A, change-only, 5B and 6A. CUSUM
     alarms on `scan_val_001` and the Bayesian filter on both. Only GBDT B and the NullDetector stay silent.
   - With 10 clean scans, one alarm is a 10 % point estimate with a 95 % interval of 2-40 %, so this is
     consistent with both the 5 % target and the 13-29 % simulated false-alarm rates found in Stage 6B/6C.
     It does not show population-level control either way.
   - The geometric rule did not add any alarm: 6A's clean alarm is 5B's.
5. **Selection under the Stage 6 provisional rule.** Detectors meeting the empirical FAR target (0/10) are
   GBDT B and the NullDetector (reference only), so the rule would pick GBDT B (357.8 lines), which is
   slower than the baseline. That follows from a 10-scan target; it does not change the recommendation
   that 6A is the proposed methodology, which was fixed before validation. If the false-alarm target is
   applied strictly, none of the useful detectors qualifies.
6. **The baseline was calibrated differently.** Its constants were fitted by the organisers on all 150
   training scans, including the calibration scans, so its figures are not an independent estimate.

## 6. Limitations

- **10 clean scans**: FAR resolution is 10 points, so detectors cannot be separated on false alarms.
- **40 degraded scans, 10 per class**: per-class and per-pitch rows are descriptive.
- **Validation is a single draw.** Intervals above resample scans, not independent source groups.
- **The geometric rule relies on the simulator.** Its margin was checked against the simulator's
  confounders only. The 0.36 nm maximum on the calibration scans and the identical clean behaviour on
  validation are consistent with that, but real instruments may differ.
- **Gradual blunting** is unaffected by 6A: its result equals 5B's exactly (198 / 140, 9 valid), against
  233 / 139 (7 valid) for the baseline. That difference is small and not tested separately.
- **Predicted class** still comes from the last-row 5B class distribution, so class F1 is weak outside
  double tip and clean.
- **Reconstruction (radius, surface) is not scored**: no ground truth.
- **Figures:** the palette validator needs Node, which is not installed. I used only the first three
  categorical slots of the skill's reference palette (documented as passing all-pairs checks in light
  mode), plus black for the baseline, direct labels and a legend.

## 7. Verification and integrity

| Check | Result |
|---|---|
| Frozen thresholds equal Stage 6; 6A threshold equals the policy threshold | pass (`tests/test_stage7.py`) |
| Stage 7 frozen file hashes before and after the run | unchanged |
| Official metrics reproduced from stored predictions for all nine detectors | exact (assertions in `stage7_report.py`) |
| Tests | `tests/test_stage7.py`: 5/5 pass |
| Prior artifacts (4,287 files) / upstream package (246 files) | unchanged |
| `runs/validation` and `reports/validation_results.json` (the Stage 6 script's paths) | not created; `stage6_validate.py` was not used |
| Data read | five clean calibration scans (G check) and the 50 validation scans; no degraded calibration scan and no hidden-test data |

## 8. Deliverables and reproduction

| Item | Path |
|---|---|
| Frozen protocol and thresholds | `configs/stage7_frozen.json`, `scripts/stage7_freeze.py` |
| Geometric calibration check | `scripts/stage7_geometric_check.py`, `reports/stage7_geometric_check.json`, `runs/stage7/cal_geometric/` |
| Validation run | `scripts/stage7_validate.py`, `runs/stage7/validation/<detector>/`, `reports/stage7_raw.json` |
| Analysis | `scripts/stage7_report.py`, `reports/stage7_results.json`, `reports/stage7_comparison.md` |
| Figures | `reports/figures/stage7_latency_vs_far.png`, `reports/figures/stage7_per_class.png` |
| Tests and logs | `tests/test_stage7.py`, `logs/stage7_*.log` |

```sh
cd $ROOT && . ./env.sh
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python; export MPLCONFIGDIR=$P/.home/mpl
run() { taskset -c 0-3 nice "$@"; }
sha256sum -c logs/upstream_sha256_before.txt
run $PY scripts/verify.py $P/upstream                      > logs/stage7_verify.log
run $PY scripts/stage7_geometric_check.py                  > logs/stage7_geometric_check.log
run $PY scripts/stage7_freeze.py
run $PY scripts/stage7_validate.py                         > logs/stage7_validate.log   # about 12 min
run $PY scripts/stage7_report.py                           > logs/stage7_report.log
run $PY -m unittest -v tests.test_stage7                   > logs/stage7_tests.log 2>&1
```

## 9. Decisions for review

1. **Which detector to submit.** The evidence supports 6A as primary (with 5B or change-only as fallback).
2. **How to treat the false-alarm shortfall.** Choose between the official pooled train/validation
   calibration (a separate step not run here, with 40 pooled clean scans) and a simulation-based
   threshold (Stage 6B option a). Both change thresholds, so each needs its own frozen protocol.
3. **Whether to continue modelling** (Stage 6C options a-c) or stop here.

Stage 7 is complete; stopping for review.
