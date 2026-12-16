# Stage 6: Final threshold calibration

Challenge 3.10. CPU only, at most 4 workers, 1 BLAS thread per process.
- **Methodology:** frozen; no feature, model parameter, fusion weight, smoothing or BO setting was changed.
- **Official validation:** prepared but **not run**.
- **Degraded calibration scans:** not streamed, read or used.

## 0. Summary

- **Calibration data.** All eight retained detectors were streamed through the official gated runner
  on the five reserved clean calibration scans: 032, 049, 064, 074 and 116.
- **Rule.** Each threshold comes from the official scan-maximum rule at 5 %. With five clean scans,
  floor(0.05 × 5) = 0 may alarm, so each threshold is the next float above the highest of the five peaks.
- **Main finding: one scan, #049, sets most thresholds.** It sets the threshold for five of the seven
  scoring detectors. Under the provisional thresholds (k = 1 of 20 fitting-clean scans), three detectors
  would have alarmed on it: CUSUM, the change-only GBDT and the BO policy. This independently confirms
  that the provisional thresholds were optimistic.
- **Effect on the primary policy.** Its threshold rises from 0.1831 to **0.2511**, so it is stricter.
- **Population-level false-alarm control is not shown.** Zero alarms among five clean scans does not
  establish it. With 0 alarms out of 5, the exact one-sided 95 % upper bound on the clean false-alarm
  rate is 45 %.

## 1. Retained detectors and frozen files

`configs/stage6_frozen.json` holds the SHA-256 of 32 files: every implementation, configuration and
model file the detectors load, the official evaluation code and `FEATURES.md`. It also holds the
feature-configuration hash and the provisional thresholds. Every script checks these hashes before
and after running (`verify_frozen`).

| Detector | Official entry point | Role |
|---|---|---|
| NullDetector | `evaluation.reference_detectors:NullDetector` | reference |
| Official morphological baseline | `evaluation.baseline:BaselineDetector` | reference |
| CUSUM (Stage 2) | `spm.detector:StatisticalDetector` (`configs/detector.json`) | comparator |
| GBDT A | `spm.frozen:StandardGBDTDetector` (`configs/stage3_standard.json`) | comparator |
| GBDT B | `spm.supervised:SupervisedDetector` (`configs/supervised.json`) | comparator |
| Change-only GBDT | `spm.changeonly:ChangeOnlyDetector` | **fallback** |
| Bayesian filter B | `spm.bayes:BayesDetector` (`configs/bayes.json`) | comparator |
| Decision-aware BO policy | `spm.fusion:FusionDetector` (`configs/stage5b_policy.json`) | **primary** |

GBDT A previously had no streaming entry point, because it had only been scored from cached features.
`spm/frozen.py` adds a one-line subclass that points the unchanged supervised detector at GBDT A's own
frozen config. A test shows that its streaming output is bit-identical to the stored GBDT A dev
predictions.

## 2. Calibration

Peaks are each detector's maximum `p_deg` over the full 1,024 rows of each clean calibration scan.
"FA" is the number of the five calibration scans at or above the threshold. The provisional threshold
is the official rule on the 20 fitting-clean OOF peaks.

| Detector | #032 | #049 | #064 | #074 | #116 | Provisional τ | **Calibrated τ** | FA at calibrated / provisional |
|---|---|---|---|---|---|---|---|---|
| NullDetector | 0 | 0 | 0 | 0 | 0 | 1 | 5e-324 | 0/5 / 0/5 |
| Baseline | **0.4865** | 0.3030 | 0.0688 | 0.1004 | 0.1034 | 0.50003 | **0.486485** | 0/5 / 0/5 |
| CUSUM | 0.6250 | **0.7904** | 0.2520 | 0.5705 | 0.3477 | 0.78639 | **0.790363** | 0/5 / **1/5** |
| GBDT A | 0.8654 | **0.8813** | 0.0998 | 0.7316 | 0.6072 | 0.90279 | **0.881323** | 0/5 / 0/5 |
| GBDT B | 0.7409 | **0.8330** | 0.2460 | 0.7023 | 0.6597 | 0.84094 | **0.832994** | 0/5 / 0/5 |
| Change-only GBDT | 0.6997 | **0.8732** | 0.0929 | 0.6856 | 0.5877 | 0.86046 | **0.873237** | 0/5 / **1/5** |
| Bayes B | **0.9975** | 0.2463 | 0.0046 | 0.0810 | 0.0432 | 0.99962 | **0.997460** | 0/5 / 0/5 |
| **BO policy** | 0.1813 | **0.2511** | 0.0201 | 0.0580 | 0.0902 | 0.18306 | **0.251135** | 0/5 / **1/5** |

Bold peaks set the threshold. Exact values, with full precision and the row of each peak, are in
`configs/stage6_thresholds.json` and `reports/stage6_calibration.json`.

**Comparison with the provisional thresholds:**
- **Higher:** the BO policy (logit +0.40), the change-only GBDT and CUSUM. For these three, scan #049
  exceeds the provisional threshold.
- **Slightly lower:** GBDT A, GBDT B, Bayes B and the baseline. None of the five calibration scans
  reached their provisional thresholds.
- **NullDetector:** its threshold is the smallest positive float, and its output of 0 never reaches it.

### Threshold stability

| Detector | Max set by | Logit gap, highest to 2nd peak | Leave-one-scan-out τ range | Exploratory: fit-clean OOF / dev clean at or above τ |
|---|---|---|---|---|
| Baseline | 032 | 0.78 | 0.303 - 0.486 | 2/20, 0/5 |
| CUSUM | 049 | 0.82 | 0.625 - 0.790 | 1/20, 1/5 |
| GBDT A | 049 | 0.14 | 0.865 - 0.881 | 2/20, 1/5 |
| GBDT B | 049 | 0.56 | 0.741 - 0.833 | 2/20, 0/5 |
| Change-only GBDT | 049 | 1.08 | 0.700 - 0.873 | 1/20, 1/5 |
| Bayes B | 032 | 7.09 | 0.246 - 0.997 | 2/20, 0/5 |
| **BO policy** | 049 | 0.41 | 0.181 - 0.251 | **0/20**, 1/5 |

**Numerical stability:**
- Each threshold lies 1 ulp above the highest peak (5.6e-17 to 1.1e-16).
- The values are stored as exact float `repr` and round-trip exactly through JSON and the official CLI
  `--tau`.
- The official `score.py calibrate` returns identical values.
- The streamed detectors are deterministic: the runner output equals direct streaming (tested). The
  fresh baseline run equals its Stage 0 predictions for these scans.
- So the 0/5 result on these scans is exactly reproducible.

**Statistical stability is weak:**
- **One scan sets the threshold.** Removing scan #049 or #032 would lower the corresponding thresholds
  substantially.
- **Bayes B is the extreme case.** Its threshold of 0.9975 rests on one scan that saturates its filter.
  Without that scan the threshold would be 0.246.
- **GBDT A is the most stable**, with a leave-one-out range of 0.865 to 0.881.
- **The policy.**
  - At the new threshold, none of its 20 fitting-clean OOF peaks reaches it, the only detector with
    that result.
  - Dev clean scan 120 (0.317) still exceeds it.
  - The fitting and dev counts in the last column are descriptive only. They are on scans examined
    before, so they are not a false-alarm estimate.

**Caveats:**
- **The baseline's calibration is not independent.** The organisers fitted its constants on all 150
  training scans, which include the calibration scans.
- **Thresholds came from full streamed detectors, earlier comparisons from OOF scores.** The trees were
  trained on fitting scans only, and the calibration scans were held out from all of Stages 1-5B.

## 3. Prepared official validation (not run)

`scripts/stage6_validate.py` evaluates all eight detectors on the 50 official validation scans
(10 clean) with the frozen thresholds from `configs/stage6_thresholds.json`.

**Safeguards:**
- It requires `--execute`. `--dry-run` reads no scan: it checks hashes, thresholds, detector imports
  and output paths.
- It refuses to overwrite existing outputs.
- It re-verifies the frozen hashes after running.

**Outputs:** official metrics from `score.py score --per-scan`:
- mean and median penalised latency;
- false-alarm rate and whether it meets the target;
- valid / premature / missed counts;
- macro-F1;
- per-class latency, F1 and confusion matrix;
- runtime: wall time with 4 workers and seconds per scan.

**Provisional selection rule:**
- Among detectors meeting the empirical validation false-alarm target (official `meets_far_target`;
  with 10 clean scans that means 0 false alarms), the lowest mean latency wins.
- NullDetector is a reference only and cannot be selected.
- If no detector qualifies, the script says so and reports the latency–false-alarm Pareto front.
- The BO policy stays the proposed methodology whatever the ranking.

**Separate from blind-test calibration.** Official pooled train/validation calibration for a blind-test
submission is not part of this script and has not been done. Stage 0 already ran the baseline on the
validation scans for setup verification (`runs/pred_val`); this script reruns it fresh.

**Run time.** Dry run passes. Expected run time is about 10-12 minutes: about 6.5 s per scan per
worker, 50 scans, 8 detectors, 4 workers.

## 4. Verification

| Check | Result |
|---|---|
| Frozen hashes (32 files) and feature hash, before and after calibration | unchanged |
| Thresholds = official rule on stored calibration peaks; official CLI agrees; 0/5 false alarms | pass |
| Only the five clean calibration scans were streamed; no validation output exists | pass |
| GBDT A entry point equals stored GBDT A predictions; policy runner output equals direct streaming | bit-identical |
| Provisional thresholds equal the Stage 5 / 5B values | pass |
| Validation script: dry-run checks pass, refuses without a mode, selection rule unit-tested | pass |
| Earlier artifacts: 3,291 files (Stages 0-5B, excluding Stage 6 files) | unchanged |
| Official environment file list, sizes and times; upstream package | unchanged |

Tests: `tests/test_stage6.py`, 9 of 9 pass in 18 s (`logs/stage6_tests.log`). The causality audit passed
on every calibration run (official runner).

**Runtime of the calibration runs** (4 workers, 5 scans): 7-11 s per detector. Seconds per scan:
- spm detectors: 6.2-6.6 s;
- baseline: 4.7 s.

## 5. Deliverables and reproduction

| Deliverable | Path |
|---|---|
| Frozen detector configurations and hashes | `configs/stage6_frozen.json`, `spm/frozen.py` |
| Final calibrated thresholds | `configs/stage6_thresholds.json` |
| Calibration comparison table | `reports/stage6_calibration.md`, `reports/stage6_calibration.json` |
| Calibration trajectories | `runs/stage6/cal_clean/<detector>/` |
| Validation execution script | `scripts/stage6_validate.py` |
| Integrity verification | `logs/stage6_prior_artifacts_sha256_before.txt`, `logs/stage6_official_env_before.txt`, `logs/stage6_tests.log` |

```sh
cd $ROOT
. ./env.sh
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python
run() { taskset -c 0-3 nice "$@"; }
run $PY scripts/stage6_freeze.py      > logs/stage6_freeze.log       # hashes, before any calibration scan
run $PY scripts/stage6_calibrate.py   > logs/stage6_calibrate.log    # 5 clean calibration scans, official runner
run $PY scripts/stage6_validate.py --dry-run
run $PY -m unittest -v tests.test_stage6 > logs/stage6_tests.log 2>&1
# later, when approved (not run in Stage 6):
# run $PY scripts/stage6_validate.py --execute > logs/validation.log 2>&1
```

## 6. Decisions for review

1. **Approve running official validation** with these thresholds.
2. **Note the expected trade-off.** The higher calibrated thresholds for the policy, change-only and
   CUSUM will likely lengthen latency compared with the Stage 5B numbers, in exchange for fewer false
   alarms.
3. **Bayes B's threshold rests on one saturating scan.** Treat its validation result with that in mind.

Stage 6 is complete. I have stopped.
