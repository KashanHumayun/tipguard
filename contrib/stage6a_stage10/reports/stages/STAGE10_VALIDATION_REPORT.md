# Stage 10 — Post-validation evaluation (50 official validation scans)

**This is a post-validation evaluation.** Validation was already used in Stage 7, and the
Stage 10 work was chosen after those results were known (Stage 7 noted weak class F1). The
classifier was trained and frozen on synthetic data and read no validation scan before this
run, but these figures are not a first-look, independent estimate. Nothing was trained,
tuned, recalibrated or selected here.

## Results

40 degraded and 10 clean scans. Thresholds are the Stage 7 values. Latency is the official
penalised latency in lines.

| Detector | τ | Mean latency | Median latency | FAR | Macro-F1 [95 %] | Correct type among detected |
|---|---|---|---|---|---|---|
| Official baseline | 0.4865 | 278.3 | 176.5 | 1/10 | 0.250 [0.145, 0.357] | 8/18 |
| Stage 6A | 0.2511 | 157.5 | 106.0 | 1/10 | 0.456 [0.312, 0.581] | 15/33 |
| Stage 6A + Stage 10 classifier | 0.2511 | 157.5 | 106.0 | 1/10 | **0.576** [0.431, 0.699] | 21/33 |

Paired macro-F1 differences (scan bootstrap):

* versus the baseline: +0.326, CI +0.162 to +0.473;
* **versus Stage 6A: +0.120, CI −0.054 to +0.301** (12 scans fixed, 6 broken). The direction
  agrees with the synthetic audit (+0.161), but 50 scans cannot separate it from zero.

Per-class F1 and all three confusion matrices are in
`reports/stage10_validation_tables.md`. In short:

| class | Stage 6A | with Stage 10 |
|---|---|---|
| clean | 0.692 | 0.692 |
| blunting | 0.381 | 0.667 |
| fracture | 0.286 | 0.267 |
| double tip | 0.476 | 0.588 |
| debris | 0.444 | 0.667 |

Fracture did not improve: 2 of 10 are correct under both, and 3 are never detected.

## Verification

* `p_deg` is bit-identical to the stored Stage 7 Stage 6A predictions on 50/50 scans.
  `class_probs` before the last row are identical on 50/50; the last row changed on 34.
  Latency and FAR are therefore identical.
* Only the wrapper was streamed, through the official prediction-gated runner with 4
  workers. Baseline and Stage 6A are the stored Stage 7 predictions, re-scored with the
  official CLI.
* Latency, FAR and macro-F1 recomputed from predictions match the official reports.
* Frozen Stage 7 and Stage 10 file hashes matched before and after the run. All 9002
  snapshotted files are unchanged.

## Limitations

10 scans per class and one validation draw; 10 clean scans give FAR steps of 10 points.
The 10 % point estimate is above the 5 % target for all three detectors. Stage 10 does not
change that.

## Files

`scripts/stage10_validate.py`, `configs/stage10_validation_frozen.json`,
`runs/stage10/validation/stage10/`, `reports/stage10_validation_results.json` (includes the
official reports and per-scan predictions), `reports/stage10_validation_tables.md`,
`logs/stage10_validate.log`.
