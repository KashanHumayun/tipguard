# Detailed results

Evidence labels and the main table are in the [README](../README.md). Full stage reports:
[stages/](stages/). All latencies are penalised, in scan lines.

## Official validation (50 scans: 40 degraded, 10 clean)

<!-- table:f1 -->
| Method | clean | blunting | fracture | double tip | debris |
|---|---|---|---|---|---|
| Official baseline | 0.439 | 0.462 | 0.182 | 0.000 | 0.167 |
| BO fusion (5B) | 0.562 | 0.421 | 0.154 | 0.222 | 0.444 |
| Stage 6A | 0.692 | 0.381 | 0.286 | 0.476 | 0.444 |
| Stage 6A + Stage 10 | 0.692 | 0.667 | 0.267 | 0.588 | 0.667 |
<!-- /table -->

Paired latency differences, scan bootstrap:

<!-- table:latency_ci -->
| Difference (lines, negative = faster) | mean | 95 % CI | faster / equal / slower |
|---|---|---|---|
| BO fusion (5B) − baseline | -44.6 | [-96.5, +3.5] | 15 / 15 / 10 |
| Stage 6A − baseline | -120.8 | [-194.9, -54.9] | 24 / 8 / 8 |
| Stage 6A − BO fusion | -76.2 | [-138.7, -28.4] | 11 faster / 0 slower |
<!-- /table -->

Stage 10 macro-F1 differences (post-validation):

<!-- table:f1_diff -->
| macro-F1 difference | estimate | 95 % CI | scans fixed / broken |
|---|---|---|---|
| Stage 10 - baseline | +0.326 | [+0.162, +0.473] | 16 / 3 |
| Stage 10 - Stage 6A | +0.120 | [-0.054, +0.301] | 12 / 6 |
<!-- /table -->

![latency vs FAR](figures/stage7_latency_vs_far.png)
![per class latency](figures/stage7_per_class.png)

## Physics and BO ablations (Stage 8, post-validation)

Stage 6 thresholds:

<!-- table:ablation_a -->
| Detector | τ | FAR | Mean | Median | valid / premature / missed | exact | macro-F1 |
|---|---|---|---|---|---|---|---|
| Official baseline | 0.4865 | 1/10 | 278.3 | 176.5 | 17 / 1 / 22 | 0 | 0.250 |
| Geometric rule alone | ≈0 | 0/10 | 289.2 | 245.0 | 12 / 0 / 28 | 12 | 0.083 |
| Baseline + geometric | 0.4865 | 1/10 | 191.1 | 109.5 | 25 / 1 / 14 | 12 | 0.249 |
| Fixed 60/40 fusion | 0.2922 | 1/10 | 241.6 | 167.5 | 24 / 2 / 14 | 0 | 0.381 |
| Fixed 60/40 + geometric | 0.2922 | 1/10 | 161.4 | 100.5 | 30 / 2 / 8 | 12 | 0.455 |
| BO fusion (5B) | 0.2511 | 1/10 | 233.7 | 162.5 | 24 / 3 / 13 | 0 | 0.361 |
| BO fusion + geometric (6A) | 0.2511 | 1/10 | 157.5 | 106.0 | 30 / 3 / 7 | 11 | 0.456 |
<!-- /table -->

![decomposition](figures/stage8_decomposition.png)

Official pooled calibration. Validation clean scans are inside the calibration set, so FAR on
them is in-sample; 20 of the pooled clean scans are fit scans and also in-sample for the models.

<!-- table:ablation_b -->
| Detector | τ | FAR | Mean | Median | valid / premature / missed | exact | macro-F1 |
|---|---|---|---|---|---|---|---|
| Official baseline | 0.5 | 1/10 | 283.2 | 184.0 | 16 / 1 / 23 | 0 | 0.251 |
| Geometric rule alone | ≈0 | 0/10 | 289.2 | 245.0 | 12 / 0 / 28 | 12 | 0.083 |
| Baseline + geometric | 0.5 | 1/10 | 191.4 | 109.5 | 25 / 1 / 14 | 12 | 0.249 |
| Fixed 60/40 fusion | 0.2922 | 1/10 | 241.6 | 167.5 | 24 / 2 / 14 | 0 | 0.381 |
| Fixed 60/40 + geometric | 0.2922 | 1/10 | 161.4 | 100.5 | 30 / 2 / 8 | 12 | 0.455 |
| BO fusion (5B) | 0.2511 | 1/10 | 233.7 | 162.5 | 24 / 3 / 13 | 0 | 0.361 |
| BO fusion + geometric (6A) | 0.2511 | 1/10 | 157.5 | 106.0 | 30 / 3 / 7 | 11 | 0.456 |
<!-- /table -->

## Synthetic typing audit (Stage 10)

600 audit scans, evaluated after freezing; official columns are development results.

<!-- table:audit -->
| Arm | audit macro-F1 [95 %] | correct among detected | clean | blunting | fracture | double tip | debris | official fit, OOF streams (development) | official dev (development) |
|---|---|---|---|---|---|---|---|---|---|
| Existing class mix | 0.438 [0.398, 0.476] | 0.454 | 0.64 | 0.40 | 0.30 | 0.36 | 0.49 | 0.402 | 0.344 |
| Change point only | 0.444 [0.404, 0.482] | 0.459 | 0.64 | 0.40 | 0.34 | 0.37 | 0.47 | 0.406 | 0.287 |
| Change point + descriptors (adopted) | 0.600 [0.551, 0.646] | 0.687 | 0.64 | 0.65 | 0.52 | 0.46 | 0.72 | 0.641 | 0.585 |
| Portable (descriptors only) | 0.604 [0.557, 0.649] | 0.692 | 0.64 | 0.68 | 0.54 | 0.46 | 0.70 | 0.690 | 0.584 |
| Descriptors at first alarm | 0.604 [0.557, 0.649] | 0.695 | 0.64 | 0.67 | 0.53 | 0.46 | 0.72 | 0.590 | 0.621 |
<!-- /table -->

## Typing figures (Stage 10)

![per class F1](figures/stage10_per_class_f1.png)
![confusion](figures/stage10_confusion.png)
![macro F1](figures/stage10_macro_f1.png)

## Development results and in-sample status

**Which official-train numbers are in-sample.** `configs/splits.json` divides the 150 train scans
into 100 fit, 25 dev and 25 calibration scans.

| Figure | Status |
|---|---|
| Bundled `models/` run on the 100 fit scans | **in-sample** for GBDT A, change-only and CUSUM; not evidence of accuracy |
| Fold models on their held-out fold (OOF base predictions) | genuinely out-of-fold for each base detector |
| Fusion (5B) and 6A figures labelled "out-of-fold" | base predictions are OOF, but weights, half-life and τ were **selected on those same scans**: policy-development results, not a clean estimate |
| Dev (25 scans) | not used to fit, but looked at repeatedly during design |
| Stage 10 "official fit" column | OOF detector streams, typing model trained on synthetic data only; the design still drew on these scans |

Stage 6A against 5B at the unchanged threshold: mean latency 149.2 against 201.8 on the fit scans
(OOF base predictions, policy selected there); 146.1 against 230.6 on dev.

**Not comparable:** TipGuard reports mean/median 162.0/50.5 lines and 2/30 false alarms on
official-train cross-validation. Different scans and protocol; do not set it against the
validation figures above.

## Unsuccessful experiments

| Tried | Outcome | Why not adopted |
|---|---|---|
| Bayesian sequential filter (Stage 4) | slower than CUSUM: +46 lines fit [+8, +84], +79 dev [+11, +157] | no better latency/false-alarm trade-off; double tip not improved |
| Local multiscale window detector (Stage 5 B) | 444 lines out of fold, 8/80 detected | suppresses drift but hardly detects damage; bounded score cannot beat clean fluctuations |
| Risk-aware BO over fusion weights (Stage 6B) | none of 64 policies reached simulated FAR ≤ 5 % (lowest 7.5 %) | the constraint cannot be met by re-weighting; the threshold from 20 clean scans is too low |
| Matched counterfactual augmentation (Stage 6C) | fresh-bank FAR 22.5 % before and after | helps the retrained component alone; fusion dilutes it |
| Blind max-type double-tip test (Stage 9) | with known lag it works (23/26); with unknown lag 28 % of healthy scans show an event | not specific, and does not separate double tip from other damage; derivation kept in [stage9_derivation.md](stage9_derivation.md) |
| Retrospective change point for typing (Stage 10) | +0.006 macro-F1 | harmless but not a source of gain |

TipGuard's own log (exp07) found that alarm-level fusion inherits the union of each component's
clean-scan peaks. The geometric rule is alarm-level fusion; it is proposed only because it has
not fired on any of the 40 public clean scans. Check this again on new negatives.
