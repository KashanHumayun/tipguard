# Stage 6C: Matched counterfactual simulator augmentation

## Summary

**Recommendation: do not adopt Stage 6C. Keep Stage 6A as primary (and change-only GBDT as fallback).** The pre-declared rule (`configs/stage6c_spec.json`) requires a material false-alarm improvement at the official-rule operating point τ₁, and that did not happen:

| Simulated clean FAR at each detector's own τ₁ | Stage 6A | Stage 6C | alarm only 6A / only 6C | exact McNemar p |
|---|---|---|---|---|
| Fresh audit bank (120 new scans) | 27/120 = 22.5 % | 27/120 = 22.5 % | 4 / 4 | 1.00 |
| Stage 6B optimisation bank (120) | 35/120 = 29.2 % | 38/120 = 31.7 % | 2 / 5 | 0.45 |

Detection performance was not sacrificed. It improved slightly, mostly not significantly:
- OOF latency at τ₁: 140.3 against 149.2 (−8.9 rows [−32.8, +17.0]).
- OOF macro-F1: 0.470 against 0.402 (+0.068 [+0.006, +0.135]).
- Dev at τ₁: 141.0 against 146.1 rows; clean false alarms 1/5 against 2/5; macro-F1 0.413 against 0.325.

The rule's latency and dev checks pass, but all three false-alarm checks fail.

**The augmentation works at the component level, but fusion dilutes it.** The retrained change-only GBDT on its own, at its own OOF τ₁:
- false alarms fall from 19 to 12 of 120 on the audit bank, and from 27 to 17 on the optimisation bank;
- OOF premature alarms fall from 15 to 7, while latency goes from 242.3 to 236.6.

The fused detector keeps the unchanged GBDT A and CUSUM components (together 53 % of the weight). In Stage 6B they responded to the same clean surfaces, and they still trigger the fused false alarms.

**The one significant fused-level gain is a threshold-placement effect.** At τ₀, the fresh audit FAR halves: 22 → 11 of 120, McNemar p = 0.003. But Stage 6C's τ₀ is set by a single fitting-clean pores scan (#123), whose OOF peak 0.241 lies far above the next clean peak, 0.177. At a matched simulated FAR (6 of 120 optimisation-bank alarms), Stage 6C is slower than Stage 6A: OOF latency 188.9 against 177.2. In the threshold sweep, Stage 6C is better only between about 10 % and 30 % simulated FAR, not near 5 %.

## 1. Matched counterfactual pairs

The pairs were generated with `scripts/stage6c_simulate.py`; provenance is in `reports/stage6c_pairs.json`.

**Simulator.** The official `upstream/code/simulator` was used unchanged: `generate_surface`, the official degradation sampler `sample_tip_schedule`, and `simulate_scan`.

**Verification** (`reports/stage6c_sim_verification.json`):
- 85 degraded analytic fit/dev scans of all four damage classes were regenerated from their manifests. 82 are bit-identical. The other 3 differ in a single row by at most 9·10⁻¹³ nm, which is floating-point summation order.
- `features.extract_scan` reproduces the cached features exactly.

**Design.** 12 pairs per damage class, 48 in total:
- 32 pairs at 1 nm and 16 at 5 nm.
- 24 of the 48 are 1 nm linear fibres or bacteria.
- All six surface families and every class × pitch cell are covered.
- Confounders come from a Latin hypercube over the official ranges; line rate follows the official rule.

**Matching.** Within each pair, the surface, scan seed (noise realisation), confounders and line rate are identical; only the tip schedule differs. For all 48 pairs:
- pre-onset rows are bit-identical in both channels;
- pre-onset features are bit-identical.

**Independence:**
- 144 distinct seeds (SeedSequence spawn key 3), with no collision with fit/dev manifest seeds or Stage 6B bank seeds.
- Unique surfaces, none equal to a fit/dev surface or to a Stage 6B bank surface.

**Spec amendment** (recorded in the spec before any model was trained). The official sampler sometimes draws damage that leaves rows unchanged:
- blunting keeps R0 on its onset row;
- in pair 25, a second apex never touches the sample, so the whole post-onset scan equals the clean one.

Those 1,942 rows would be exact duplicates of clean-partner rows with contradictory labels. They are dropped, under the same "no duplicated identical observations" rule as the pre-onset rows.

## 2. Retraining

The code is in `scripts/stage6c_train.py` (ml-env) and `scripts/stage6c_common.py`.

**Model.** Only the change-only GBDT was retrained. It uses the same 88 features, the same Stage 5 hyperparameters and the same seed. Persistence stays at 1.

**Training rows and weights:**
- Original rows keep exactly their Stage 5 weights (tested).
- Synthetic clean partners contribute rows 96 onwards.
- Synthetic degraded scans contribute only rows from onset on that differ from the clean partner.
- Per class, synthetic weights are rescaled so that 25 % of each class's weight is synthetic and 75 % original. This holds to 10⁻¹² in all six models.

Rows in the full model:

| Class | Original rows | Synthetic rows |
|---|---|---|
| Clean | 54,014 | 44,544 |
| Blunting | 10,126 | 5,710 |
| Fracture | 8,965 | 6,229 |
| Double tip | 9,210 | 4,669 |
| Debris | 10,485 | 5,594 |

**Folds.** The existing five grouped folds are used. Fold model k trains on the original scans of the other four folds plus all 48 pairs. The pairs are fresh surfaces outside every fold, so the OOF predictions are valid. No fold model saw its own fold (tested).

**Reproducibility.** numpy inference matches sklearn to 10⁻¹⁵. Retraining fold 0 reproduces the model bit-identically.

**Freezing** (`scripts/stage6c_freeze.py`, `configs/stage6c_frozen.json`), from OOF fitting evidence only:
- New change-only centre: 0.8293, from the official rule on the OOF fitting-clean peaks; previously 0.8605.
- Fused thresholds: τ₀ = 0.2408 and τ₁ = 0.1773; Stage 6A's are 0.2011 and 0.1831.
- Fusion weights, half-life, GBDT A, CUSUM, their centres and the geometric alarm are unchanged.
- The detector is `spm.augmented:AugmentedGeometricDetector`, configured by `configs/stage6c_policy.json`.
- The candidate was frozen before dev or any simulation bank was scored with it.

## 3. Results

Full tables are in `reports/stage6c_comparison.md` and `reports/stage6c_results.json`. Matched empirical operating points means each detector at its own τ₀ and τ₁, letting 0 and 1 of the 20 fitting-clean OOF peaks alarm; the thresholds are applied unchanged to dev and to the simulation banks.

### Simulated clean FAR

| Bank | τ | Stage 6A | Stage 6C | only 6A / only 6C | McNemar p |
|---|---|---|---|---|---|
| Fresh audit | τ₁ | 27/120 = 22.5 % [15.9, 30.8] | 27/120 = 22.5 % [15.9, 30.8] | 4 / 4 | 1.00 |
| Fresh audit | τ₀ | 22/120 = 18.3 % [12.4, 26.2] | 11/120 = 9.2 % [5.2, 15.7] | 12 / 1 | 0.003 |
| Optimisation | τ₁ | 35/120 = 29.2 % | 38/120 = 31.7 % | 2 / 5 | 0.45 |
| Optimisation | τ₀ | 30/120 = 25.0 % | 25/120 = 20.8 % | 7 / 2 | 0.18 |

**Audit bank.** It was generated fresh: spawn key 2, 120 scans, with no surface shared with any earlier bank, pair or fit/dev scan. It was scored once, after freezing.

**Optimisation bank.** It was regenerated bit-exactly, and its Stage 6B base outputs are identical.

**Where the remaining false alarms occur:**
- 1 nm bacteria and linear fibres still dominate.
- At τ₀ on the audit bank, Stage 6C reduces linear-fibre alarms from 5 to 1 and bacteria alarms from 9 to 5.
- At τ₁ the per-family counts barely change.

### OOF fitting scans (100)

| Detector | τ | Clean FA | Latency mean / median | Valid / premature / missed | Exact onset | Macro-F1 |
|---|---|---|---|---|---|---|
| Stage 6A | τ₀ | 0 | 157.7 / 72.5 | 63 / 13 / 4 | 24 | 0.409 |
| Stage 6A | τ₁ | 1 | 149.2 / 62.0 | 63 / 13 / 4 | 24 | 0.402 |
| Stage 6C | τ₀ | 0 | 152.2 / 81.0 | 65 / 6 / 9 | 25 | 0.445 |
| Stage 6C | τ₁ | 1 | 140.3 / 70.5 | 64 / 12 / 4 | 24 | 0.470 |

Per class at τ₁ (mean latency, 6A → 6C):

| Class | Stage 6A | Stage 6C |
|---|---|---|
| Blunting | 188 | 176 |
| Fracture | 140 | 124 |
| Double tip | 178 | 157 |
| Debris | 91 | 105 |

Paired differences, 6C − 6A (grouped bootstrap):

| Threshold | Latency difference [95 %] | Macro-F1 difference [95 %] |
|---|---|---|
| τ₀ | −5.5 [−25.7, +12.1] | +0.037 [−0.040, +0.115] |
| τ₁ | −8.9 [−32.8, +17.0] | +0.068 [+0.006, +0.135] |

### Dev (25 scans, evaluated once; not independent)

| Detector | τ | Clean FA (of 5) | Latency mean / median | Valid / premature / missed | Macro-F1 |
|---|---|---|---|---|---|
| Stage 6A | τ₀ | 1 | 152.8 / 82.0 | 16 / 1 / 3 | 0.356 |
| Stage 6A | τ₁ | 2 | 146.1 / 75.5 | 16 / 1 / 3 | 0.325 |
| Stage 6C | τ₀ | 1 | 163.5 / 87.5 | 16 / 0 / 4 | 0.410 |
| Stage 6C | τ₁ | 1 | 141.0 / 91.0 | 16 / 1 / 3 | 0.413 |

None of the dev paired differences is significant: latency at τ₁ −5.0 [−32.4, +22.1] rows.

### Change-only component alone (own OOF thresholds)

| Model | τ | OOF latency (premature / missed) | Dev latency (clean FA, premature) | Optimisation-bank FAR | Audit FAR |
|---|---|---|---|---|---|
| Change-only (Stage 5) | τ₁ = 0.8605 | 242.3 (15 / 15) | 269.1 (1, 1) | 27/120 | 19/120 |
| Augmented | τ₁ = 0.8293 | 236.6 (7 / 22) | 247.1 (1, 0) | 17/120 | 12/120 |
| Change-only (Stage 5) | τ₀ = 0.9499 | 327.9 (3 / 42) | 337.8 (0, 0) | 4/120 | 5/120 |
| Augmented | τ₀ = 0.8368 | 251.8 (7 / 24) | 249.9 (1, 0) | 14/120 | 11/120 |

### Matched simulated FAR (diagnostic, not used for adoption)

The threshold is set so that 6 of the 120 optimisation-bank scans alarm:

| Detector | τ | OOF latency | Valid / premature / missed | Audit alarms |
|---|---|---|---|---|
| Stage 6A | 0.357 | 177.2 | 61 / 1 / 18 | 4/120 |
| Stage 6C | 0.336 | 188.9 | 56 / 3 / 21 | 3/120 |

Figures:
- `reports/figures/stage6c_false_alarms.png`: FAR with Wilson intervals, audit alarms by family and pitch, and paired clean peaks.
- `reports/figures/stage6c_tradeoff.png`: latency against simulated FAR for a threshold sweep, and per-class latency.

## 4. Adoption (pre-declared rule)

| Criterion | Result |
|---|---|
| Audit FAR at τ₁ at least 8 points lower | **no** (22.5 % → 22.5 %) |
| Audit McNemar p < 0.05 at τ₁ | **no** (p = 1.00) |
| Optimisation-bank FAR at τ₁ lower | **no** (29.2 % → 31.7 %) |
| OOF latency at τ₀ / τ₁ at most 10 rows higher | yes (−5.5 / −8.9) |
| Dev at τ₁: no added clean false alarm or premature alarm | yes (2 → 1 and 1 → 1) |

**Decision: retain Stage 6A.**

## 5. Interpretation and possible next steps (for review, not executed)

**Why the component gain doesn't carry through.** Augmentation made the change-only model itself more robust to 1 nm fibre and bacteria surfaces. In the fusion, though, the unchanged GBDT A (weight 0.15) and CUSUM (weight 0.38) still respond to those surfaces. And the fused threshold is still set by 20 fitting-clean scans. That threshold now sits even lower relative to fresh clean scans (τ₁ 0.177), so the operating point is no more conservative. This is the common-mode behaviour Stage 6B found.

**Options, each needing your approval:**
- *(a)* Apply the same augmentation to GBDT A, and make CUSUM's reference robust to those surfaces.
- *(b)* Combine augmentation with threshold calibration on simulated clean scans. The augmented model's advantage appears at moderate FAR, which suggests the two may complement each other.
- *(c)* Re-optimise fusion weights for the augmented component. This would require a search, which was not done here.

**The Stage 6B finding still holds.** Stage 6A at OOF-derived thresholds has a simulated clean FAR of about 22–29 %. This should be expected before official validation.

## Verification

- **Stage 6C tests:** `tests/test_stage6c.py` has 16 tests (official env, 16 s); all pass (`logs/stage6c_tests.log`). They cover:
  - pair design and coverage;
  - matching, independence and simulator verification;
  - bit-exact regeneration of a pair and its features;
  - the exact 75/25 weight split;
  - original training rows unchanged;
  - no duplicated pair rows;
  - valid folds and the 88-feature restriction;
  - OOF reproduction;
  - frozen configs and thresholds;
  - official-metric consistency;
  - the adoption rule;
  - bank regeneration and independence;
  - the official runner and CLI;
  - the causality audit;
  - data exclusion.
- **Earlier suites:** the Stage 6A and Stage 6B tests still pass (36 tests).
- **Streaming** (`reports/stage6c_stream.json`):
  - The official gated runner output is identical to cached inference on 25/25 dev scans, and the official CLI score matches.
  - Streaming peaks on two regenerated audit scans are identical to the cached peaks.
  - Single-core cost: 3.5 ms per row at 1 nm and 7.8 ms per row at 5 nm.
- **Reproducibility:** the fold-0 model retrains bit-identically. Simulations regenerate from their provenance.
- **Earlier work unchanged:** all 4,287 prior files (`logs/stage6c_prior_artifacts_sha256_before.txt`), the official environment, upstream hashes and the Stage 6 freeze are unchanged.
- **Housekeeping:** `tmp/` is empty and no `__pycache__` directories remain. CPU only, at most 4 workers.
- **Data access:**
  - No calibration-scan outcome was used.
  - No official validation or hidden-test data was accessed, and `stage6_validate.py` was not run.
  - No BO or other search was performed, and the 2 nm margin is unchanged.

## Deliverables

| Item | Path |
|---|---|
| Frozen protocol (with amendment) | `configs/stage6c_spec.json` |
| Frozen candidate | `configs/stage6c_frozen.json`, `configs/stage6c_policy.json`, `configs/stage6c_changeonly_aug.json`, `models/stage6c_changeonly_aug{,_fold0-4}.npz` |
| Implementation | `spm/augmented.py`, `scripts/stage6c_{common,simulate,train,freeze,evaluate,stream,plots}.py` |
| Simulation provenance | `reports/stage6c_pairs.json`, `reports/stage6c_bank_{optimisation,audit2}.json`, `reports/stage6c_sim_verification.json`, `runs/stage6c/{pairs,sim}/` |
| Predictions | `runs/stage6c/changeonly_aug/{oof,fit,dev}/`, `runs/stage6c/fused/`, `runs/stage6c/official_dev/` |
| Results | `reports/stage6c_results.json`, `reports/stage6c_comparison.md`, `reports/stage6c_training.json`, `reports/stage6c_stream.json` |
| Figures | `reports/figures/stage6c_false_alarms.png`, `reports/figures/stage6c_tradeoff.png` |
| Tests and logs | `tests/test_stage6c.py`, `logs/stage6c_*.log` |

Stage 6C is complete; stopping for review.
