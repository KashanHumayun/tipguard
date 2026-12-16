# Stage 6A: Physics-informed immediate degradation detection

## Summary

The reviewer's geometric rule was implemented exactly as given, as a strictly causal post-processor on the frozen Stage 5B detector. Nothing in Stage 5B was changed.

```
G(t) = max_x min(ΔH_trace(t,x), ΔH_retrace(t,x)) − pitch·cot 15°
p_new(t) = max(p_BO(t), 0.999)  if G(t) > 2 nm,  else p_BO(t)
```

The rule was frozen in `configs/stage6a_spec.json` before G was computed on any scan. The margin was fixed at 2 nm and nothing was tuned.

**Recommendation: adopt Stage 5B + geometric alarm as the primary detector.** All three conditions of the pre-declared adoption rule are met. One check has to come first, before official validation: confirm that G stays ≤ 2 nm on the 5 clean calibration scans (see "Calibration check before validation" below). That check was not run here, because Stage 6A may not read calibration data.

### Key results

**Physics checks.** The bound is exact for the official simulator's nominal tip. The official kernel's steepest row step is pitch·cot 15° to within float32 rounding. Dilation and parachuting keep the noise-free image within 3·10⁻⁶ nm of the bound.

**Nominal-tip rows.** No row comes near the alarm. These are clean scans plus the rows before onset in degraded scans, about 64,000 rows on fit and 16,000 on dev.
- Largest G: 0.70 nm on fit and 0.44 nm on dev, leaving at least 1.3 nm before the 2 nm margin.
- Firings on clean scans, before onset or during warm-up: none.
- Firings after the onset row: none. When the rule fires, it fires on the onset row and nowhere else.

**Detection at onset.** The rule fires on the onset row for 28 of 60 abrupt fitting events and 7 of 15 abrupt dev events. Together that is 35/75 (47 %), matching the reviewer's 34/72 (47 %). It never fires for gradual blunting (0/25), which is expected: blunting keeps the nominal radius on its onset row, so no rule can detect it at onset.

**OOF fitting scans** (100 scans: 80 degraded, 20 clean):

| Operating point | Mean latency (5B → 5B+G) | Change, 95 % CI | Exact onset (5B → 5B+G) | Missed (5B → 5B+G) | Clean FA | Premature |
|---|---|---|---|---|---|---|
| Unchanged τ = 0.1831 (= recalibrated k = 1) | 201.8 → 149.2 | −52.6 lines [−79.3, −28.3] | 0 → 24 | 9 → 4 | unchanged (1) | unchanged (13) |
| Recalibrated k = 0 | 225.0 → 157.7 | −67.4 lines | 0 → 24 | 11 → 4 | unchanged (0) | unchanged |

- 24 scans got faster and none got slower.
- Macro-F1 rose by 0.010 at the unchanged threshold and by 0.024 at k = 0.

**Dev** (evaluated once; already examined in earlier stages, so not independent evidence):
- Mean latency at the unchanged threshold fell from 230.6 to 146.1 lines (−84.5, 95 % CI [−167.3, −17.9]).
- Exact-onset detections rose from 0 to 6; missed scans fell from 5 to 3.
- Clean false alarms stayed at 2 of 5 and premature alarms at 1; macro-F1 rose from 0.289 to 0.325.

**Implementation checks.**
- Causality: the official `audit_causality` passes.
- Streaming: the gated runner output is bit-identical to the cached computation on all 125 fit and dev scans, and the official CLI score matches.
- Cost: the monitor adds 0.01 ms per row.
- Tests: 18 tests pass.
- Integrity: prior artifacts, the official environment, upstream and the Stage 6 freeze are all unchanged.

## 1. Assumptions checked against the official simulator

The checks are in `scripts/stage6a_physics.py` and `reports/stage6a_physics.json`. The simulator was only read and called for verification; no simulated data was used for training or evaluation.

| Assumption | Finding in the official code / data |
|---|---|
| Nominal tip | `TipState()` is a cone with half-angle 15° and a tangent spherical cap of R0 = 2 nm. The challenge spec fixes R0 = 2 nm and α = 15° for every split. All 125 fit and dev manifests have `nominal_alpha_deg` 15 and `nominal_R0_nm` 2. `nominal_alpha_deg` is also a public `scan_info` field. |
| Units | Heights, pitch and kernel are all in nm. The pitch is the public `pixel_size_nm`, which is 1 or 5 nm/px. |
| Slope bound | The kernel's largest row-to-row step is cot 15° × pitch × (1 + 1.3·10⁻⁶), at both pitches (float32 rounding). For a fixed tip, image(t) − image(t−1) ≤ the kernel's largest step, because the image is a maximum of kernel-shifted surface values. So the noise-free rise is bounded, and the bound is attained. |
| Kernel truncation | `dilate_rows` takes its half-width from `support_radius_nm`, which covers the full relief, and drops only kernel points below −relief. Those points can never be the maximum, so the bound is exact. On random cliff-and-spike test surfaces, the largest rise was bound + 2.9·10⁻⁶ nm. Forcing a truncated half-width of 2 px breaks the bound by 16.9 nm at 1 nm pitch. The official default does not truncate, but any re-implementation must keep the full support. |
| Parachuting | A running maximum along the fast axis of row-wise cot-Lipschitz terms, with a fixed drop per scan. It keeps the slow-axis bound; checked numerically for both channels (bound + 2.9·10⁻⁶ nm). |
| Channel alignment | Retrace is acquired right-to-left but stored position-aligned. On clean scan 010, the mean row correlation between channels is 0.997 at the same position and 0.757 mirrored. The column-wise min of trace and retrace is therefore valid. |
| Tip change between lines | The tip state changes at the start of a line, and each line uses only its own tip. A plateau tip introduced at row 36 of a test surface gives a rise 17.1 nm above the bound at row 36, and ≤ 10⁻⁶ nm everywhere else. |
| Background (drift, settle, tilt, bow) | The largest per-row increment over all 125 fit/dev confounder settings is 0.093 nm. |
| 1/f line offsets | These are a constant per line, so they add to every column. Using the official `_pink` generator at the largest fit/dev rms (0.30 nm), the largest row rise shared by both channels was 0.54 nm (median), 0.77 nm (99th percentile) and 0.87 nm (maximum) over 2000 simulated scans. This is the main consumer of the 2 nm margin. |
| Sensor noise | Per-pixel σ ≤ 0.15 nm, so a row difference has σ ≤ 0.21 nm. The chance that both channels exceed 1 nm at the same pixel is 1.4·10⁻¹², or about 10⁻⁶ per scan. |
| z-offsets | No fit/dev scan has a fracture `z_transient`, a debris `z_jump` or a detach, so the image never shifts as a whole between lines. |
| Post-damage tips | For fracture and double-tip kernels, the largest row step is still ≤ bound × 1.00001, because the new tip is again a cone. They can only fire on the transition row. Debris lobes are up to 3.97 × steeper, so they could fire later on steep features, but no later firing was observed. |

## 2. Implementation

The code is in `spm/geometric.py`. The official detector spec is `spm.geometric:GeometricFusionDetector`.

**Components:**
- `GeometricMonitor` keeps the previous trace and retrace rows. G(0) = −∞. Non-finite columns are ignored.
- `GeometricFusionDetector` subclasses the frozen `FusionDetector`. It calls the parent's `step`, then applies `apply(p, q, G)`.
- The cached path (`run_cached`) and the streaming path share `g_value` and `apply`. They are bit-identical on all 125 scans.

**Class probabilities on a fired row:** (1 − p_new, p_new · c_BO), where c_BO is the Stage 5B damage-class distribution, uniform if it has no damage mass. The class distribution is therefore preserved exactly, and rows where the rule does not fire are untouched. The official score takes the class from the final row, so the rule changes the predicted class only through trigger versus no trigger.

**Configuration:** `configs/stage6a_geometric.json` records the margin, score and angle, plus the SHA-256 of `configs/stage5b_policy.json`. The constructor refuses any config whose constants differ from the module's.

**Behaviour not specified by the reviewer:**
- The alarm is not latched: p falls back to the Stage 5B value on the next row. The official metric uses the first crossing, so this does not matter for scoring.
- The rule is active from row 1, including the 96 warm-up rows, as written. It never fired in warm-up.

## 3. Comparison

Full tables, including per-class and per-pitch results, are in `reports/stage6a_comparison.md` and `reports/stage6a_results.json`.

### OOF fitting set

| Operating point | Detector | τ | Clean FA | Latency mean / median | Valid / premature / missed | Exact onset | Macro-F1 |
|---|---|---|---|---|---|---|---|
| Unchanged 5B τ (= OOF k = 1) | 5B | 0.1831 | 1 | 201.8 / 128.5 | 58 / 13 / 9 | 0 | 0.392 |
| | 5B + G | 0.1831 | 1 | **149.2 / 62.0** | 63 / 13 / 4 | 24 | 0.402 |
| Recalibrated k = 0 | 5B | 0.2011 | 0 | 225.0 / 139.5 | 56 / 13 / 11 | 0 | 0.385 |
| | 5B + G | 0.2011 | 0 | **157.7 / 72.5** | 63 / 13 / 4 | 24 | 0.409 |
| Stage 6 τ (reference only) | 5B | 0.2511 | 0 | 256.1 / 164.0 | 52 / 9 / 19 | 0 | 0.364 |
| | 5B + G | 0.2511 | 0 | **176.7 / 74.5** | 60 / 9 / 11 | 25 | 0.381 |

**Recalibration leaves thresholds unchanged.** The rule never fires on a fitting-clean scan, so every clean-scan peak is identical with and without it. The k = 0 and k = 1 thresholds are therefore the same for both detectors: the two "matched" operating points are the same thresholds.

**Paired bootstrap** (5B + G minus 5B; resampled by sample group):
- Unchanged threshold: −52.6 lines [−79.3, −28.3]; macro-F1 +0.010 [+0.002, +0.024].
- k = 0: −67.4 lines [−102.8, −35.8]; macro-F1 +0.024 [+0.004, +0.055].
- In both cases, 24 scans got faster, 56 were unchanged and 0 got slower.

**What changed:**
- 19 already-valid detections moved earlier, by 30–392 lines, to the exact onset row.
- 5 missed scans became exact-onset detections, saving 147–692 lines each.

**Where the rule fired but nothing changed.** The rule fired on 4 more scans (007, 101, 124 and 129) where Stage 5B had already alarmed before onset. Those stay premature. The rule cannot create a premature alarm, and it cannot repair one either.

Per class, unchanged threshold:

| Class | 5B latency mean / median (valid/premature/missed) | 5B + G | Exact onset |
|---|---|---|---|
| Gradual blunting | 188 / 98 (18/1/1) | identical | 0 |
| Abrupt fracture | 201 / 133 (13/6/1) | **140 / 44** (14/6/0) | 7 |
| Double tip | 289 / 249 (10/3/7) | **178 / 118** (14/3/3) | 6 |
| Debris pickup | 129 / 70 (17/3/0) | **91 / 0** (17/3/0) | 11 |

**Per-class F1:**
- The clean-class F1 rose from 0.79 to 0.88, because fewer degraded scans are called clean.
- The damage-class F1 values moved by at most 0.02 (fracture 0.37 → 0.35, double tip 0.32 → 0.31, debris 0.35 → 0.34). Previously missed scans now take the Stage 5B final-row class, which is not always right.

**Per pitch (unchanged threshold):**
- 1 nm: latency 271.5 → 200.2.
- 5 nm: latency 132.0 → 98.2.

### Dev, evaluated once

Thresholds come from OOF; nothing was recalibrated on dev.

| Operating point | Detector | Clean FA | Latency mean / median | Valid / premature / missed | Exact onset | Macro-F1 |
|---|---|---|---|---|---|---|
| Unchanged τ 0.1831 | 5B | 2 | 230.6 / 175.5 | 14 / 1 / 5 | 0 | 0.289 |
| | 5B + G | 2 | **146.1 / 75.5** | 16 / 1 / 3 | 6 | 0.325 |
| OOF k = 0 τ 0.2011 | 5B | 1 | 249.8 / 183.0 | 13 / 1 / 6 | 0 | 0.277 |
| | 5B + G | 1 | **152.8 / 82.0** | 16 / 1 / 3 | 6 | 0.356 |
| Stage 6 τ (reference) | 5B | 1 | 295.1 / 249.0 | 12 / 0 / 8 | 0 | 0.269 |
| | 5B + G | 1 | **185.8 / 84.5** | 15 / 0 / 5 | 7 | 0.344 |

**Paired change at the unchanged threshold:** −84.5 lines [−167.3, −17.9]; 6 scans faster and 0 slower.

**Clean false alarms are unchanged.** The two dev clean false alarms (scans 091 and 120) come from Stage 5B itself. G stays at or below 0.44 nm on every dev nominal row.

**Dev firings.** The rule fired at onset on 7 dev scans:
- fracture: 2 of 5;
- double tip: 2 of 5;
- debris: 3 of 5.

One of these (scan 087) was already premature under Stage 5B, so it did not change.

## 4. False-alarm sources

The analysis is in `g_diagnostics` of `reports/stage6a_results.json` and figure `stage6a_geometry.png`.

**Margin left.** Over fit nominal rows:
- At 1 nm pitch, G has a maximum of 0.70 nm, a 99.9th percentile of 0.28 nm and a median of −3.34 nm.
- At 5 nm pitch, the maximum is 0.37 nm.
- Only 0.7 % of 1 nm rows and 0.07 % of 5 nm rows have G > 0. That is, only those rows rise faster than the noise-free bound at all.

**Correlation with confounders.** Spearman rank correlation of each scan's largest nominal G with:

| Factor | Correlation |
|---|---|
| Line noise | 0.12 |
| Sensor noise | 0.02 |
| Drift and settle | 0.01 |
| Parachute drop | −0.49 |
| Pitch | −0.63 |

**What drives the largest values.** They come from 1 nm scans with steep relief. Such scans sit at G ≈ 0, with the surface rising at the cone slope, and 1/f line offsets then add up to about 0.6 nm. Measurement offsets, noise and drift each add less than 1 nm. Within the simulator's confounder ranges, none of them can reach the 2 nm margin.

**By source:**

| Source | Largest nominal G |
|---|---|
| Analytic | 0.70 nm |
| afMLevel | 0.60 nm |
| SimuScan | 0.11 nm |

**Surface changes.** The surface is static in the simulator. A real sample change, such as a particle moved by the tip or contamination, is outside this model and is not tested here.

## 5. Threshold calibration and the 0.999 score

**The 0.999 score stays effective.** The Stage 5B output is capped at sigmoid(4) = 0.98201. So 0.999 always dominates, and it lies above every threshold used here (largest 0.2511).

**Calibration is unchanged as long as no clean scan fires.** No fitting-clean scan fires, so recalibration yields exactly the Stage 5B thresholds. The 0.999 score therefore stays above the alarm threshold after calibration.

**Risk if a clean calibration scan fires.** Its peak would become 0.999, and the k = 0 threshold would rise above 0.999. That would switch off both the geometric alarm and Stage 5B: a fragile failure mode. Two consequences follow:
- Before official validation, compute G on the 5 clean calibration scans. If none exceeds 2 nm, the Stage 6 policy threshold of 0.2511 carries over unchanged to 5B + G.
- If any does fire, do not adopt the extension. Keep Stage 5B with its Stage 6 threshold.

This check was not run, because Stage 6A may not read calibration data.

**Class probabilities stay consistent** (checked on all 125 scans):
- they sum to 1;
- the clean-class probability equals 1 − p;
- p never falls below the Stage 5B value;
- on fired rows the damage-class distribution is unchanged;
- unfired rows are bit-identical to Stage 5B.

## 6. Causality, streaming and reproducibility

- **Causality:** G(t) uses only rows t and t − 1, and the monitor holds no other state. The official `harness.audit_causality` passes on a dev scan that fires at onset, with cuts at 1, 95, 96, onset − 1, onset and onset + 1. G computed on a scan truncated just after onset equals G computed on the full scan.
- **Streaming:** the official gated runner (4 workers) was bit-identical to cached inference on 25/25 dev and 100/100 fit scans. The official `score.py score` CLI on dev matches our metrics exactly.
- **State and metadata:** each scan starts from fresh state (interleaving two detectors gives the same outputs). Prohibited metadata (scan_id, onset, class, n_lines) has no effect on the outputs.
- **Cost:** on one core, the full detector takes 3.65 ms per row at 1 nm and 8.51 ms per row at 5 nm. The monitor's share is 0.010 ms per row.
- **Reproducibility:** the rule has no randomness or fitted parameter. Stored G values reproduce exactly from the raw rows.

## 7. Adoption rule (pre-declared) and recommendation

| Criterion (from `configs/stage6a_spec.json`) | Result |
|---|---|
| No firing on the 20 fitting-clean scans or on any nominal-tip row of the degraded fitting scans | Met: 0 firings; largest G 0.70 nm |
| OOF mean latency lower at the unchanged threshold, k = 0 and k = 1 | Met: −52.6, −67.4 and −52.6 lines |
| Dev: no added clean false alarm or premature alarm | Met: 2 → 2 and 1 → 1 |

**Recommendation: adopt**, subject to one condition. Before `stage6_validate.py --execute` is run, confirm that G ≤ 2 nm on the 5 clean calibration scans. Then use 5B + G with the Stage 6 policy threshold (0.2511), keeping change-only as the fallback as before.

**Evidence for adoption:**
- The rule gives large, one-directional latency reductions: no scan got slower.
- It detected 24 OOF and 6 dev events on the exact onset row, where Stage 5B detected none.
- It added no clean false alarms and no premature alarms.
- It has no fitted parameters and costs almost nothing to run.

**Limits on how far to trust the result:**
- *It rests on the simulator.* The rule is exact for this simulator's imaging model, and its 2 nm margin was checked against this simulator's confounder ranges. Real instruments have artifacts the simulator does not model, such as line jumps, feedback ringing, spike noise and sample changes. Those could exceed 2 nm. If the hidden test stays within the published generator, this does not apply.
- *It helps abrupt classes only.* It does nothing for gradual blunting, and only about half of abrupt events produce a > 2 nm rise. A rise that large needs enough relief under the changed part of the tip.
- *The evidence is not independent.* The dev data were examined in earlier stages. The fitting data are the same 100 scans used to build Stage 5B; the rule itself was not fitted on them.
- *The headline premature and false-alarm counts are unchanged, not improved.* Stage 5B's 13 OOF premature alarms and its 2 dev clean false alarms remain.

## Deliverables

| Item | Path |
|---|---|
| Frozen protocol / detector config | `configs/stage6a_spec.json`, `configs/stage6a_geometric.json` |
| Implementation | `spm/geometric.py` |
| Physics verification | `scripts/stage6a_physics.py`, `reports/stage6a_physics.json` |
| G on fit/dev | `scripts/stage6a_compute.py`, `runs/stage6a/g/`, `reports/stage6a_g_summary.json` |
| Comparison | `scripts/stage6a_evaluate.py`, `reports/stage6a_results.json`, `reports/stage6a_comparison.md`, `runs/stage6a/extension/{oof,dev}/` |
| Streaming / CLI / timing | `scripts/stage6a_stream.py`, `reports/stage6a_stream.json`, `runs/stage6a/official_{dev,fit}/` |
| Figures | `reports/figures/stage6a_geometry.png`, `reports/figures/stage6a_trajectories.png` (`scripts/stage6a_plots.py`) |
| Tests | `tests/test_stage6a.py` (18 tests, official env, 28 s), `logs/stage6a_tests.log` |
| Integrity | `logs/stage6a_prior_artifacts_sha256_before_filtered.txt` (3,358 files unchanged), `logs/stage6a_official_env_before.txt` |

**Integrity notes:**
- The snapshot `logs/stage6a_prior_artifacts_sha256_before.txt` had listed itself while it was being written. The filtered copy drops that one line.
- The official environment, upstream hashes and the Stage 6 freeze (`verify_frozen`) are unchanged.
- `tmp/` is empty and no `__pycache__` directories remain.

**Data access:**
- No calibration, validation or hidden-test scan was read. `stage6_validate.py` was not run, and no `runs/validation` exists.
- No risk-aware BO, no simulator augmentation and no margin tuning were done.

Stage 6A is complete; stopping for review.
