# EXP03: one-sided tip bounds, a fixed clean reference, CUSUM and a learned evidence model (TRAIN only)

**Scope.** All results here are on TRAIN data only. Val and hidden data were never read.

**Folds.** Identical to exp01 and to `src/evaluation/cv_eval.py` (150/150 scans match).

**Provenance.** Every number below is copied from:
- `results/metrics/exp03_cv_{bounds,hgb,veto_ensemble}.json` (nested-τ protocol);
- `results/metrics/leaderboard/exp03_*.json` (shared-harness protocol).

## Pipeline

| Step | Script | Output |
|---|---|---|
| Per-line bounds for 150 train scans | `compute_bounds.py` | `data/processed/exp03/bounds_train/` |
| D1/D2/D2c bound-CUSUMs, settings A/B/C (pre-declared in `config.json`) | `cv_bounds.py` | `results/metrics/exp03_cv_bounds*` |
| D3: HistGradientBoosting per-line evidence → LLR-CUSUM, nested τ | `d3_features.py`, `cv_hgb.py` | `results/metrics/exp03_cv_hgb.json` |
| Certificate veto; D4 OR-ensemble with the baseline | `cv_veto_ensemble.py` | `results/metrics/exp03_cv_veto_ensemble.json` |
| Shared leaderboard and per-line p_deg for 150 scans | `register_leaderboard.py` | `results/metrics/leaderboard/exp03_*`, `data/processed/exp03/pdeg_*.npz`, `docs/leaderboard.md` |
| Deliverable Detector: stream ≡ batch check, official causality audit, ms/line | `train_final_and_audit.py` | `src/models/tipguard_d3.py`, `data/processed/exp03/audit_log.txt` |
| Figures | `plots.py` | `results/figures/exp03_{trajectories_vs_baseline,latency_cdf,clean_scans_setting_tau}.png` |

**Library code**
- `src/features/tip_bounds.py`: the new flank bound.
- `src/models/tipbound_cusum.py`: the bound-CUSUM detectors.
- `src/models/tipguard_d3.py`: the official Detector class.
- `tests/test_tip_bounds.py`: 10 tests, all passing.

## The flank bound (new)

**Physical basis.** At a 2-D local maximum of the image, the tip touches the surface with its apex. Every image drop at lateral distance r is then ≤ t_R(r), the height of the nominal sphere-capped cone (α = 15°).

**From drops to a bound.**
- Inverting t_R gives an upper bound on the tip radius R for each certified top.
- The line value is the 2nd-smallest bound among that line's certified tops.
- Requiring a 2-D maximum (row y−d is certified using rows y−2d…y) stops off-centre slices of compact features from looking sharper than the tip.

**Tests.**
- Noise-free simulator tests pass with tolerance 0.9–1.1× the true R (upper limit 1.7× for R = 2 nm).
- Point spikes are never certified sharper than the tip.
- The stream is causal against decoy future rows.

**Tuning and accuracy.** Smoothing (3 samples at 1 nm/px) and a 6σ margin were chosen on simulator scans only. With the official confounders, the bound reads as follows:

| True R (nm) | 2 | 5 | 10 | 20 | 35 |
|---|---:|---:|---:|---:|---:|
| Bound at 1 nm/px | 3.3 | 6.2 | 10.2 | 19.9 | 34.9 |
| Bound at 5 nm/px | 3.3 | 5.3 | 10.3 | 22.0 | 38.5 |

**Bug fixed mid-experiment.**
- The fault: for cone-regime drops, the inversion could pick the spurious root of the sphere formula. Bounds came out too blunt, with a false 6–7 nm floor at 5 nm/px.
- The fix: a cap-depth check.
- Consequences: all results were regenerated after the fix, and the veto threshold R_veto was updated to 3.5 nm. Both changes are logged in `config.json` under `bug_fix_log`.

**How the bounds behave on the data.**
- On clean scans, the bound's post/reference ratio has median ≈ 1.0. It exceeds 1.5 in 7 % of 1 nm/px scans and in 0 % of 5 nm/px scans.
- Blunting, fracture and debris raise the ratio by 1.6–3.2×.
- Double tips leave it at ≈ 1.0, which is expected because the main apex stays sharp.

## Results: train 5-fold CV, identical folds

**Two τ protocols**
- **Nested τ:** τ is calibrated on inner out-of-fold scores of the training-fold clean scans. This is stricter.
- **Harness τ:** the `cv_eval` protocol.
- D1/D2/D2c are untrained, so both protocols give identical numbers for them.

**Bootstrap.** Paired, 2000 resamples. Δ is the change in mean latency relative to the baseline; negative is better.

**Table abbreviations:** "valid / prem / missed" = valid / premature / missed detections; "mean / med" = mean / median latency in lines.

| Detector | τ | FAR | valid / prem / missed | mean / med | Δ mean [95 % CI] |
|---|---|---:|---|---|---|
| Official baseline | — | 2/30 | 50 / 13 / 57 | 321.2 / 232.0 | — |
| D1 certificate, A (per-line) | both | 3/30 | 46 / 8 / 66 | 333.2 / 257.5 | +11.9 [−6.6, +31.3] |
| D1, B / C (windowed) | both | 3/30 | 43/4/73, 45/4/71 | 381.1, 361.0 | CIs exclude 0 on the worse side |
| D2 flank, A | both | 2/30 | 47 / 5 / 68 | 346.0 / 275.5 | +24.7 [−5.2, +56.5] |
| D2c combined, A (best bound-only) | both | 3/30 | 51 / 11 / 58 | 325.6 / 263.5 | +4.3 [−17.7, +26.5] |
| D2c, B / C | both | 3/30 | 47/4/69, 47/5/68 | 375.6, 353.0 | worse |
| D2c + certificate veto (reset or half) | both | 3/30 | 51 / 11 / 58 | 325.6 / 263.5 | identical to D2c: the veto never fires |
| **D3, k = 2** | nested | **0/30** | 73 / 10 / 37 | 222.4 / 106.5 | **−98.8 [−141.5, −58.8]** |
| D3, k = 3 | nested | 0/30 | 71 / 9 / 40 | 226.0 / 116.5 | −95.2 [−139.6, −55.7] |
| D3, k = 1 | nested | 1/30 | 73 / 16 / 31 | 221.2 / 111.0 | [−144.9, −56.5] |
| D3 k = 3 + veto (½ evidence) | nested | 0/30 | 68 / 9 / 43 | 234.3 / 129.5 | −86.9 [−128.2, −49.9] |
| D4 = D3 k = 3 OR baseline | nested | 1/30 | 69 / 18 / 33 | 228.6 / 133.0 | −92.7 [−132.1, −59.9] |
| **D3, k = 2** | harness | 2/30 | **80 / 18 / 22** | **194.7 / 91.0** | **−126.6 [−169.6, −85.0]** |
| D3, k = 3 | harness | 2/30 | 77 / 15 / 28 | 200.6 / 81.5 | −120.7 [−164.8, −77.4] |
| D3, k = 1 | harness | 3/30 | 78 / 21 / 21 | 207.3 / 98.5 | −114.0 [−157.1, −71.9] |
| D4 | harness | 2/30 | 71 / 19 / 30 | 221.4 / 127.5 | −99.9 [−137.4, −68.4] |

### D3 k = 3 (nested τ) against the baseline, by class

| Class | D3 mean latency | Baseline mean latency | D3 valid | Baseline valid |
|---|---:|---:|---:|---:|
| Blunting | 198 | 210 | 21 | 20 |
| Fracture | 196 | 324 | 18 | 12 |
| Double tip | 357 | 504 | 10 | 0 |
| Debris | 153 | 248 | 22 | 18 |

### By pitch

- **5 nm/px:**
  - Nested τ, D3 k = 3: mean latency 150 vs 310 for the baseline; 46 of 60 degraded scans valid vs 31.
  - Harness τ, D3 k = 2: median 30 lines vs 168.5.
- **1 nm/px:** nested τ, D3 k = 3: mean 302 vs 332. The gain here is small, and its significance was not tested separately.

### By scene source (harness τ, D3 k = 2 vs baseline, mean latency)

| Source | Scans | D3 k = 2 | Baseline |
|---|---:|---:|---:|
| analytic | 132 | 170 | 312 |
| afMLevel | 10 | 468 | 479 |
| SimuScan | 8 | 248 | 287 |

- On SimuScan, D3 has 4 premature detections vs 0 for the baseline.
- **The gain comes almost entirely from analytic scenes.**

### Which clean scans set τ

- **D3:** scan_train_049 (linear_fibers, 5 nm/px) and scan_train_099 (pores, 5 nm/px), both as isolated spikes.
- **Bound-CUSUMs:** clean peaks reach about 16 at 5 nm/px but 83–129 at 1 nm/px. The single τ is therefore set by 1 nm/px fibre and bead scenes: scan_train_032, scan_train_043 and scan_train_069. See `exp03_clean_scans_setting_tau.png`.

### Deliverable checks

**Equivalence.** `TipGuardD3` streaming matches the batch pipeline exactly (max |Δp| = 0) on two scans:
- scan_train_000 (class 4, 1 nm/px);
- scan_train_017 (class 1, 5 nm/px).

**Causality.** The official `harness.run_scan` + `audit_causality` check, with decoy rows after the cut at line 450, **passed on 3 train scans:** scan_train_000, scan_train_017 and scan_train_010.

**Runtime.** Measured on the M5 while other agents were running, so these are upper bounds.

| Component | 1 nm/px | 5 nm/px |
|---|---:|---:|
| D3 streaming (total) | 38.2 ms/line | 31.2 ms/line |
| Certificate | 2.5 ms/line | 16.1 ms/line |
| Flank bound | 1.5 ms/line | 1.1 ms/line |
| exp01 features | 3.1 ms/line | 2.6 ms/line |

## What worked and what failed

**Worked**
- **Supervised per-line evidence accumulated by an LLR-CUSUM** from the fixed reference (lines 0–102) is the only exp03 detector that beats the baseline.
- The result holds under both τ protocols. All D3 confidence intervals exclude 0.
- Pooled FAR is ≤ 2/30 for k = 2 and k = 3.

**Failed**
- **Bound-only CUSUMs (D1/D2/D2c) do not beat the baseline.** All CIs for setting A include 0, and settings B/C are worse.
  - A few 1 nm/px clean scenes accumulate evidence and set τ.
  - **Fractures with a flat (chisel) apex are structurally weak** for apex-drop bounds and for the certificate; a flat-top-width feature would be needed.
- **The certificate veto** never fires on D2c. On D3 it delays detection, mostly at 5 nm/px and on double tips, which keep a sharp main apex.
- **The OR-ensemble with the baseline (D4)** doubles premature alarms (9 → 18 under nested τ) without reducing latency.

## Caveats

- **Small sample.** Train-only CV with 30 clean scans in total (6 per fold) and 15 scans per class × pitch cell.
- **k = 1, 2 and 3 are within noise of each other.**
- **Training labels use `first_observable_line`.** It is used for training only; the detector never sees it.
- **D3's statistic is spiky.** The drift term k drains the statistic between bursts of evidence.
- **The gain is concentrated in analytic scenes and at 5 nm/px.** It is weak on afMLevel and SimuScan scenes and at 1 nm/px.
- **Simulator data only.** Transfer to real instruments is untested.
- **Class probabilities are placeholders,** so macro-F1 was not evaluated.
- **The deliverable model is trained on all 150 train scans.** No performance claim is made for it beyond the CV results above.

## Recommendation

Make D3 with k = 2 the current single-detector candidate. Next steps, in order:
1. Add a flat-top-width feature and other teams' complementary features (for example double-tip features) as D3 inputs.
2. Smooth the LLR evidence before the CUSUM.
3. Increase scene diversity at 1 nm/px and from non-analytic sources.
4. Speed up the 5 nm/px certificate.
5. Run one logged val check only after the detector is frozen.
