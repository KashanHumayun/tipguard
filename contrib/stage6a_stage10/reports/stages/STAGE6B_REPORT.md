# Stage 6B: Risk-aware Bayesian optimisation

## Summary

**Outcome: risk-aware BO failed, as defined by the frozen protocol. Stage 6A (BO + geometric alarm) stays the primary detector, and change-only GBDT stays the fallback.**

None of the 64 policies evaluated (32 risk-aware BO, 32 equal-budget Sobol) met the constraint r ≤ 0.05. So no incumbent exists, and the constraint was not relaxed.

The protocol was frozen in `configs/stage6b_spec.json` before any simulation was generated or any policy was evaluated. Its pieces:
- Objective: R = 0.25 (J0 + J1) + 0.5 max(J0, J1).
- Constraint: r ≤ 0.05.
- Acquisition objective: F = R + 1024 max(0, r − 0.05).

### Main findings

**1. The constraint cannot be met by fusion weights.**
- The lowest simulated clean FAR at a policy's own OOF threshold τ₁ was 0.075 (9/120), reached by pure CUSUM with a long half-life and by pure GBDT A.
- Stage 6A sits at r = 0.29 (35/120).
- Across the 64 policies, the rank correlation between R and r is −0.73: lower latency means more simulated false alarms.

**2. The problem is the threshold, not the weights.**

The τ₁ learned from the 20 fitting-clean OOF peaks is too low for fresh clean scans:

| Clean scans | Share at or above Stage 6A's τ₁ = 0.1831 |
|---|---|
| 20 fitting-clean (OOF) | 5 %, by construction |
| 5 dev clean | 40 % |
| 120 optimisation-bank simulations | 29 % |
| 120 audit-bank simulations | 27 % |
| Expected if the scans were exchangeable | 9.5 % (2/21) |

Each base detector alone also exceeds 5 % at its own OOF threshold on fresh simulations: GBDT A 7.5 %, change-only 22.5 %, CUSUM 9.2 %.

**3. One-time audit (120 fresh clean simulations, scored once after freezing).**

| Comparator | Threshold | Simulated clean FAR [95 % CI] |
|---|---|---|
| Stage 6A | OOF τ₁ | 32/120 = 26.7 % [19.6, 35.2] |
| Stage 6A | Stage 6 calibrated τ = 0.2511 | 16/120 = 13.3 % [8.4, 20.6] |
| Fixed 60/40 | OOF τ₁ | 30/120 = 25.0 % |

**4. Grouped nested evaluation** (both searches rerun inside each of the 5 outer folds):
- No fold found a feasible policy (inner r was 0.29–0.35 for Stage 6A).
- Both procedures therefore fall back to Stage 6A in every fold. Their outer-fold R equals Stage 6A's: 154.0 (J0 154.8, J1 151.4).
- Fixed 60/40 reaches an outer R of 159.3.

**5. Fixed 60 % change-only + 40 % CUSUM is slower than Stage 6A everywhere:**

| Data | Threshold | Latency change vs Stage 6A, 95 % CI |
|---|---|---|
| OOF | τ₀ | +6.9 [+2.9, +11.6] |
| OOF | τ₁ | +6.0 [−8.2, +21.0] |
| Dev | τ₀ | +22.6 [+1.2, +56.6] |
| Dev | τ₁ | +22.9 [+0.7, +65.3] |

Its simulated FAR is no better.

**6. Simulator and seeds verified.**
- All 22 analytic clean fit/dev scans regenerate bit-exactly from their manifest metadata.
- The 480 simulation seeds are distinct and collide with no fit/dev seed.
- All 240 surfaces are unique, and none equals a fit/dev surface or one in the other bank.

**Consequence for official validation.** Stage 6A at its Stage 6 calibrated threshold has an estimated clean FAR of about 13–18 % on fresh simulations: 13.3 % on the audit bank and 18.3 % on the optimisation bank. That is well above the 5 % target. The detector itself is unchanged. This number should be expected before `stage6_validate.py --execute` is run.

## 1. Fresh clean simulations

The simulator is the official `upstream/code/simulator`, used unchanged: `generate_surface` and `simulate_scan` with `TipState()` on every line and scan angle 0. The code is in `scripts/stage6b_simulate.py`.

**Correctness.** Each of the 22 analytic clean fit/dev scans was regenerated from its manifest (surface seed, scan seed, confounders, line rate). In every case the surface SHA-256 matched and both channels were bit-identical to the official file.

**Recorder.** Base outputs were recorded through the detector's own row-by-row code (`FusionDetector` components with the full-fit models, plus `GeometricMonitor`). On 3 dev scans this was bit-identical to the stored dev base predictions and G.

**Design per bank:** 6 surface families × 2 pitches × 10 scans = 120.
- The families are the simulator's full set: beads, linear fibres, circular fibres, pores, bacteria and grating.
- Confounders come from a Latin hypercube over the official `sample_confounders` ranges, so each range is covered evenly.
- Line rate follows the official rule: 1 Hz at 5 nm, and a Latin hypercube over 1.5–2.5 Hz at 1 nm.
- Seeds come from `SeedSequence(6206121420261214)`, with spawn key 0 for the optimisation bank and 1 for the audit bank.

**Independence:**
- 480 surface and noise seeds, all distinct, with 0 collisions with fit/dev manifest seeds.
- 240 unique surfaces, 0 equal to fit/dev surfaces, and 0 shared between the banks.

**Storage.** Raw scans are not stored (they would take about 2 GB); each regenerates bit-exactly from `reports/stage6b_sim_<bank>.json`, which records the design and both channel hashes. Recorded outputs are in `runs/stage6b/sim/`. Each bank took about 3 minutes with 4 workers.

**Geometric alarm.** It never fired on a simulated clean scan. The largest G was 0.48 nm on the optimisation bank and 0.60 nm on the audit bank, against the 2 nm margin.

**Limit.** The 3 real-topography sources in the fitting set (afMLevel, SimuScan) cannot be simulated, so the banks are analytic surfaces only.

## 2. Searches

The code is in `scripts/stage6b_bo.py`; the full histories are in `reports/stage6b_bo.json`.

**Risk-aware BO** used the existing Stage 5B GP (Matérn 5/2 ARD plus white noise), EI and fixed candidate pool, on the exact Stage 5B design: 3 anchors, 8 Sobol points and 21 EI steps. **Sobol** used the first 32 points of the same scrambled sequence; its first 8 are the BO's Sobol points.

Both used the same objective and the same incumbent rule: lowest R among feasible evaluated policies. Both are exactly reproducible; a rerun gave identical histories (`logs/stage6b_reproducibility.log`).

| | Feasible | Lowest r (its R) | Lowest R (its r) | Best F (policy) |
|---|---|---|---|---|
| Risk-aware BO | 0 / 32 | 0.075 (215.6) | 157.1 (0.242) | 241.2 (pure CUSUM, h = 31.0) |
| Sobol | 0 / 32 | 0.133 (199.8) | 152.6 (0.358) | 285.1 (w_U = 0.86, h = 22.5) |
| Stage 6A (fixed) | no | 0.292 | 155.5 | 403.0 |
| Fixed 60/40 | no | 0.308 | 162.2 | 426.7 |

**BO convergence:**
- The penalty dominates F, so EI went to the corner with the lowest r: 13 of the 21 EI steps had w_U ≥ 0.94.
- The best F fell from 259.6 to 241.2, but r never dropped below 0.075.
- sklearn emitted 153 GP fit warnings about hyperparameters reaching their bounds (noise level at its lower bound, length scales at theirs). The penalised objective is close to a step function in r, which this GP does not model well.

The search was not modified: the spec fixed the GP, the EI and the budget.

Figure `reports/figures/stage6b_search.png`:
- the R–r plane, where no point lies in the feasible band;
- the convergence traces;
- clean-peak distributions against the thresholds.

## 3. Comparison of the frozen comparators

The tables are in `reports/stage6b_comparison.md` and the full numbers in `reports/stage6b_results.json`.

All comparators carry the 2 nm geometric alarm. τ₀ and τ₁ let 0 and 1 of the 20 fitting-clean OOF peaks alarm; τ₁ is the official 5 % rule. Both thresholds are applied unchanged to dev and to the simulation banks. The risk-aware BO and Sobol rows are empty because their searches produced no incumbent.

| Comparator | OOF J0 / J1 / R | OOF premature / missed (τ₁) | OOF macro-F1 (τ₁) | Nested outer R | Dev latency τ₁ (clean FA of 5, premature, missed) | Dev macro-F1 (τ₁) | Optimisation-bank FAR τ₁ | Audit FAR τ₁ / τ₀ |
|---|---|---|---|---|---|---|---|---|
| Stage 6A (5B + G) | 157.7 / 149.2 / 155.5 | 13 / 4 | 0.402 | 154.0 | 146.1 (2, 1, 3) | 0.325 | 35/120 | 32/120 / 27/120 |
| Fixed 60/40 + G | 164.5 / 155.2 / 162.2 | 14 / 4 | 0.411 | 159.3 | 168.9 (2, 2, 3) | 0.291 | 37/120 | 30/120 / 24/120 |
| Risk-aware BO + G | failed: no feasible policy | – | – | 154.0 (falls back to 6A) | – | – | – | – |
| Sobol + G | failed: no feasible policy | – | – | 154.0 (falls back to 6A) | – | – | – | – |

**Dev at τ₀:**
- Stage 6A: latency 152.8, 1 clean false alarm, macro-F1 0.356.
- Fixed 60/40: latency 175.3, 1 clean false alarm, macro-F1 0.313.

**Nested clean false alarms** on the held-out folds with inner thresholds: 1/20 at τ₀ and 2/20 at τ₁, for both Stage 6A and fixed 60/40.

**Selection optimism:**
- The nested evaluation is genuine for the searches: they are rerun inside each outer fold, with J, τ₁ and r taken from the inner folds.
- It is still optimistic in other ways. The base models, centres, CUSUM parameters and candidate pool were built on all 100 fitting scans, and the optimisation bank is shared across folds.
- Stage 6A's weights were themselves chosen in Stage 5B on all folds.
- The dev scans have been examined before, so they are not independent.

## 4. Why the constraint is infeasible (post-hoc diagnostics)

The code is in `scripts/stage6b_diagnostics.py`, with results in `reports/stage6b_diagnostics.json` and figure `stage6b_false_alarms.png`. These diagnostics use the optimisation bank, OOF and dev only; they select nothing, and the audit bank was not used again.

### Clean peaks

| Stage 6A clean peaks | Median | 90th percentile | Max |
|---|---|---|---|
| Fitting-clean OOF (20) | 0.073 | 0.165 | 0.201 |
| Dev clean (5) | 0.157 | 0.271 | 0.317 |
| Optimisation bank (120) | 0.089 | 0.296 | 0.522 |
| Audit bank (120) | 0.080 | 0.285 | 0.585 |

**The 20 fitting-clean scans understate the upper tail.** Both independent clean sources, the simulations and dev, have a tail about 1.7 × higher. The 20 fitting-clean scans were the reference for every earlier choice: the base-detector centres, the CUSUM parameters, the Stage 5B weights and τ₁. Selection on such a small clean set is optimistic, and the 2.8–3.1 × excess over the exchangeable rate (27–29 % against 9.5 %) is more than a small-sample order statistic explains.

### Drivers of the false alarms

**Surface content and pitch drive them, not confounder magnitude:**
- By pitch: 1 nm gives 26 alarms and 5 nm gives 9.
- By family: linear fibres 11, bacteria 11, circular fibres 5, pores 5, beads 3, grating 0.
- Confounders: every rank correlation of the peak with a confounder is |ρ| ≤ 0.14. Line rate gives ρ = 0.34, but it is tied to pitch.
- The fitting-clean set has only 2 linear-fibre and 2 bacteria scans at 1 nm.

**The alarms build up slowly.** The first alarm rows range from 229 to 1018, median 488. They are not warm-up transients.

**All three base detectors respond together.** At the peak row of alarmed simulations, the mean aligned scores are −1.6 (GBDT A), −0.7 (change-only) and −0.6 (CUSUM). On fitting-clean scans they are −3.1, −2.8 and −2.4. A weighted average of three detectors that all react the same way cannot remove the false alarm. This is why reweighting fails.

### Cost of a 5 % simulated FAR

Raising Stage 6A's threshold to 0.357, so that 6 of the 120 optimisation-bank scans alarm, changes OOF results as follows:

| | At τ₁ | At τ = 0.357 |
|---|---|---|
| OOF latency | 149.2 | 177.2 |
| Premature | 13 | 1 |
| Missed | 4 | 18 |

Among all 66 evaluated policies, Stage 6A has the lowest OOF latency under this simulation-based threshold. Next come the best Sobol points at 178.6–179.6, GBDT A at 184.0, change-only at 185.9 and fixed 60/40 at 190.2. This is a diagnostic only; nothing here was selected, adopted or applied to dev or the audit bank.

## 5. Adoption

The pre-declared rule required a feasible incumbent, an audit FAR ≤ 0.05, a nested R below Stage 6A's, and no added dev false or premature alarms. The first condition already fails: no feasible incumbent exists. Decision: retain Stage 6A as primary and change-only GBDT as fallback (`reports/stage6b_results.json` → `adoption`).

No configuration for a new primary detector was written: `configs/stage6b_policy.json` does not exist. `configs/stage6b_frozen.json` records the two frozen fixed comparators and the failure status.

### Recommendations for review (not executed)

**1. Do not repeat weight search with this constraint.** The constraint is unattainable at OOF-derived thresholds. The diagnostics point to threshold calibration and to clean-score robustness on fibre and bacteria surfaces at 1 nm.

**2. Options needing your decision:**
- *(a) Simulation-based threshold calibration.* Set τ from a fresh clean simulation bank, for example 0.357 for Stage 6A. This costs about 28 rows of OOF latency and cuts premature alarms from 13 to 1. First confirm that the challenge lets us choose τ by our own method rather than by the official 5-clean-scan rule.
- *(b) The deferred counterfactual training augmentation,* targeting those surfaces.
- *(c) Keep the official calibration and accept a clean FAR above 5 %.*

**3. Expect a clean FAR above 5 % in official validation if Stage 6A runs at its Stage 6 threshold.** The simulations estimate about 13–18 %. Separately, a threshold calibrated on 5 clean scans exceeds a fresh clean peak about 1 time in 6 by construction.

## Verification

- **Tests:** `tests/test_stage6b.py` has 18 tests, run in the official env in 8 s; all pass (`logs/stage6b_tests.log`). They cover the objective and penalty definitions, the incumbent and failure rule, the BO design matching Stage 5B, re-evaluation of history entries, simulation design and ranges, seed and surface independence, bit-exact regeneration and recording of a simulation, fixed comparators, consistency with the official metrics, nested folds, the adoption rule and data exclusion.
- **Stage 6A:** its 18 tests still pass.
- **Reproducibility:** both searches reproduce bit-identically. The simulations regenerate from their provenance.
- **Earlier work unchanged:** all 3,766 prior files are unchanged (`logs/stage6b_prior_artifacts_sha256_before.txt`, taken before any Stage 6B file existed apart from the spec). The official environment, upstream hashes and Stage 6 freeze (`verify_frozen`) are unchanged.
- **Housekeeping:** `tmp/` is empty and no `__pycache__` directories remain. CPU only, with at most 4 workers.
- **Data access:** no calibration scan was read. The Stage 6 calibrated threshold appears only as a reference number and guided nothing. No official validation or hidden-test data was accessed, `stage6_validate.py` was not run, and there is no `runs/validation`.
- **Out of scope:** the 2 nm margin is unchanged, and there was no counterfactual augmentation.
- **Files removed:** `spm/riskaware.py` and `scripts/stage6b_stream.py` were written during this stage for a selected policy. They were removed because no policy was selected; Stage 6A streaming was verified in Stage 6A.

## Deliverables

| Item | Path |
|---|---|
| Frozen protocol | `configs/stage6b_spec.json` |
| Frozen comparators / status | `configs/stage6b_frozen.json` |
| Shared code | `scripts/stage6b_common.py` |
| Simulation, provenance, verification | `scripts/stage6b_simulate.py`, `reports/stage6b_sim_{optimisation,audit}.json`, `reports/stage6b_sim_verification.json`, `runs/stage6b/sim/` |
| Searches + nested | `scripts/stage6b_bo.py`, `reports/stage6b_bo.json`, `reports/stage6b_nested.json` |
| Comparison | `scripts/stage6b_evaluate.py`, `reports/stage6b_results.json`, `reports/stage6b_comparison.md`, `runs/stage6b/policies/` |
| Diagnostics | `scripts/stage6b_diagnostics.py`, `reports/stage6b_diagnostics.json` |
| Figures | `reports/figures/stage6b_search.png`, `reports/figures/stage6b_false_alarms.png` (`scripts/stage6b_plots.py`) |
| Tests and logs | `tests/test_stage6b.py`, `logs/stage6b_*.log` |

Stage 6B is complete; stopping for review.
