# Team Progress — MicroMind / TipGuard

_Updated 2026-12-15._

## Completed (Phase 1–2)

- [x] Repository scaffold, git initialised (local only, nothing pushed), `.gitignore` covering data, secrets and outputs, `.env.example`
- [x] Official dataset downloaded; SHA-256 verified; ZIP audited (no unsafe paths or symlinks); extracted read-only
- [x] Official environment (`setup_env.sh`, CPython 3.12.16) built on macOS arm64; **94/94 official tests pass**; causality-break negative control fails as designed
- [x] Gated streaming smoke test with the official baseline (2 val scans, ≈ 4 ms/line)
- [x] Digital twin smoke test (5 classes + 90° rescan)
- [x] Project venv (`.venv`, Python 3.12.13) with core versions matching the official env; `tests/test_environment.py` (3 tests pass)
- [x] Docs: challenge, dataset analysis, literature review, research plan, experiment-log template

## Pending

- [ ] **Review Azza's methodology and preliminary results** (blocking architecture decisions)
- [ ] Email the organizer the open questions (docs/challenge.md §9), especially blind-test release, reconstruction grading in the CSV, synthetic-data use and perpendicular scans
- [ ] Reproduce the official baseline numbers on train/val (≈ 15 min with 4 workers)
- [ ] Causal per-line feature extraction + caching for all 200 scans
- [ ] Test H3 (trace/retrace information content) on all scans
- [ ] Grouped-CV evaluation wrapper around the official scorer
- [ ] Local radius-RMSE truth from `tip_params` (validate against `simulator.tips`)
- [ ] Decide whether to install Homebrew + libomp for XGBoost (only if HistGradientBoosting proves insufficient)
- [ ] Sanity-check the Miro card by eye for later edits

## Integration points for Azza's work

To integrate without overwriting anything:

1. **Location:** Azza's code goes in `src/models/azza/` (or her own branch). We don't modify it in place; adapters live in `src/models/`.
2. **Contract:** to be scored, any method must be wrapped as `Detector(scan_info)` with `.step(y, trace_row, retrace_row) -> (p_deg, class_probs[5])` and an optional `.finalize()`. It must be deterministic and causal.
3. **Questions for Azza:**
   - What data were the preliminary results on (this challenge's package, the twin, or other AFM data)?
   - Which features or models? Are they causal line by line, or whole-image?
   - Which split and metric produced the results? Is τ calibrated per the official protocol (FAR ≤ 5 % on clean scans)?
   - Does it use `sample_category` / `sample_source`? These are stripped in the blind test.
   - Any domain knowledge on realistic degradation signatures (e.g. which debris types are hard to tell from sample features)?
4. **Evaluation:** we run her detector through the same `score.py run/calibrate/score` pipeline and log it in `docs/experiment_log.md` alongside the baseline.

## Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-15 | Two environments: official (`.afm-runtime`) for parity, `.venv` for development | Don't modify the organizer's pinned env |
| 2026-12-15 | XGBoost deferred; use sklearn HistGradientBoosting | macOS wheel needs system libomp (Homebrew), a system-wide change |
| 2026-12-15 | Val used only for sparse, logged checks; dev uses grouped CV on train | Keep val as an honest estimate, even though the official τ pools train + val |

## Phase 3 — research tracks (2026-12-15)

All methods are compared with **one** protocol: `src/evaluation/cv_eval.py` (train 5-fold CV, folds frozen in `configs/cv_folds_train.json`, τ per fold from training-fold clean scans, official metric functions). Results are auto-collected in [docs/leaderboard.md](leaderboard.md). Val is untouched until a final, logged check.

| Exp | Track | Question | Status |
|---|---|---|---|
| exp00 | Baseline reproduction | Does our pipeline reproduce the organizer numbers? | ✅ exact match; failure modes diagnosed |
| exp01 | Generic features + CUSUM | Do self-referenced generic features beat the baseline? | ❌ negative (+40.7 lines); scene content drives clean peaks; trace − retrace uninformative |
| exp02 | Hard cases | Why are 5 double tips invisible? Can ghost features detect double tip/debris? | ✅ invisibility verified by exact re-simulation; ghost score weak overall (Δ +68) but only detector catching double tips (6/30) → specialist |
| exp03 | One-sided tip bounds | Certificate/flank bounds + fixed reference + CUSUM; learned evidence model | ✅ **D3 (fold-trained evidence → LLR CUSUM): 0/30 FA, mean 222 vs 321, Δ −99 [−140, −60]**; bound-only CUSUMs ≈ baseline |
| exp04 | Synthetic data | Can train scans be reproduced exactly? Extra labelled scans + sim-gap check | ✅ 132/132 bit-exact; synthA 100 + synthTrain 1000 scans; no gap on analytic scenes, real-DNA scenes out of distribution |
| exp05 | Classification | Oracle vs realistic 4-way typing; macro-F1 | ✅ oracle 4-way acc 0.53 (chance 0.25); macro-F1 0.62 with perfect detection, 0.34 with baseline detections → detection-limited |
| exp06 | Reconstruction | Radius RMSE (truth from tip_params); surface on exact train truth | ✅ radius 8.40 vs 11.17 nm, surface 2.92 vs 3.22 nm (both CIs exclude 0) |
| lit | Prior art | Systematic search with a logged method | ✅ (a)+(b) have prior work (Gordon 2020; Reddy & Kalinin 2026); delay/FAR evaluation + online mechanism typing: none found |
| exp09 | Synthetic-trained detector | Does a model trained only on simulated scans generalise to official scans? | ✅ **best: mean 174 vs 321, Δ −147 [−190, −108], FA 2/30**; learning curve still improving; afMLevel weakest |
| exp10 | Scale + hard set | 3000 synthetic scans + 1 nm/px hard set | ⚠ mixed: scaling plateaus at ~185 (n3000 186.4, no gain vs exp09); **+hard set: mean 154.5, misses 21→12, double tips 16 valid, but FA 3/30 and early alarms 13→15**; vs exp09 −19.5 [−43, +1] (not resolved) |
| exp12 | Counterfactual physics | Same surface, clean vs degraded tip; sample change mid-scan; severity dose–response + double-tip observability map | ⚠ tip-sensitive (A: 76 % detected, 2/60 twin FA; baseline 41 %, 5/60) and graded with severity (C), **but not sample-invariant: surface-category switch with a clean tip alarms 13/20 (B)**; 32/240 double tips physically unobservable (dz vs relief) |
| exp13 | Feature stacking | exp09 features + ghost features (V1), per-pitch models (V2) | ❌ negative: V1 217.3, V2 207.1 vs exp09 173.9 (Δ +43 [+18, +74], +33 [+5, +66]); double tips unchanged; 3× slower per line → not adopted |
| exp14 | Counterfactual negatives | Does training on clean-tip surface-switch scans (+ switch with degradation) make the detector sample-invariant without losing official performance? | ⚠ trade-off: switch false alarms **40 % → 10 %** (p = 4e-5) but official mean 154.5 → 169.6 (+15 [+1, +29], single seed); official early alarms unchanged (not switch-driven); double tips 16 → 12 |
| exp15 | Headroom + operating points (analysis) | Oracle headroom, error overlap, latency-vs-FA curves | ✅ fusion headroom ≤ 23 lines (oracle) → no fusion; **exp10_hard is nearly insensitive to τ: at the strict policy it beats exp09 by −70 [−96, −46]** → freeze candidate with margin τ; remaining errors = scene-driven early alarms (exp14 target) + early-onset double tips |
| exp16 | Trade-off + interaction | Budget-matched 2×2 (hard set × counterfactual switch set) + dose curve, 3 seeds each | ✅ trade-off confirmed: switch training cuts switch alarms 41 → 9–11 % but costs ~10–20 official lines (unresolved); hard set gain consistent at LB τ (155.3 ± 1.7) but **strict-τ performance is seed-dependent (153–211)** → exp15's strict-τ claim holds for the frozen exp10_hard model only |
| exp17 | Premature-alarm diagnosis (analysis) | What drives official premature alarms? | ✅ not confounders; subtype 1 = empty reference (5 scans), subtype 2 = loosening upper bound / loss of certifiable sharpness (8 scans) |
| exp18a | Observability gating (post hoc) | Censor uninformative bound evidence / warm-up / veto on frozen exp10_hard | ❌ censoring: premature 15 → 7 but misses 12 → 25 (+23 to +55 lines); veto kills double tips. Reason: **blunting itself makes the certificate uninformative (0.98 → 0.75)**, so uninformativeness is ambiguous evidence → needs learned context (exp18 stage 2) |
| exp18b/c | Observability scenarios + variant D | Fresh scenarios S0–S6; train on density-varying scenes (obsTrain) | ✅ healthy tip + falling feature density alarms ~60 % in all old models (causal confirmation); variant D (bag) halves these at no official cost |
| exp19 | Seed-bagging (one averaged evidence stream) | Does averaging LLRs of 9 subset-trained models stabilise the strict-τ clean tail? | ✅ strict-τ spread halved (SD 27 → 14; bag9 166.0 vs member mean 185.4), leaderboard τ unchanged (161.4); clean tail set mainly by the real-AFM DNA scan 038 (sim-to-real gap) |
| exp20 | Final selection (synthB, 500 scans, pre-declared) | Re-select k reliably; compare final candidates | ✅ **decision: bagD (k = 1)**: official 162.0 (Δ −159 [−202, −121] vs baseline), indistinguishable from bag9/exp10_hard on official, but healthy-tip alarms −27 (p = 1.5e-8) and premature −16 (p = 3e-4) on fresh scenarios |
| lit | Prior art for observability-aware detection | Certainty maps, censored/missing-data CUSUM, online tip monitoring | ✅ every ingredient has precedent (Villarrubia certainty maps certify the surface, not the tip; missing-data CUSUM); no AFM work with bound evidence in a delay/FA-evaluated sequential detector found; safe wording in literature_review §6 |
| exp07 | Ensemble | Specialised detectors + adaptive fusion vs a universal detector | ❌ no fusion rule beats D3 (+26…+35 lines): alarm-level fusion inherits union of clean tails → stack specialists as features instead |
