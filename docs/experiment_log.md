# Experiment Log — TipGuard (Challenge 3.10)

Rules for every entry:

- One entry per run or coherent group of runs. Never edit past results; add a new entry instead.
- Only report numbers that were actually produced by code in this repo. Link the config and the metrics file.
- Report detection delay **together with** false-alarm rate and missed-event rate. A delay figure alone is meaningless.
- State the split explicitly. Reserved validation and grading images are never used for training or tuning.
- Every detector must be causal: at line *t*, only lines ≤ *t* (plus any requested perpendicular scans taken before *t*) may be used.

---

## Template

```markdown
### EXP-YYYYMMDD-NN — <short title>

- **Date:** YYYY-MM-DD
- **Author:** <name>
- **Git commit:** <hash> (working tree clean? yes/no)
- **Hypothesis:** <what we expect, and why>
- **Method:** <features / detector / classifier; link to code path>
- **Dataset split:** <train/dev source-image IDs or split file; grouping key used to prevent leakage>
- **Configuration:** `configs/<file>.yaml`
- **Random seed(s):** <e.g. 0, 1, 2>
- **Metrics:**
  | Metric | Value | Notes |
  |---|---|---|
  | Detection rate (recall of onsets) | | |
  | Missed-event rate | | |
  | False-alarm rate (per image / per 1000 clean lines) | | |
  | Mean delay (lines) | | detected events only |
  | Median delay (lines) | | detected events only |
  | Official score (if available) | | from official evaluator |
  | Type classification macro-F1 | | |
  | Tip reconstruction error | | metric as defined by evaluator |
  | Latency per line (ms) | | hardware: M5 MacBook Air |
  | Extra acquisition cost (perpendicular lines) | | |
- **Results:** `results/metrics/<file>.json`, figures in `results/figures/`
- **Observations:**
- **Limitations / threats to validity:**
- **Next action:**
```

---

## Entries



### EXP-20261215-00 — Reproduce official baseline on train

- **Date:** 2026-12-15 · **Author:** Kashan / Claude · **Commit:** 5540e19 + uncommitted exp00 files
- **Hypothesis:** our pipeline reproduces the organizer's train numbers exactly.
- **Method:** official `BaselineDetector` via `score.py run` (gated), official `calibrate_threshold` / `score_scans`.
- **Dataset split:** train (150); val untouched.
- **Configuration:** `experiments/exp00_baseline/config.json` · **Seed:** n/a (deterministic)
- **Metrics:** FAR 3.3 %; valid / premature / missed = 49 / 12 / 59; latency mean / median 323.8 / 238.0; macro-F1 0.289; ≈ 3 ms/line.
- **Results:** `results/metrics/exp00_baseline_train.json`, `results/figures/exp00_*.png`, `experiments/exp00_baseline/REPORT.md`
- **Observations:** exact reproduction. Failure modes: warm-up blindness before line ~238, forgetting, scene-driven premature alarms at 1 nm/px, double tips undetected.
- **Limitations:** in-sample (baseline constants were fitted on train).
- **Next action:** compare against self-referenced CUSUM (exp01) and ghost features (exp02).

### EXP-20261215-01 — Self-referenced per-line features + CUSUM (NEGATIVE)

- **Date:** 2026-12-15 · **Author:** Claude (feature fork) · **Commit:** uncommitted
- **Hypothesis:** H1/H4. Standardising generic per-line features on lines 0–102 and accumulating with CUSUM beats the baseline. H3: trace − retrace carries little tip information.
- **Method:** 17 causal per-line features (`src/features/line_features.py`), static or rolling reference, step/drift CUSUM (`src/features/reference.py`); official `calibrate_threshold` / `score_scans`.
- **Dataset split:** train only; 5-fold stratified (class × pitch) CV; τ from training-fold clean scans.
- **Configuration:** `experiments/exp01_features/config.json`
- **Metrics (pooled held-out):** best CUSUM FAR 0.10, 41/12/67, latency 361.9/312.0 vs baseline (same folds) FAR 0.07, 50/13/57, 321.2/232.0. Δmean = +40.7 lines (95 % CI [+0.4, +80.9]).
- **Results:** `results/metrics/exp01_*`, `results/figures/exp01_*`, `experiments/exp01_features/REPORT.md`
- **Observations:** within-scan separability is strong for fracture/debris at 5 nm/px (hf_frac AUROC ≤ 0.04; ac_lag1 ≥ 0.94) but not comparable across scans. Scene content after line 103 (sparse pores/beads, gratings, fibres) drives clean-scan CUSUM peaks to 400–2500, which sets τ high. **H3 supported:** trace − retrace AUROC 0.44–0.52 (no tip information). Static reference beats rolling (H4 partially supported). Double tips not separable by generic features.
- **Limitations:** 6 clean scans per held-out fold (FAR in steps of 1/6); a post-hoc scale-floor fix was exploratory.
- **Next action:** one-sided tip-bound statistics (exp03), ghost features (exp02).

### EXP-20261215-02 — Hard cases: invisible double tips and ghost features (mostly NEGATIVE + key enabling finding)

- **Date:** 2026-12-15 · **Author:** Claude (hard-cases fork) · **Commit:** uncommitted
- **Hypothesis:** H2. Lag self-similarity ("ghost") features detect the double tips the baseline misses. Also: verify why 5 double tips are unobservable.
- **Method:** exact re-simulation with the official twin; causal ghost features (`src/features/ghost_features.py`).
- **Dataset split:** train only. **Config:** `experiments/exp02_hard_cases/config.json`
- **Key verified finding:** analytic base surfaces regenerate **bit-exactly** from `surface_seed` (26/26 match `surface_sha256`). Noise-free re-dilation reproduces `max_abs_D_nm` and `first_observable_line` (26/26, ≤ 1e-3 nm). So `first_observable_line` = first row with |I_deg − I_nominal| > 0.3 nm, established by reproduction (the generator script is not shipped).
- **Invisible cases (train):** 052 (y-invariant grating + y-only lobe offset → identical image), 102 (lobe recess 2.97 nm > relief 2.9 nm), 061 (max change 0.199 nm < 0.3 nm) are verified. 003 (SimuScan) is inferred only.
- **Metrics (in-sample screening, τ from train clean):** best ghost score `corr_s_pos` 25/9/86, mean latency 383, vs baseline 49/12/59, 324. Online lobe-offset estimation correct in 1–2/30.
- **Observations:** double tips rarely create separate copies; they fill pores and broaden beads. `corr_s_pos` validly catches 6/30 double tips the baseline misses entirely, and 3 extra debris scans. τ is set by clean 1 nm/px bacteria/beads scenes (scan_train_027).
- **Limitations:** one untuned configuration per feature; in-sample τ; ~9 s/scan for both trackers.
- **Next action:** use as a complementary specialist only (exp07 ensemble); extend exact truth to all 132 analytic train scans (exp04).
- **Update (shared CV harness):** exp02_ghost_corr_pos FAR 2/30, 25/12/83, mean 389, Δ +68 [+21, +112]; double tips 6/1/23 vs baseline 0/3/27; valid-only median 4 lines; 0.6 ms/line. A universal detector: worse. A specialist: unique double-tip coverage. Per-line scores: `data/processed/exp02/pdeg_*.npz`.

### EXP-20261215-04a — Exact reproduction of official train scans (KEY ENABLER)

- **Date:** 2026-12-15 · **Author:** Claude (synth fork) · **Commit:** uncommitted
- **Result:** all **132 analytic train scans reproduce bit-exactly** (trace and retrace, max |diff| = 0.0) from their manifests. Recipe: `generate_surface(category, surface_seed)`; `sample_tip_schedule(kind, seed=tip_seed)`; `sample_confounders(seed)`; `sample_line_rate_hz(seed)`; `simulate_scan(seed=seed)`. `first_observable_line` and `max_abs_D_nm` match 132/132. The 18 SimuScan/afMLevel scans: tip schedules reproduce 18/18, but their base images are not shipped (no surface).
- **Outputs:** `data/processed/synth/train_truth/<scan_id>.npz` (true_surface, tip_radius_per_line = max(R, plateau), noise-free degraded image, per-line max|D|, pre/post kernels); code `src/preprocessing/synth.py`; summary `results/metrics/exp04_reproduce_train.json`.
- **Implications:** (1) local surface- and radius-RMSE scoring on official train; (2) exact per-line visibility labels; (3) unlimited synthetic training data from the *same* generator. The starter notebook says the simulator is for "generat[ing] synthetic training data".
- **Integrity note:** the hidden test seeds are unknown to us, so test scans cannot be reproduced. Val seeds are in the val manifest, but we do not regenerate val (val stays untouched).

### EXP-20261215-06 — Tip and surface reconstruction (POSITIVE)

- **Date:** 2026-12-15 · **Author:** Claude (reconstruction fork) · **Commit:** uncommitted
- **Hypothesis:** a whole-scan (finalize-time) radius estimator built on one-sided tip bounds beats the baseline's trigger-anchored radius. Better radius gives a better surface via erosion.
- **Method:** radius truth R_eff = max(R, r_plat) from tip_params (matches the simulator to 1.9e-6 nm). Estimators: bound + prior shrink; E5 = learned offline mapping from per-line tip bounds (exp03 cache) to R(y), trained on the CV training folds. Surface = levelled image eroded by the per-line cone-sphere tip with E5 radius.
- **Dataset split:** train, shared 5 folds. Surface truth only for analytic scans (exp04).
- **Configuration:** `experiments/exp06_reconstruct/config.json`
- **Metrics:** radius RMSE (classes 1–2, n = 60) mean / median: E5 **8.40 / 5.96** vs baseline 11.17 / 9.25 vs do-nothing 20.40 / 19.82. Paired Δ −2.77 nm [−4.40, −1.22]. Surface RMSE (105 degraded analytic scans): **2.92 / 1.85** vs baseline 3.22 / 2.15 vs mean image 4.11 / 2.87. Paired Δ −0.30 nm [−0.52, −0.10]. Oracle radius erosion 1.73 / 0.90 (headroom).
- **Observations:** trigger-anchored radius (scenarios b/c) is worse than the baseline (12.9–14.4), because missed or late triggers leave R0 on scored rows. Keep reconstruction independent of detection. Slightly worse on double tips (erodes with a blunt radius).
- **Limitations:** small n; E5 depends on the exp03 bounds; 8–14 s/scan offline; hidden-test reconstruction grading unknown.
- **Results:** `results/metrics/exp06_*`, `results/figures/exp06_*`, `experiments/exp06_reconstruct/REPORT.md`, `src/models/reconstruction.py`
- **Next action:** class-aware erosion (skip the blunt erosion when the class is double tip); integrate into the final `finalize()`.

### EXP-20261215-05 — Degradation-type classification (MODEST; detection-limited)

- **Date:** 2026-12-15 · **Author:** Claude (classification fork) · **Commit:** uncommitted
- **Hypothesis:** physics descriptors of the post-onset change (step vs ramp of the certificate, hf loss, ghosts) separate the 4 mechanisms.
- **Method:** ~15 descriptors; multinomial LR / HistGB; trained at the true onset or with lag augmentation; shared folds. **Config:** `experiments/exp05_classify/config.json`
- **Metrics (held-out folds):** 4-way accuracy at true onset 0.525 (LR; chance 0.25), 0.45–0.60 by pitch; at onset + 50 lines 0.425–0.450. Macro-F1 with perfect detection 0.555–0.617. **With baseline detections 0.275–0.335** vs baseline's own 0.289 (no CI; indicative only).
- **Observations:** detection is the bottleneck (57/120 never flagged → counted as clean). Top descriptors: `cert_rise` (ramp ≈ blunting, jump ≈ fracture/debris) and `cert_delta` (≈ 0 for double tip, since the main apex is unchanged). Fracture is hardest (6/30; confused with debris/double tip). Blunting degrades with detection lag (19 → 12/30). Lag-augmented training helps with real triggers.
- **Limitations:** n = 30/class; ±20 clipping loses information; the ghost descriptor is scene-confounded (use exp02 features instead).
- **Results:** `results/metrics/exp05_*`, `results/figures/exp05_*`, `src/models/classifier.py`, `experiments/exp05_classify/REPORT.md`
- **Next action:** re-evaluate on the final detector's triggers; add exp02 ghost features; per-class F1 with CI.

### EXP-20261215-04b — Synthetic corpus + sim-gap check

- **Date:** 2026-12-15 · **Author:** Claude (synth fork) · **Commit:** uncommitted
- **Generated:** synthA (100 scans, 10 per class × pitch, full truth incl. surface; held-out generalisation set; 1.5 s/scan; 1.6 GB) and synthTrain (1000 scans, 100 per class × pitch; trace, retrace, per-line max|D|, R(y), labels; 2.2 s/scan; 7.8 GB). Seeds come from dedicated SeedSequences, verified disjoint from all train/val manifest seeds.
- **Sim gap:** synthA vs all of train shows no significant difference on 6 statistics (KS p ≥ 0.23). **The gap is the 18 non-analytic (DNA/real) train scenes:** at 5 nm/px much lower relief (height range 7.4 vs 30.8 nm, p = 0.01) and 0 % informative certificate lines (vs 100 %, p = 3e-5). Synthetic-trained models must be reported separately on these 18 scans.
- **Config / code:** `experiments/exp04_synth/config.json`, `src/preprocessing/synth.py`, `tests/test_synth.py` (8 pass). **Results:** `results/metrics/exp04_*`, `results/figures/exp04_simgap.png`
- **Limitations:** analytic surface kinds only; bit-exactness verified on NumPy 2.5.5 / macOS arm64 only.

### EXP-20261215-03 — One-sided tip bounds + supervised evidence CUSUM (D3 POSITIVE)

- **Date:** 2026-12-15 · **Author:** Claude (exp03 fork); nested re-registration by coordinator · **Commit:** uncommitted
- **Hypothesis:** H1 via one-sided tip bounds (certificate, flank) with a fixed 0–102 reference + CUSUM; a supervised per-line evidence model can learn which deviations are scene-driven.
- **Method:** D1 certificate CUSUM; D2 flank-bound CUSUM; D2c combined; D3 = HistGradientBoosting per-line evidence (exp01 features + tip bounds + reference deviations + past-window summaries; trained on the outer training folds) → LLR CUSUM S = max(0, S + llr − k), p = S/(S + 5); veto variants; D4 = D3 OR baseline.
- **Dataset split:** train, shared folds; **nested τ** (inner 4-fold OOF calibration scores; `experiments/exp03_tipbound/register_nested.py`).
- **Configuration:** `experiments/exp03_tipbound/config.json`
- **Metrics (nested τ):** **D3 k=2: FA 0/30, 73/10/37, mean / median 222.4 / 106.5, Δ −98.8 [−140, −60]**; k=1 221.2 (FA 1/30); k=3 226.0. Double tips: 10 valid (baseline 0). 5 nm/px mean 154 vs 310. D1/D2/D2c ≈ baseline (+4 to +25, CIs include 0). The veto never fires on D2c and slows D3. D4 OR-ensemble: no gain, doubled premature alarms. 31–38 ms/line.
- **Observations:** the gain is concentrated on analytic scenes (mean 170 vs 312). Level on afMLevel/SimuScan, and SimuScan has 4 premature vs 0 for the baseline. 1 nm/px gain is small (291 vs 332). k within noise. Exp08 audit: causality passes; the initial leaderboard registration used leaky OOF τ (fixed). A radius-inversion bug was found and fixed mid-run; all results were regenerated.
- **Limitations:** 30 clean scans; simulated data; class probabilities are placeholders.
- **Results:** `results/metrics/exp03_*`, `results/metrics/leaderboard/exp03_*`, `src/models/tipguard_d3.py`, `experiments/exp03_tipbound/REPORT.md`

### EXP-20261215-08 — Red-team audit of protocol and assumptions

- **Date:** 2026-12-15 · **Author:** Claude (audit fork)
- **Findings:** (1) harness recomputed independently: exact match; folds perfectly stratified. (2) **Defect:** trained methods got τ from outer-OOF scores (mildly leaky). **Fixed:** `cv_eval.evaluate` now requires `calib_peaks_by_fold` for `trained=True`; D3 re-registered with nested τ. (3) Official decoy causality audit passes for all components incl. TipGuardD3; no detector reads labels or sample_category/source. (4) τ fragility: P(FAR > 5 % on unseen clean scans) ≈ 0.5; calibration noise moves mean latency ±4 (baseline) to ±17 (ghost) lines; a stricter τ (1 of 40 allowed) is nearly free for the baseline. (5) Leave-one-category-out calibration: no collapse. Real afMLevel scenes are hardest (baseline 479 vs 311). (6) All label assumptions hold on train. Onsets < 300 carry 32 % of the miss penalty. 103 is hard-coded in places; derive it from n_lines. (7) **Power:** paired SD ≈ 250 lines → minimum detectable difference ≈ 65 lines (train CV), ≈ 110 (val).
- **Recommendations adopted:** nested τ for trained methods; final τ on cross-fitted scores of all 40 clean scans with a margin; no claims under ~65 lines; never select between methods on val.
- **Results:** `experiments/exp08_audit/REPORT.md`, `results/metrics/exp08_*`, `tests/test_audit_harness.py`

### EXP-20261215-07 — Specialised detectors + fusion vs universal D3 (NEGATIVE)

- **Date:** 2026-12-15 · **Author:** Claude (Sonnet agent) · **Commit:** uncommitted
- **Hypothesis:** fusing D3 with specialists (ghost: double tips/gratings; official baseline) beats D3 alone.
- **Method:** pre-declared rules F1 (max of τ-normalised scores), F2 (D3 + ghost only), F3 (sum of clean-z-scored log-odds), F4 (ghost-gated max). Nested τ throughout.
- **Config:** `experiments/exp07_ensemble/config.json` · **Results:** `results/metrics/leaderboard/exp07_F*`, `experiments/exp07_ensemble/REPORT.md`
- **Metrics:** D3 0/30 FA, 73/10/37, mean 222.4. F1 251.1 (FA 2), F2 256.3 (FA 2), F3 248.8 (FA 0), F4 256.9 (FA 2). Paired vs D3: +26 to +35 lines (CIs [−0.2, +60] … [+11, +61]); below the ~65-line power, so read as "no gain". Double tips not improved (379 vs 386–395).
- **Observations (mechanism):** with a first-alarm metric at FAR ≤ 5 %, alarm-level fusion inherits the union of each component's clean-scan peak tails → higher τ → slower on every class (fracture 199 → 228–281; 5 nm 154 → 202–215).
- **Conclusion:** answer to the "adaptive ensemble vs universal detector" question: alarm-level ensembling **hurts** under this metric. Specialist signals should enter as *features* of one jointly trained evidence model (stacking), so the FAR budget is spent once.
- **Next action:** add ghost/flat-top features into D3's per-line model (exp10), not as separate alarms.

### EXP-20261215-09 — Detector trained ONLY on simulated scans (STRONG POSITIVE; current best)

- **Date:** 2026-12-15 · **Author:** Claude (exp09 fork) · **Commit:** uncommitted
- **Hypothesis:** H5. A per-line evidence model trained on simulated scans from the official twin generalises to official scans and beats both the baseline and fold-trained D3.
- **Method:** HistGradientBoosting (D3's hyperparameters) on 41 causal per-line inputs (exp01 z-features vs lines 0–102, scene descriptors, certificate/flank tip bounds, past-window summaries). Labels: y ≥ first_observable_line positive; clean + pre-onset negative; ambiguous lines excluded. LLR → CUSUM; k ∈ {0, 1, 2} selected on **synthA** (held-out synthetic); k = 1.
- **Dataset split:** train = synthTrain (1000 synthetic). Selection = synthA. Evaluation = all 150 official train scans (never seen; untrained τ protocol).
- **Configuration:** `experiments/exp09_learned/config.json`
- **Metrics:** **FA 2/30, 86/13/21, mean / median 173.9 / 62.5, valid-only median 35, Δ −147.3 [−190, −108]**. Per class (vs baseline): blunting 148 (210), fracture 125 (324), double tip 349 with 10 valid (504, 0 valid), debris 74 (248). 1 nm 225 (332), 5 nm 123 (310). Analytic 158 (312), SimuScan 178 (287), afMLevel 377 (479; n = 8).
- **Learning curve (official mean latency):** 257 / 244 / 217 / 196 / 174 at 50 / 100 / 200 / 400 / 1000 synthetic scans. Still improving.
- **Runtime / causality:** 7.0 ms/line (1 nm), 12.9 ms/line (5 nm). Official `audit_causality` passes; online equals offline to 3e-8.
- **Failure cases:** 13 premature (10 at 1 nm/px; circular fibres, bacteria, pores; median 358 lines early); 21 misses (16 double tips, 2 unobservable); FAs on scan_train_066 (linear fibres) and 116 (beads).
- **Limitations:** same simulator as the test set (gain may be simulator-specific); organizer permission for synthetic training pending (but the starter notebook endorses it); 30 clean scans; no class output yet.
- **Next action:** exp10 scaling to 3000 scans + 1 nm/px hard negatives; then integrate classifier (exp05) + reconstruction (exp06); one logged val check.

### EXP-20261215-11 — End-to-end classification: exp05 classifier on exp09 triggers (POSITIVE)

- **Date:** 2026-12-15 · **Author:** Claude (Sonnet agent) · **Commit:** uncommitted
- **Method:** exp05 lag-trained classifiers (LR, HGB), fold-trained, fed exp09's trigger line; untriggered → class 0. Bootstrap CI over scans (2000, seed 20261215).
- **Config / results:** `experiments/exp11_cls_on_exp09/`, `results/metrics/exp11_cls_on_exp09.json`, leaderboard `exp11_exp09+LR/HGB`
- **Metrics:** **exp09 + LR: macro-F1 0.459 [0.385, 0.527]** vs baseline 0.289 (CI lower bound above baseline). Per class (clean/blunt/fract/double/debris) 0.709/0.500/0.226/0.235/0.623. HGB 0.396 [0.323, 0.465]. Perfect-detection bound (exp05) 0.555–0.617.
- **Observations:** better detection lifted macro-F1 by ~0.17. Remaining weakness: double tip (16/30 untriggered → predicted clean) and fracture typing (confused with blunting / double tip).
- **Next action:** double-tip sensitivity in the detector; fracture-vs-blunting descriptors (step vs ramp) computed on exp09 evidence trajectories.

### EXP-20261215-10 — Scaling the synthetic corpus + 1 nm/px hard set (MIXED: scaling plateaus; hard set helps misses, not early alarms)

- **Date:** 2026-12-15 · **Author:** Claude (Sonnet agent generated data; run completed by Claude after a config JSON fix + 13 missing feature files) · **Commit:** uncommitted
- **Hypothesis:** (a) exp09's learning curve keeps improving past 1000 scans; (b) a hard set at 1 nm/px (circular fibres, bacteria, pores, beads, linear fibres; 50 % clean) reduces the 10 premature alarms at 1 nm/px.
- **Method:** exp09 features, HGB hyperparameters and CUSUM unchanged. Training sets: `exp10_n3000` = synthTrain + synthTrain2 (3000 scans); `exp10_n3000_hard` = + synthHard (3400). k ∈ {0, 1, 2} selected on synthA. Evaluated with `cv_eval.evaluate(trained=False)` on the 150 official train scans.
- **Dataset split:** training = synthetic only (master seeds 2026121510/11, disjoint from official manifest seeds); selection = synthA; evaluation = official train. Val untouched.
- **Configuration:** `experiments/exp10_scale/config.json` · **Run log:** `experiments/exp10_scale/run.log` · **Results:** `results/metrics/exp10_summary.json`, leaderboard `exp10_n3000`, `exp10_n3000_hard`
- **Metrics (official train, fold τ):**
  | Model | k | FA | valid/prem/miss | mean / median | Δ vs baseline [95 % CI] |
  |---|---|---|---|---|---|
  | exp09 (1000) | 1 | 2/30 | 86/13/21 | 173.9 / 62.5 | −147.3 [−190, −108] |
  | exp10_n3000 | 2 | 2/30 | 80/9/31 | 186.4 / 67.5 | −134.9 [−179, −96] |
  | exp10_n3000_hard | 0 | **3/30** | 93/15/12 | **154.5 / 60.5** | −166.8 [−211, −126] |
- **Paired (degraded scans, bootstrap 2000):** hard vs n3000 **−31.9 [−56, −8]**; hard vs exp09 −19.5 [−43, +1] (not resolved); n3000 vs exp09 +12.4 [−12, +38] (no gain).
- **Hard model breakdown:** blunting 132 (26/4/0), fracture 141 (24/4/2), **double tip 287 (16 valid, 10 missed; exp09 10/16)**, debris 59 (27/3/0). 1 nm 208 (FA 1, 42/11/7), 5 nm 101 (FA 2, 51/4/5). afMLevel 285 (exp09 377; n = 8). FA scans 032, 074, 099 (exp09: 066, 116); fold τ ≈ 0.89–0.90 (exp09 0.84–0.85).
- **Learning curve (balanced subsets of synthTrain + synthTrain2, k = 2):** n = 1000: 210.7 / 178.1 / 191.4 (seeds 0/1/2); n = 2000: 183.4 / 185.0 / 187.8; n = 3000: 186.4. **Plateau at ~185 after ~2000 scans.** Spread between 1000-scan draws (~33 lines) shows that part of exp09's 173.9 is the luck of the draw.
- **Observations:**
  1. More of the same distribution does not help; the earlier "still improving" curve (exp09) flattens.
  2. The hard set did **not** do what it was designed for: early alarms rose (13 → 15; 1 nm 10 → 11). Instead it cut misses (21 → 12) and improved double tips and afMLevel. Its degraded half adds positives in textured 1 nm scenes; the gain comes from there, not from the clean negatives.
  3. Which clean scans set the τ tail changes from model to model (066/116 vs 032/074/099), consistent with the exp08 τ-fragility finding.
- **Threats to validity:** synthA selection *prefers n3000* (165.6 vs 182.4 synthA mean). Preferring the hard model therefore uses official-train CV between two pre-registered candidates: a mild selection on the dev set that must be declared. 3/30 FA under fold τ is above 5 %; the official pooled τ (40 clean, 2 allowed) must be checked before freezing. The hard-vs-exp09 difference is below the ~65-line power.
- **Next action:** candidate for freeze = `exp10_n3000_hard` (+ exp13 ghost features if they help); compute the official pooled τ on 40 clean scans with a margin; grouped ablation on the frozen model; one logged val check.

### EXP-20261215-12 — Counterfactual physics: tip change vs sample change (MIXED: tip-sensitive, but NOT sample-invariant)

- **Date:** 2026-12-15 · **Author:** Claude (Sonnet agent); part B numbers re-checked against the summary JSON by Claude · **Commit:** uncommitted
- **Question:** does the frozen exp09 detector respond to tip changes rather than sample changes? **Simulation evidence only.**
- **Method:** official simulator (line-by-line dilation), master seed 2026121512, seeds disjoint from train/synth manifests. Frozen exp09 model + official baseline; causal `step()` (online = offline, max diff 0). Fixed threshold tau_synth from 20 synthA clean scans (exp09 0.8761, baseline 0.4673). 1000 scans total.
  - **A:** 60 surfaces (6 categories × 2 pitches × 5), same surface/noise rendered with a clean tip and each of 4 degradation kinds, onset 400.
  - **B:** 40 clean-tip scans whose *surface* changes at row 400 (20 category switches, 10 same-category reseeds, 10 height steps of 5/15 nm).
  - **C:** severity sweeps per kind on 10 surfaces/pitch (n = 20 per value), incl. double-tip separation × dz.
- **Config / results:** `experiments/exp12_counterfactual/` (REPORT.md), `results/metrics/exp12_summary.json`, figures `results/figures/exp12_*.png`
- **Metrics:**
  - **A (matched twins):** exp09 clean-twin FA 2/60; detected 182/240 (75.8 %), 0 premature, median latency 35. Baseline FA 5/60, 99/240 (41 %), 8 premature, median 94. Per kind exp09 vs baseline (n = 60): blunting 54 vs 40, fracture 46 vs 22, **double tip 23 vs 3**, debris 59 vs 34. Baseline 0/40 on bacteria.
  - **B (sample change, clean tip):** **exp09 alarms on 16/40** (15 after the switch): category switch **13/20**, same-category reseed 3/10, height step **0/10**. By pitch 1 nm 5/20, 5 nm 11/20. Baseline 12/40 (category 10/20, reseed 1/10, step 1/10).
  - **C (dose–response):** detection rises monotonically with severity: blunting R_max 4 → 35 nm: 5 → 19/20; fracture 3 → 40 nm: 4 → 19/20; debris scale 0.25 → 4: 12 → 17/20. Double tip 4–13/20 per cell. **32/240 double-tip scans are physically unobservable (all dz = 3 nm on low-relief fibres) and none were detected, as expected**; 95/208 (45.7 %) of observable double tips were detected. Clean twins 0/20 FA.
- **Observations:**
  1. With the sample held fixed, the response is tip-driven and graded with physical severity (A, C). That is the evidence we wanted.
  2. **The detector is not sample-invariant.** A change of surface texture with an unchanged tip triggers it almost as often as a degraded tip (65 % vs 76 %). Only a pure height offset is ignored. This is the same mechanism as exp01 ("scene content drives clean peaks") and plausibly explains the remaining early alarms on textured 1 nm/px scenes.
  3. Double-tip observability depends on the apex height difference relative to surface relief (dz), not on lateral separation.
- **Threats to validity:** tau from only 20 clean scans; no CIs; B uses row-stitched surfaces, which official scans never contain; tested on exp09, not the exp10 hard model.
- **Next action:** physics-motivated fix = **counterfactual negatives**: add clean-tip surface-switch scans (B-type) as negatives to training so the evidence model learns tip-vs-sample invariance; re-run B on held-out switches + official CV. Report B honestly as a limitation either way.

### EXP-20261215-13 — Stacking exp02 ghost features into the exp09 evidence model (NEGATIVE)

- **Date:** 2026-12-15 · **Author:** Claude (Sonnet agent); leaderboard numbers re-checked by Claude · **Commit:** uncommitted
- **Hypothesis:** exp07 showed alarm-level fusion hurts; entering the double-tip specialist (exp02 ghost trackers) as *features* of one model should recover double tips without spending extra FAR budget.
- **Method:** exp09 features + 18 causal ghost columns (GhostCorrelationTracker + PeakDropTipTracker × 3 scores × {raw, running max, EWMA16}). V1: one model; V2: separate models per pitch. Training synthTrain (1000) as exp09; k selected on synthA; `evaluate(trained=False)`.
- **Deviation from the pre-registration:** EnvelopeAsymmetryTracker dropped. It costs about 300 ms/line at 1 nm/px (≈ 18 h of extraction), and exp02 had already found it negative. Recorded in `experiments/exp13_stack/config.json`.
- **Results:** `results/metrics/exp13_summary.json`, leaderboard `exp13_stack_ghost`, `exp13_stack_ghost_pitch`. Causality test `tests/test_stack_features.py` passes (1 and 5 nm).
- **Metrics:**
  | | exp09 | V1 | V2 (per pitch) |
  |---|---|---|---|
  | mean / median | 173.9 / 62.5 | 217.3 / 108.5 | 207.1 / 90.0 |
  | FA | 2/30 | 2/30 | 2/30 |
  | valid/prem/miss | 86/13/21 | 78/3/39 | 82/7/31 |
  | double tip valid/miss | 10/16 | 9/20 | 11/16 |
  | Δ vs exp09 [95 % CI] | – | +43.4 [+18, +74] | +33.1 [+5, +66] |
  | ms/line | 8.97 | 28.6 | 28.6 |
- **Observations:** no gain on double tips (±1 scan). Premature alarms fall (13 → 3/7), but misses rise more, so the model becomes more conservative overall. Ghost features add variance on textured clean scenes, which raises the clean-tail threshold. Per-pitch models do not help either. Ghost extraction triples per-line cost.
- **Conclusion:** the ghost signal is too weak and scene-dependent to help even as a feature. Together with exp07 (alarm fusion) and exp12-C (a third of observable double tips are hard even in matched twins), double tips stay the main open limitation. Not adopted.
- **Next action:** no ghost extraction for synthTrain2/synthHard. Candidate for freeze stays `exp10_n3000_hard` (pending exp14 counterfactual negatives).

### EXP-20261215-15 — Improvement headroom, oracle and latency-vs-false-alarm operating points (ANALYSIS; decisive for model choice)

- **Date:** 2026-12-15 · **Author:** Claude · **Commit:** uncommitted
- **Method:** no training; existing predictions on the 150 official train scans. exp13 p_deg regenerated with exp13's own code (0 trigger mismatches vs leaderboard). Details and tables in `experiments/exp15_headroom/REPORT.md`; results `results/metrics/exp15_headroom.json`, `exp15_fix_value_exp10_hard.csv`, figure `results/figures/exp15_latency_vs_fa.png`.
- **Key results:**
  - **Physics floor** (first observable line − onset): 18.6 lines mean (4 scans are unobservable). Of exp10_hard's 154.5 lines, valid detections contribute 59.1, premature 42.9, missed 52.5.
  - **Oracle (hindsight):** D3 + exp09 + exp10_hard 131.0 vs 154.5 for the best single model; all 7 models 114.7. Errors are strongly correlated (phi 0.59–0.72). Headroom is below the ~65-line resolution, so **no evidence fusion**.
  - **Operating points:** exp10_hard barely depends on the threshold (156.8 / 155.7 / 153.6 at 0 / 1 / 2 clean FAs), while exp09 does (234.6 / 175.5 / 171.2). **At the strict CV policy (0 of 24 clean alarms allowed): exp10_hard vs exp09 −69.7 [−95.8, −46.0]**, vs D3 −106.3 [−141, −73]. At the leaderboard policy: −19.5 [−42, +0.6].
  - **exp13:** its fewer early alarms persist at matched FA (4 vs 13 at 2 FAs) but cost more misses at every level → worse everywhere. Not a threshold artefact, and not useful information.
  - **exp10_hard errors:** the 15 premature alarms don't change with τ, fire a median 356 lines early, and 11/15 are at 1 nm/px. They are confident scene-driven alarms, the exp12-B mechanism. Fix value: double tips 40.8 of 73.3 lines; 4 unobservable double tips (8.3 lines) cannot be fixed.
- **Conclusions:** (1) exp10_hard is the freeze candidate, with a margin threshold that is nearly free for this model; this removes the 3/30 FA concern. (2) exp14 targets the right error. (3) Stop fusion and ghost work.
- **Caveat:** the in-sample curves use the same 150 scans for τ and latency (comparison only). The strict policy was proposed beforehand as a "margin" but first evaluated here; declare it.

### EXP-20261215-14 — Counterfactual negatives: training on surface-switch scans (MIXED: invariance achieved, official latency worse)

- **Date:** 2026-12-15 · **Author:** Claude (Sonnet agent); leaderboard numbers and strict-τ analysis by Claude · **Commit:** uncommitted
- **Hypothesis:** adding clean-tip surface-switch scans (plus switch + degradation positives) teaches tip-vs-sample invariance and removes exp12-B false alarms, without hurting official performance; it might also reduce the scene-driven official premature alarms.
- **Method:** synthSwitch (400 scans, seed 2026121514): 70 % clean tip + switch at a random row in [150, 900] (50 % category switch, 25 % reseed, 25 % ±5/15 nm height step), 30 % switch + degradation at an independent onset; pitch-balanced. Held-out switchTest (seed 2026121515): 60 clean switch + 20 switch + degradation. `exp14_hard_switch` = exp10_hard training sets + synthSwitch, exp10 hyperparameters, k = 0 selected on synthA. Seeds asserted disjoint from all manifests. `experiments/exp09_learned/extract.py` gained an optional `EXTRACT_WORKERS` env var (default 3 unchanged).
- **Config / results:** `experiments/exp14_switch/` (REPORT.md, run.log), `results/metrics/exp14_summary.json`, leaderboard `exp14_hard_switch`, model `data/processed/exp14/model_exp14_hard_switch.pkl`
- **switchTest (τ from synthA clean):** clean-tip alarm rate **exp10_hard 24/60 = 40 % [29, 53] → exp14 6/60 = 10 % [5, 20]** (McNemar p = 4e-5). Category switch 22/30 → 3/30. Reseed 1/15 → 2/15. Height step 1/15 → 1/15. Switch + degradation (n = 20): 13 valid for both models; premature 5 → 1; missed 2 → 6.
- **Official train:**
  | | FA | v/p/m | mean / median | double-tip valid |
  |---|---|---|---|---|
  | exp10_hard | 3/30 | 93/15/12 | 154.5 / 60.5 | 16 |
  | exp14 | 2/30 | 88/16/16 | 169.6 / 81.0 | 12 |
  - Paired exp14 − exp10_hard: **+15.2 [+1.1, +29.4]** (leaderboard τ); **+20.3 [+1.2, +36.6]** (strict τ, 0 of 24: exp14 FA 2/30, 89/9/22, 176.9); double tips +36 [13, 63]. vs exp09 −4.3 [−28, +18].
- **Observations:**
  1. The intervention does what it was designed for in simulation: switch-induced false alarms fall from 40 % to 10 %.
  2. **The official early-alarm count barely changes** (15 → 16), but the scans change: 12 shared, **3 removed** (007 bacteria, 045 circular fibres, 109 bacteria with an empty reference) and **4 new** (001, 005, 006, 024). *Correction (same day): an earlier version said sample changes are "not the cause"; that was too strong. Switch training fixes some alarms (including an empty-reference case, where objects scrolling into a bare field resemble a switch) and creates about as many new ones.* At strict τ: 7 shared, 8 removed, 2 new, but misses 12 → 22.
  3. Invariance costs sensitivity (misses 12 → 16; double tips 16 → 12). This is physically expected: a tip change *is* an apparent texture change, so learning to discount texture changes also discounts part of the tip evidence. There is an **invariance–sensitivity trade-off**.
- **Threats to validity:** single training seed (1000-scan draws varied by ~33 lines in exp10), so the +15 may partly be seed noise; switchTest uses the same generator as the training data (the 10 % may be optimistic); simulation evidence only.
- **Next action:** exp16: (a) dose curve of the counterfactual fraction (0/100/200/400) to map the trade-off; (b) budget-matched 2×2 (hard set × counterfactuals) with 3 seeds, so seed noise and interaction can be judged on switchTest and official CV.

### EXP-20261215-17 — What drives the official premature alarms? (DIAGNOSTIC)

- **Date:** 2026-12-15 · **Author:** Claude · **Commit:** uncommitted
- **Motivation:** exp14 removed switch-induced alarms but not the 15 official premature alarms of exp10_hard, so they are not caused by abrupt surface changes.
- **Method:** `experiments/exp17_premature_diag/diagnose.py`, no training. Per-line texture of the levelled trace (robust std; 95–5 % range). Departure z: a causal 16-line mean compared with the reference block (lines 0–102). Compared premature vs valid vs clean (exp10_hard, fold τ), plus the 10 simulator confounder parameters. Results: `results/metrics/exp17_premature_diag.json`, `_per_scan.csv`.
- **Results:**
  - **Confounders (drift, settle, tilt, bow, line/sensor noise, parachuting): no association** with premature alarms (smallest Mann–Whitney p = 0.06 of 10 tests).
  - **Texture departure before onset is much larger on premature scans:** median max |z| (range statistic) 16.2 vs 2.5 valid and 3.7 clean (premature vs valid p = 0.0003). 9/15 premature scans exceed |z| = 10, vs 23/93 valid and 8/30 clean.
  - **Two subtypes:**
    1. **Empty reference block (5 scans: 087, 103, 109, 127 bacteria; 090 pores; all 1 nm, analytic).** Lines 0–102 are almost bare substrate (reference MAD ≈ 0). The alarm fires when the first objects enter the field (|z| in the hundreds to thousands). The reference is unrepresentative, so the detector reads "new structure" as tip change. About 8 lines of fix value.
    2. **No texture change at the trigger (≈ 8 scans: 031, 054, 058, 140, 004, 007, 012, 003):** |z| ≈ 0 at the trigger line. **Hypothesis (untested):** loss of *evidence of sharpness*. In stretches without sharp features, a sharp and a blunt tip render alike, and the tip-bound/certificate inputs drift toward "blunt". About 24 lines of fix value.
  - 8/30 clean scans also show large departures without alarming, so heterogeneity is necessary but not sufficient.
- **Implications:** the reference design (fixed lines 0–102) is a physical weak point for sparse samples. Candidate remedies: (a) synthetic scans with initially empty fields; (b) a reference-informativeness input (e.g. the reference MAD or number of informative certificate lines) so the model can discount evidence from an empty reference; (c) for subtype 2, test the sharpness-evidence hypothesis with the certificate-informativeness trajectory before the trigger. Not run yet.
- **Addendum (subtype-2 hypothesis test, same day):** using the model's own cached inputs (exp09 features of official train), medians over the 32 lines before the trigger (descriptive; n is small):
  | group | n | inf_cert (fraction of informative certificate lines) | lowdev_cert (16-line best-case bound vs reference, log) | lowdev_comb |
  |---|---|---|---|---|
  | subtype-2 premature | 8 | 0.56 (0.77 just after the reference) | **0.89** | 0.87 |
  | valid triggers | 93 | 1.00 | 0.17 | 0.21 |
  | clean scans at their peak line | 25 | 0.85 | 0.05 | 0.16 |
  | subtype-1 premature | 5 | 0.00 (0.08 in the reference) | 0.03 | 0.79 |
  - **Supported:** before subtype-2 alarms the *upper* bound on the apex radius loosens a lot (≈ 2.4× in radius) while the informative fraction drops. The scene stops containing features sharp enough to certify a sharp tip. Real degradations show a modest, consistent rise in a fully informative bound.
  - **Physical reading:** an upper bound can prove a tip is still sharp, but a loosening bound does not prove blunting. The model treats "can no longer certify sharpness" as "blunt". A principled remedy is to model the bound as censored evidence, e.g. inputs that use the bound only where it is informative, or training scenes whose sharp-feature density varies along y. Not run yet.

### EXP-20261215-18a — Observability-aware gating, stage 1: post-hoc censoring of the frozen exp10_hard evidence (NEGATIVE, informative)

- **Date:** 2026-12-15 · **Author:** Claude · **Commit:** uncommitted
- **Hypothesis:** an uninformative upper bound means "cannot certify sharp", not "blunt"; zeroing positive evidence on uninformative lines (censoring), an empty-reference warm-up, or an absolute "certified sharp" veto should remove exp17's premature alarms at little cost.
- **Method:** `experiments/exp18_observability/gate.py`. Frozen exp10_hard model (G0 reproduces its p_deg to 3e-8). Variants modify the per-line LLR before the CUSUM using causal indicators that are already model inputs:
  - B_line / B_win{t}: positive LLR → 0 on uninformative lines / when the 16-line informative fraction < t;
  - A_warm{n}: empty reference (ref_inf_cert < 0.2) → no positive evidence until n lines after content appears; the reference is not updated;
  - AB: both;
  - V_veto{q}: positive LLR → 0 where the certificate is within the healthy-tip range (q-th percentile of synthTrain healthy certificates: 1 nm 10/19/28 nm, 5 nm 12/15/20 nm for q = 50/75/90).
  Selection on synthA; official CV at leaderboard and strict τ; paired bootstrap vs G0. Results: `results/metrics/exp18_gate_summary.json`.
- **Results:** synthA selects **G0 (no gating)**. Official, paired vs G0 (leaderboard τ / strict τ):
  | variant | v/p/m (leaderboard τ) | Δ m1 | Δ strict | double-tip valid |
  |---|---|---|---|---|
  | G0 | 93/15/12 | – | – | 16 |
  | B_line | 87/8/25 | +26.9 [+3, +57] | +51.1 [+25, +84] | 15 |
  | B_win 0.25 | 89/7/24 | +23.4 [+2, +50] | +50.0 [+25, +82] | 15 |
  | A_warm 64 | 91/13/16 | +10.6 [−7, +32] | +10.5 [−7, +31] | 15 |
  | V_veto 50 | 87/15/18 | +25.1 [+8, +47] | +25.4 [+9, +47] | **11** |
  | V_veto 90 | 73/16/31 | +82.2 [+50, +121] | +79.5 [+49, +118] | **6** |
  Censoring halves premature alarms (15 → 7–8) but doubles misses (12 → 24–28). The veto removes no premature alarms and destroys double-tip detection.
- **Why (checked on official train, informative fraction of certificate lines before onset → after first observable + 50):** blunting 0.98 → **0.75**, debris 0.96 → **0.80**, fracture 0.99 → 0.92, double tip 1.00 → 0.99. **Real degradation itself makes the certificate uninformative**: a blunted tip erases exactly the sharp features that would certify sharpness. Uninformativeness is therefore *genuinely ambiguous evidence*, produced both by smooth scenes and by blunting. Censoring it discards real degradation evidence. The veto fails because an upper bound on apex radius says nothing about extra apexes (double tip, debris).
- **Corrected principle:** "failure to certify a sharp tip is not *by itself* evidence of blunting". Its weight must depend on whether the scene is *expected* to be informative. A single line cannot resolve this (the tip–sample identifiability limit). Context can: scene continuity, whether the scene was certifiable before, and tip-independent descriptors. Hand-set gates cannot encode this; a model trained on scenes where informativeness changes for non-tip reasons can.
- **Next action:** stage 2 = variant D: train with obsTrain (density-varying scenes, being generated) at a matched budget and seeds; evaluate on obsTest (fresh scenarios S0–S6) + official CV at matched FA. Interventions A/B/C as hand-coded gates are dropped (negative).

### EXP-20261215-16 — Budget-matched 2×2 (hard set × counterfactual switch set) + dose curve, 3 seeds (TRADE-OFF CONFIRMED; seed variance exposed)

- **Date:** 2026-12-15 · **Author:** Claude (Sonnet agent); per-seed strict-τ values checked by Claude · **Commit:** uncommitted
- **Design:** fixed budget of 3000 synthetic training scans; S = synthTrain ∪ synthTrain2, H = synthHard (400), W = synthSwitch (400). Cells: base (3000 S), hard (2600 S + H), switch (2600 S + W), hard_switch (2200 S + H + W), hard_w100, hard_w200. Seeds 0–2 choose the S/W subsets. exp10 hyperparameters; k chosen on synthA. Not registered on the leaderboard. Files: `experiments/exp16_tradeoff/` (REPORT.md), `results/metrics/exp16_summary.json`, `results/figures/exp16_tradeoff.png`.
- **Results (mean ± SD over seeds; LB = leaderboard τ, ST = strict τ):**
  | cell | latency LB | latency ST | prem/miss LB | double-tip valid | switchTest clean alarms |
  |---|---|---|---|---|---|
  | base | 171.0 ± 6.7 | 179.6 ± 10.6 | 10.0/23.7 | 11.0 | 27.8 ± 12.3 % |
  | hard | **155.3 ± 1.7** | 180.2 ± **29.0** (153 / 211 / 177) | 15.0/13.7 | 14.7 | 41.1 ± 1.9 % |
  | switch | 175.8 ± 14.4 | 185.6 ± 13.1 | 9.3/26.0 | 10.0 | **8.9 ± 2.5 %** |
  | hard_switch | 173.3 ± 12.5 | 198.1 ± 41.8 | 10.7/19.0 | 12.0 | 10.6 ± 4.2 % |
  | hard_w100 | 180.7 ± 13.6 | 223.3 ± 54.4 | 8.0/26.7 | 10.0 | 20.0 ± 1.7 % |
  | hard_w200 | 171.0 ± 18.5 | 194.8 ± 25.6 | 11.3/21.7 | 12.0 | 18.9 ± 2.5 % |
- **Effects** (bootstrap over scans with seeds averaged, so too narrow: training-draw noise is excluded):
  - Latency LB: hard −9.0 [−24, +4]; switch +11.4 [+0.7, +22]; interaction +13.2 [−1, +28].
  - switchTest alarms: hard +7.5 pts [+2.8, +11.9]; switch −24.7 pts [−35, −15]; interaction −11.7 pts [−21, −3].
- **Conclusions:**
  1. **The invariance–sensitivity trade-off is real.** Switch training cuts switch-induced false alarms 3–4× consistently. It costs about 10–20 official lines, which is not resolved against the ~65-line limit. The dose curve shows no sweet spot: the first 100 W scans already cost latency.
  2. **The hard set's gain at the leaderboard τ is consistent across seeds** (hard beats base by 15.6 ± 5.4 in all 3 seeds).
  3. **Its advantage at strict τ is NOT robust** (SD 29; seeds 153 / 211 / 177). The strict τ is set by the single highest clean-scan peak, so it is dominated by training-draw variance.
- **Correction to EXP-15:** the strict-τ result "exp10_hard vs exp09 −69.7 [−96, −46]" is a property of the *specific trained exp10_hard model* (3400 scans), not of the hard-set recipe; its CI covers scan resampling only. It remains a valid statement about that frozen model but must not be generalised.
- **Next action:** reduce training-draw variance of the clean-tail peak by **seed-bagging** (average the per-line LLR of several models trained on different subsets: one evidence stream, not alarm fusion). Test whether this stabilises strict-τ performance.

### EXP-20261215-19 — Seed-bagging the hard recipe: one averaged evidence stream (POSITIVE for robustness)

- **Date:** 2026-12-15 · **Author:** Claude · **Commit:** uncommitted
- **Hypothesis:** exp16 showed that strict-τ performance depends on the training draw (SD 29). Averaging per-line LLRs of models trained on different subsets (one evidence stream, one CUSUM, one FAR budget, unlike exp07's alarm fusion) reduces the variance of the clean-tail peak.
- **Method:** `experiments/exp19_bagging/run.py`. 9 models; each = synthHard (400) + 2600 of synthTrain ∪ synthTrain2 (seed s = 0..8); exp10 hyperparameters. Bagged LLR = mean of member LLRs; k chosen on synthA; official CV at leaderboard τ (m = 1) and strict τ (m = 0). Models in `data/processed/exp19/`, summary `results/metrics/exp19_bagging_summary.json`, log `experiments/exp19_bagging/run.log`.
- **Results (official train, mean latency):**
  | | leaderboard τ | strict τ |
  |---|---|---|
  | 9 single members | 160.3 ± 4.2 (153.8–166.0) | **185.4 ± 27.0** (153.2–236.8) |
  | 3 bags of 3 | 162.2 ± 5.0 | **171.4 ± 14.1** (158.9–186.6) |
  | bag of 9 | 161.4 (FA 2, 90/17/13, double tip 14) | **166.0** (FA 2, 90/13/17) |
  | exp10_hard (one model, 3400 scans) | 154.5 | 156.6 |
  bag9 vs exp10_hard at leaderboard τ: +7.0 [−2.1, +19.3] (no resolved difference); vs exp09 −12.5 [−37, +10].
- **Observations:**
  1. Bagging **halves the training-draw spread at strict τ** (SD 27 → 14) and improves the average strict-τ latency (185 → 171 → 166). Leaderboard-τ performance is unchanged.
  2. The frozen exp10_hard sits at the lucky end of the member distribution. Its 156.6 at strict τ should not be expected on new clean scans; a bag's performance is the more reliable estimate.
  3. **The clean tail is set by the same few scans across models**: scan_train_038 (real-AFM-derived DNA, afMLevel, 5 nm) tops 7 of 13 streams, then 032 (linear fibres, 1 nm), 066 and 074. The false-alarm threshold is largely set by the sim-to-real gap (exp04: real-DNA scenes are out of the simulator distribution).
- **Cost:** 9× inference per line (HGB single-row predict ≈ 3 ms → ~30 ms/line). That is well within the 400–1000 ms line period at 1–2.5 Hz.
- **Next action:** recipe candidate = bag of hard-recipe models (fallback: frozen exp10_hard). Variant D (obsTrain) should be trained as a bag too, so comparisons are matched.

### EXP-20261215-18b — Fresh observability scenarios: how do the current detectors behave? (CAUSAL CONFIRMATION of exp17 subtype 2)

- **Date:** 2026-12-15 · **Author:** Claude (scenario generation by a Sonnet agent; evaluation by Claude) · **Commit:** uncommitted
- **Scenario sets** (`experiments/exp18_observability/gen/`; figure `results/figures/exp18_scenarios.png`). Analytic surfaces are modulated by a smooth Gaussian-blurred mask whose coverage follows a prescribed profile along y (smoothstep ramps, no hard seams; "normal" coverage 0.6–0.9; substrate = 3rd–10th percentile), then simulated with the official twin. Seeds are asserted disjoint from all manifests.
  - **obsTest:** 280 scans; 40 per scenario, 20 per pitch. S0 healthy + constant mask; S1 empty reference; S2 decreasing density; S3 increasing density; S4 degradation in an informative scene; S5 degradation in an uninformative (5–15 % coverage) scene; S6 density ramp + independent degradation.
  - **obsTrain:** 420 scans, 60 per scenario.
  - **Sanity check (median informative-certificate fraction, rows 0–102 → 600–700):** S0 1.00 → 1.00; **S1 0.00 → 1.00**; **S2 1.00 → 0.32**; S3 0.37 → 0.97; S5 0.31 → 0.24. Unobservable degradations in obsTest: S5 4/40, S6 7/40.
- **Evaluation:** `experiments/exp18_observability/obs_eval.py`, frozen detectors, τ from synthA clean or official-train clean (never val). Results: `results/metrics/exp18_obs_eval.json`.
- **Healthy-tip alarms (τ from official-train clean):**
  | | S0 const. | S1 empty ref | **S2 density ↓** | S3 density ↑ |
  |---|---|---|---|---|
  | exp09 | 6/40 | 5/40 | **23/40** | 7/40 |
  | exp10_hard | 6/40 | 6/40 | **24/40** | 13/40 |
  | bag9 | 4/40 | 5/40 | **24/40** | 14/40 |
  | exp14_switch | 2/40 | 2/40 | **19/40** | 6/40 |
  Degraded, valid detections (exp10_hard, same τ): S4 26/40 (mean 208); S5 21/40, of which 21/36 observable (mean 296); S6 21/40 (mean 264).
- **Paired (exact McNemar vs exp10_hard):**
  - exp14_switch has fewer healthy S1–S3 alarms (17 vs 1 discordant, **p = 1.4e-4**) with no loss of degraded detections (p = 0.79);
  - bag9 is indistinguishable from exp10_hard (p ≥ 0.29);
  - exp09 detects fewer degradations (p = 0.007).
- **Observations:**
  1. **A healthy tip scanning into a sparser region alarms in ~60 % of cases (S2), for every model.** This causally confirms exp17 subtype 2, "loss of certifiable sharpness is read as blunting", with controlled scenes in which only feature density changes.
  2. **An empty reference (S1) is *not* a problem in simulation** (5/40 ≈ S0 rate). The official subtype-1 alarms (bacteria at 1 nm) need another explanation: perhaps the specific bacteria geometry, or the fact that the reference is empty *and* the scene later loses density. Hypothesis downgraded.
  3. The S0 mask control alarms at 10–15 %, above the ~5 % design rate, so the masked scenes are themselves slightly out of distribution. Compare against S0, not against 5 %.
  4. Degradations in uninformative scenes (S5) are detected less often and later. This is the physical identifiability limit.
  5. Switch training (exp14) transfers partially to density changes: S2 24 → 19.
- **Caveat:** obsTest is simulation from the same generator family as obsTrain (variant D will be in-distribution on it), and τ comes from other data.

### EXP-20261215-18c — Variant D: training on density-varying scenes (obsTrain), bag of 9 (POSITIVE at matched k; k selection unreliable)

- **Date:** 2026-12-15 · **Author:** Claude · **Commit:** uncommitted
- **Method:** `experiments/exp18_observability/train_D.py`. Bag of 9, budget-matched to exp19 bag9: member s = synthHard (400) + obsTrain (420) + the first 2180 of bag9 member s's synthTrain ∪ synthTrain2 permutation (nested, so the comparison is paired). exp10 hyperparameters. Models in `data/processed/exp18/modelD_seed*.pkl`, results `results/metrics/exp18_variantD_official.json`, `exp18_obs_eval.json`, logs `experiments/exp18_observability/{train_D,obs_eval_D}.log`.
- **Protocol result (synthA k selection):** synthA selected **k = 2** (synthA means 174.1 / 194.1 / 154.4 at k = 0/1/2: non-monotone, so selection is noisy on 80 degraded / 20 clean scans). At k = 2: official LB 185.0 (84/8/28), strict 187.3; vs bag9 +23.6 [−0.8, +52.1]. On obsTest it cuts healthy alarms S1–S3 from 43 to 12 (McNemar p = 9e-10) but loses degraded detections (p = 0.05; S5 18 → 13).
- **Diagnostic at matched k** (not a selection; official numbers were looked at):
  | | official LB mean (v/p/m) | strict | obsTest healthy alarms S0 / S1 / S2 / S3 | degraded S4–S6 valid / premature / missed |
  |---|---|---|---|---|
  | bag9 k = 0 | 161.4 (90/17/13) | 166.0 | 4 / 5 / 24 / 14 | 64 / 23 / 33 |
  | **bagD k = 0** | **160.4** (93/13/14), vs bag9 −1.0 [−18, +17] | 167.0 | **3 / 0 / 14 / 5** | 67 / **7** / 46 |
  | bag9 k = 1 | – | – | 4 / 3 / 22 / 9 | 61 / 16 / 43 |
  | bagD k = 1 | 162.0 (90/13/17) | 166.1 | 2 / 0 / 11 / 5 | 62 / 8 / 50 |
- **Observations:**
  1. **At matched k, variant D more than halves healthy-tip alarms caused by changes in observability** (S1–S3: 43 → 19 at k = 0) and cuts premature alarms on degraded scenes from 23 to 7, **at no official cost** (160.4 vs 161.4).
  2. The official cost seen under the pre-declared protocol came from the k choice, not from the training data. synthA (100 scans) is too small for reliable k selection.
  3. Remaining cost: some early alarms become misses in uninformative scenes (S5/S6). That is the identifiability limit again; the model now abstains rather than guesses.
  4. obsTest is in-distribution for D (same generator family as obsTrain), so the scenario gains are optimistic. The official CV (independent of obsTrain) shows neutrality, not improvement.
- **Next action:** EXP20, a larger pre-declared selection set synthB (500 scans, 100 clean, seed 2026121520) to re-select k for bag9 and bagD without using official data. Then the final comparison.

### EXP-20261215-20 — Pre-declared k selection on a larger synthetic set (synthB) + final candidate comparison (DECISION)

- **Date:** 2026-12-15 · **Author:** Claude · **Commit:** see git log
- **Why:** synthA (100 scans, 20 clean) gave non-monotone, unreliable k selection (exp18c). synthB was declared before any result was seen: 500 standard analytic scans, class × pitch balanced, 100 clean, master seed 2026121520, seeds asserted disjoint from all manifests (`experiments/exp20_selection/generate_synthB.py`). Same selection rule as before (τ = official rule on synthB clean, 5 of 100 may alarm; lowest mean latency; ties → fewer premature).
- **Run:** `experiments/exp20_selection/select_and_compare.py`, log `run.log`, results `results/metrics/exp20_selection.json`; leaderboard `exp20_bagD_k1`, `exp20_bag9_k0`.
- **Selection (synthB mean latency at k = 0 / 1 / 2 → chosen):** exp10_hard 150.2 / 146.3 / 161.2 → k = 1; bag9 148.3 / 152.4 / 162.6 → k = 0; bagD 159.3 / 150.0 / 157.2 → k = 1; exp14_switch 164.5 / 154.9 / 159.3 → k = 1.
- **Official train at the selected k:**
  | | FA | v/p/m | mean / median | strict | Δ vs baseline [95 % CI] |
  |---|---|---|---|---|---|
  | exp10_hard (k = 1) | 2/30 | 90/13/17 | 167.1 | 165.4 | – |
  | bag9 (k = 0) | 2/30 | 90/17/13 | 161.4 / 63.0 | 166.0 | −159.8 [−206, −119] |
  | **bagD (k = 1)** | 2/30 | 90/13/17 | **162.0 / 50.5** | 166.1 | **−159.3 [−202, −121]** |
  | exp14_switch (k = 1) | 2/30 | 90/12/18 | 168.4 | 175.9 | – |
- **Paired comparisons** (official: bootstrap over scans; obsTest: exact McNemar, τ from official-train clean):
  - **bagD vs bag9:** official +0.6 [−18, +25], strict +0.1 [−18, +23] (no difference). obsTest healthy-tip alarms (S1–S3) **27 fewer** (27 vs 0 discordant, **p = 1.5e-8**). Degraded valid detections unchanged (13 vs 11, p = 0.84). **Premature alarms on degraded scenes 16 fewer** (16 vs 1, **p = 2.7e-4**).
  - bagD vs exp10_hard: official −5.1 [−18, +9]; healthy alarms 17 fewer (p = 7e-4); degraded valid p = 0.48.
  - bag9 vs exp10_hard: official −5.7 [−24, +11]; strict +0.6 [−15, +15].
  - exp14_switch vs bag9: official +7.0 [−9, +24], strict +9.9 [−8, +30]; healthy alarms 24 fewer (p = 1e-7), but 14 vs 8 degraded valid lost.
- **obsTest healthy-tip alarms, S0 / S1 / S2 / S3:** exp10_hard 5/1/20/10; bag9 4/5/24/14; **bagD 2/0/11/5**; exp14 2/1/15/3.
- **Conclusions:**
  1. Under the pre-declared protocol, **all four candidates are statistically indistinguishable on official train (161–168 lines)**. The earlier 154.5 of exp10_hard came from the synthA-selected k = 0; with the more reliable synthB selection it is 167.1. Report the protocol-consistent numbers.
  2. **bagD is the recommended final detector.** It matches the others on official latency and false alarms, is significantly more robust to observability changes with a healthy tip, has fewer premature alarms on degraded scenes, and loses no detections. As a bag, it also has lower training-draw variance (exp19).
  3. Fallback: bag9 (same architecture without obsTrain); then the frozen exp10_hard.
- **Caveats:** obsTest is in-distribution for bagD (same generator family as obsTrain); robustness evidence is simulation-only; ms/line for the bags is estimated (~30), not yet measured; official val is still untouched.
- **Next action:** freeze bagD (k = 1) → measure per-line latency and run the causality audit on the online implementation → set the final τ on the pooled 40 clean scans with a margin → one locked val evaluation → integrate classifier and reconstruction → rerun exp12 physics tests and an ablation on the frozen model.

### EXP-20261215-21 — Freeze the final detector (bagD) and verify the online implementation (PASS)

- **Date:** 2026-12-15 · **Author:** Claude · **Commit:** see git log
- **Method:** `experiments/exp21_freeze/freeze.py` bundles the 9 variant-D members with k = 1 (synthB-selected), clip 5, s0 10 into `data/processed/final/tipguard_bagD.pkl` (git-ignored; rebuilt by the script). The online detector is `src/models/tipguard.py::TipGuardDetector`, the official `step()` contract, subclassing the tested `LearnedDetector` and averaging member LLRs per line. It is run line by line through the official harness on 4 official-train scans (1 and 5 nm/px). Results `results/metrics/exp21_freeze.json`, log `experiments/exp21_freeze/run.log`.
- **Results:**
  - online `p_deg` equals the offline cached-feature computation (max |diff| ≤ 1.1e-16);
  - **official `audit_causality` passed** on all 4 scans (cuts at lines 300 and 600, decoy future lines);
  - **wall time 7.5–11.8 ms per line** (mean 9.4; 1 nm 7.5–9.5, 5 nm 11.8) on an M5 MacBook Air, vs a line period of 400–1000 ms at 1–2.5 Hz.
  - The leaderboard entry `exp20_bagD_k1` was corrected from an estimated ~30 ms to the measured 9.44 ms/line.
- **Status:** the final detector is frozen. Next: final τ on the pooled 40 clean scans with a margin → one locked val evaluation; attach classifier and reconstruction.
