# EXP-20261215-09 — Learned per-line evidence trained ONLY on simulator scans

**Question:** can a detector trained purely on scans from the official digital twin (no official scans seen) beat the official baseline on the official train split?

**Pipeline:** `extract.py` (features) → `train_eval.py --curve` (train, select k, evaluate, learning curve) → `audit_timing.py` → `plots.py`. Config: `config.json`. Code: `src/models/learned_detector.py`. Tests: `tests/test_learned_detector.py` (4 pass: online == offline matrix at 1 and 5 nm/px; decoy-future causality; labels).

## Setup
- **Training:** 1000 synthTrain scans (exp04; official twin recipe; balanced class × pitch; analytic surfaces; seeds disjoint from official manifests and synthA, checked), giving 912,400 labelled lines.
- **Labels:** positive = y ≥ first_observable_line; negative = clean and pre-onset lines; lines < 103 and invisible post-onset lines excluded.
- **Model:** HistGradientBoosting (same hyperparameters as exp03 D3), 41 causal inputs per line. Log-odds minus the prior feed a CUSUM (clip 5, s0 10).
- **Selection:** k ∈ {0, 1, 2} was chosen on **synthA** (held-out synthetic) → **k = 1**. Official train was *not* used for any choice.
- **Evaluation:** shared harness `src/evaluation/cv_eval.py` on all 150 official train scans (τ per fold from training-fold clean scans), identical to every other leaderboard entry.

## Result (official train, unseen by the model)

| | FAR | valid / premature / missed | mean / median latency | valid-only median | Δ mean vs baseline [95 % CI] |
|---|---|---|---|---|---|
| **EXP09** | 2/30 | **86 / 13 / 21** | **173.9 / 62.5** | 35 | **−147.3 [−190, −108]** |
| Official baseline | 2/30 | 50 / 13 / 57 | 321.2 / 232.0 | 85.5 | ref |

Mean latency, EXP09 vs baseline:
- By class: blunting 148 vs 210 · fracture 125 vs 324 · double tip 349 vs 504 (10 valid vs 0) · debris 74 vs 248.
- By pitch: 1 nm/px 225 vs 332 · 5 nm/px 123 vs 310.
- By surface source: analytic 158 vs 312 (n = 105 degraded) · SimuScan 178 vs 287 (n = 7) · **afMLevel (real AFM bases) 377 vs 479 (n = 8; 3 valid / 1 premature / 4 missed vs 2/0/6)**.

The k values that were *not* selected, on official train (reported for transparency, not used for choice): k = 0 → 207.4 (84/9/27); k = 2 → 173.1 (83/9/28).

## Learning curve (`results/figures/exp09_learning_curve.png`)
Official mean latency vs number of synthetic training scans (mean over 3 balanced subsets): 50 → 257 · 100 → 244 · 200 → 217 · 400 → 196 · 1000 → 174. It is still improving at 1000, so more simulated data would likely help. synthA is noisier (only 20 clean scans set τ there).

## Runtime and causality
- Official `harness.run_scan` + `audit_causality` (cuts 300, 600) **passed** on 3 train scans. Online p_deg equals the offline matrix pipeline to ≤ 3e-8.
- **7.0 ms/line at 1 nm/px, 12.9 ms/line at 5 nm/px** (M5, single process). The 5 ms target is missed, mostly because of the official certificate's ×5 upsampling at 5 nm/px and per-row `predict_proba`. Still negligible against the 0.4–1 s line period.

## Failure cases
- False alarms: scan_train_066 (linear fibres, 1 nm) and scan_train_116 (beads, 1 nm), both around line 650.
- **Premature 13** (10 at 1 nm/px; median 358 lines early): circular fibres 4, bacteria 3, pores 2. These remain the largest loss, since each costs N_y − y₀.
- Missed 21, of which **16 are double tips** (2 unobservable). Double tips remain the weakest class.
- Real-surface (afMLevel) scans generalise worse than analytic ones; n = 8, so the estimate is very uncertain.

## Caveats
- Train-split evaluation only. Val untouched.
- The synthetic data come from the **same simulator as the test data**. Gains may partly reflect simulator-specific cues and may not transfer to real instruments. Real-surface performance (n = 8) is the only out-of-distribution evidence, and it is weaker.
- Organizer permission to train on simulator data is **pending** (question 3 in docs/organizer_email.md). The starter notebook does describe the simulator as usable for generating training data.
- FAR is estimated from 30 clean scans (6 per fold).
- No class output yet (class_probs uniform over 1–4).

## Recommendation
Adopt synthetic-trained evidence + CUSUM as the primary detector candidate, then:
1. Scale synthTrain (the learning curve is still falling).
2. Add the exp02 ghost score / exp03 bounds as inputs or ensemble members for double tips.
3. Target premature triggers at 1 nm/px (e.g. hard-negative mining on clean scene types).
4. Speed up 5 nm/px (cheaper certificate).
5. One logged val check before freezing.
