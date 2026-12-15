# EXP14 counterfactual negatives (SIMULATION EVIDENCE ONLY; analytic synthetic surfaces)

Goal: remove the EXP12 weakness (clean tip + mid-scan surface change alarms the detector) by training on such scans as negatives.
Scripts: `generate.py` (reuses exp12 `build_surface/build_schedule`, official `simulate_scan`, `synth.observability`), `train_eval.py` (imports the exp10 protocol functions unchanged), `config.json`, `run.log`. Numbers: `results/metrics/exp14_summary.json`, `results/metrics/exp14_switchTest_*_per_scan.csv`, `results/metrics/leaderboard/exp14_hard_switch*`. Model: `data/processed/exp14/model_exp14_hard_switch.pkl` (same dict format as exp10).

## Data
- synthSwitch (400, master seed 2026121514): 280 clean-tip (140 category switch / 70 same-category reseed / 70 height step +-5,+-15 nm) + 120 switch+degradation (60/30/30; 4 kinds cycled), switch row U[150,900], onset U[150,900] at least 50 rows from the switch, pitch balanced 1/5 nm/px per (type, degraded) cell. All 120 degraded scans have first_observable_line >= 0.
- switchTest (80, master seed 2026121515): 60 clean (30/15/15; 31 at 1 nm, 29 at 5 nm) + 20 switch+degradation (10/5/5; 11 at 1 nm, 9 at 5 nm).
- Seed disjointness asserted against official train+val manifests (seed fields only; no labels/data of val used), all other synth manifests and exp12 (plan.json + replayed exp12 group-A tip seeds). Features cached under data/processed/exp09/feats/{synthSwitch,switchTest}.

## Official train (150 scans, trained=False protocol; tau per fold from training-fold clean scans)
Selected k = 0.0 on synthA (k=0: lat 185.4, 63/2/15; k=1: 194.4; k=2: 189.6). Trained on 3800 scans / 3.46 M lines, 56 s.

| model | mean lat | median | FA /30 | valid/prem/miss | double-tip valid (mean lat) | 1 nm mean (FA, v/p/m) | 5 nm mean (FA, v/p/m) | Δ vs baseline [95% CI] |
|---|---|---|---|---|---|---|---|---|
| exp09_synth_hgb | 173.9 | 62.5 | 2 | 86/13/21 | 10 (348.9) | 225.3 (2, 38/10/12) | 122.6 (0, 48/3/9) | -147.3 [-190.1,-108.2] |
| exp10_n3000_hard | 154.5 | 60.5 | 3 | 93/15/12 | 16 (287.1) | 208.2 (1, 42/11/7) | 100.8 (2, 51/4/5) | -166.8 [-211.4,-126.5] |
| exp14_hard_switch | 169.6 | 81.0 | 2 | 88/16/16 | 12 (323.2) | 220.3 (2, 38/11/11) | 119.0 (0, 50/5/5) | -151.6 [-196.4,-111.2] |

Paired bootstrap (2000, seed 20261215; per-scan latency of the 120 degraded scans, exp14 minus reference; negative = exp14 better):
- vs exp10_n3000_hard: +15.2 lines [1.4, 30.2] (1 nm +12.1 [-14.0, 38.1]; 5 nm +18.2 [9.1, 29.3]; double tip +36.1 [13.0, 63.3]); FA 2 vs 3.
- vs exp09_synth_hgb: -4.3 lines [-28.3, 18.0] (1 nm -5.0 [-44.3, 31.6]; 5 nm -3.6 [-30.5, 15.3]; double tip -25.7 [-81.4, 22.9]); FA 2 vs 2.
Differences below ~65 lines of mean latency on official train are within noise; both are far below that. The nominal CI against exp10_hard excludes 0 narrowly, but this is a single-seed comparison of two models on 150 scans: treat as a small, probably real, cost of ~15 lines (mostly double tip and 5 nm), not as a precise estimate. exp14 is statistically indistinguishable from exp09 and does not recover exp10_hard's official-train gain.

## switchTest (tau from synthA clean scans, calibrate_threshold, FAR 5%; tau 0.9429 exp10_hard, 0.9419 exp14; both k=0)
Clean-tip alarm rate (any line >= tau), Wilson 95% CI:

| | exp10_n3000_hard | exp14_hard_switch |
|---|---|---|
| all clean (60) | 24/60 = 40% [29,53] | 6/60 = 10% [5,20] |
| category switch (30) | 22/30 = 73% [56,86] | 3/30 = 10% [3,26] |
| same-category reseed (15) | 1/15 [1,30] | 2/15 [4,38] |
| height step (15) | 1/15 [1,30] | 1/15 [1,30] |
| 1 nm / 5 nm | 8/31 / 16/29 | 5/31 / 1/29 |
| category switch 1 nm / 5 nm | 7/15 / 15/15 | 3/15 / 0/15 |

Exact McNemar on the 60 clean scans: 19 alarm only under exp10_hard, 1 only under exp14, 5 both; p = 4e-5.

Switch+degradation (n=20): exp10_hard valid 13 / premature 5 / missed 2, mean latency 183.9, valid median 84; exp14 valid 13 / premature 1 / missed 6, mean latency 191.4, valid median 96. Exact McNemar on valid detection: 2 vs 2 discordant, p = 1.0 (no evidence of a difference; n is small). The premature count drops 5 to 1 (sample-switch alarms before onset), but misses rise 2 to 6, i.e. part of the gain is swapped for lost sensitivity.

synthA (n=20 clean, 80 degraded): both FAR 5% by construction (1/20). exp10_hard valid/prem/miss 63/3/14, mean latency 182.4, valid median 53; exp14 63/2/15, 185.5, valid median 62. Essentially unchanged.

## Interpretation and caveats
- Counterfactual negatives fix the targeted failure: category-switch alarms fall from 73% to 10% (in 5 nm scans from 15/15 to 0/15) at no change in synthA FAR/detection counts. Same-category reseed and height steps were already near the floor.
- Cost on the official train set: +15 lines mean latency (1 nm: not distinguishable), double tip detection 12 vs 16, median latency 81 vs 60.5. The official train set contains real (afMLevel/SimuScan) surfaces never stitched, so the sample-switch gain cannot be verified there; the switch test is on analytic stitched surfaces only (same generator family as training data), so the 10% residual is an in-distribution figure and may be optimistic for real scene changes.
- Uncertainty: single training seed; tau from 20 clean scans (coarse); switchTest n=60/20 (Wilson/exact tests given); switchTest and synthSwitch share the generator and switch mechanism.
- Runtime: generation 95 s + 24 s (7 workers); feature extraction 5.5 min (7 workers, ~4.8 s/scan); training 56 s; evaluation 62 s.
- Deviations: extract.py got an `EXTRACT_WORKERS` env var (default 3, behaviour unchanged). First generated draft had skewed pitch balance for degraded scans; it was regenerated before any feature extraction or training (no results seen). Pitch cycling is per (type, degraded) cell. Height-step sign is random in {-15,-5,+5,+15} (exp12 used positive steps only). Tip params from `sample_tip_schedule(kind, seed=tip_seed)` rebuilt at the chosen onset (as exp12). exp10_n3000_hard model loaded from its pickle, not retrained. No official val data used; selection of k only on synthA; docs/leaderboard.md was regenerated by build_leaderboard().
