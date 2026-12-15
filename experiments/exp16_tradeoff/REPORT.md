# EXP16 invariance-sensitivity trade-off (SIMULATION + official-train evidence)

Design: fixed N=3000 scans/model; S = synthTrain+synthTrain2 (3000), H = synthHard (400), W = synthSwitch (400). 6 cells x seeds 0,1,2 = 18 HGB models (exp10 hyperparameters, exp10 `fit`), k in {0,1,2} chosen on synthA only (exp10 rule). Code: `run.py` (imports exp10 and exp14 functions), `config.json`, `run.log`. Per-scan latencies: `data/processed/exp16/`. Numbers: `results/metrics/exp16_summary.json`. Figure: `results/figures/exp16_tradeoff.png`.
Integrity: official val untouched; nothing selected on official results; models not registered on the leaderboard (write=False).
Official train mean latency: leaderboard tau (per-fold, 5% FAR) and STRICT tau (nextafter of max training-fold clean peak, 0 clean allowed).

## Cells (mean +- SD over 3 seeds)
| cell | official lat (LB tau) | official lat (strict tau) | FA/30 LB | prem / miss LB | dbl-tip valid /20 LB | switchTest clean alarm % (n=60) | synthA lat |
|---|---|---|---|---|---|---|---|
| base | 171.0 +- 6.7 | 179.6 +- 10.6 | 2.0 +- 0.0 | 10.0 / 23.7 | 11.0 +- 1.7 | 27.8 +- 12.3 | 169.5 +- 12.5 |
| hard | 155.3 +- 1.7 | 180.2 +- 29.0 | 2.7 +- 0.6 | 15.0 / 13.7 | 14.7 +- 0.6 | 41.1 +- 1.9 | 183.9 +- 2.1 |
| switch | 175.8 +- 14.4 | 185.6 +- 13.1 | 2.3 +- 0.6 | 9.3 / 26.0 | 10.0 +- 2.6 | 8.9 +- 2.5 | 172.0 +- 14.9 |
| hard_switch | 173.3 +- 12.5 | 198.1 +- 41.8 | 2.3 +- 0.6 | 10.7 / 19.0 | 12.0 +- 2.6 | 10.6 +- 4.2 | 176.7 +- 4.7 |
| hard_w100 | 180.7 +- 13.6 | 223.3 +- 54.4 | 2.0 +- 0.0 | 8.0 / 26.7 | 10.0 +- 2.0 | 20.0 +- 1.7 | 177.8 +- 3.4 |
| hard_w200 | 171.0 +- 18.5 | 194.8 +- 25.6 | 2.3 +- 0.6 | 11.3 / 21.7 | 12.0 +- 1.7 | 18.9 +- 2.5 | 172.4 +- 14.8 |
Strict-tau FA/prem/miss/double-tip are in the summary JSON. Selected k per seed: base 2,2,1; hard 0,0,0; switch 2,1,1; hard_switch 0,0,1; hard_w100 0,2,2; hard_w200 0,2,0. Category-switch clean alarm rate (seed mean): base 46%, hard 70%, switch 4%, hard_switch 11%, w100 28%, w200 26%.

## Main effects and interaction (bootstrap over scans, 2000 resamples, seed 20261215, per-scan values averaged over 3 seeds in each cell)
Effect = hard: mean(hard,hard_switch)-mean(base,switch); switch: mean(switch,hard_switch)-mean(base,hard); interaction = (hard_switch-hard)-(switch-base).
| outcome | hard main | switch main | interaction |
|---|---|---|---|
| official lat, LB tau (lines) | -9.0 [-24.1, 4.1] | +11.4 [0.7, 22.2] | +13.2 [-1.0, 28.2] |
| official lat, strict tau (lines) | +6.6 [-7.7, 18.8] | +11.9 [2.9, 20.9] | +11.8 [-0.5, 26.2] |
| switchTest clean alarm rate | +0.075 [0.028, 0.119] | -0.247 [-0.353, -0.147] | -0.117 [-0.206, -0.028] |
Seed-paired (3 seeds): switch-base LB latency +4.8 +- 9.1 (per seed +14.9, +1.9, -2.5); hard-base -15.6 +- 5.4 (all 3 seeds negative); hard_switch-hard +18.0 +- 12.9 (+4.4, +19.4, +30.2); switchTest alarm hard_switch-hard -30.6 pts (-33, -25, -33).
Caveat on CIs: these bootstrap only the 120 degraded (or 60 clean) scans; they do NOT include training-draw noise (seed SDs of 7-55 lines above), so they are too narrow for the latency effects. Every latency effect (all |effects| <= 18 lines in cell means, up to ~45 lines in single cells under strict tau) is BELOW the ~65-line official resolution; none can be called established. The switchTest alarm-rate effects are large and consistent across seeds (simulation evidence, in-distribution).

## Dose curve with H (W = 0/100/200/400)
| W | switchTest clean alarm | category-switch alarm | official lat LB | official lat strict |
|---|---|---|---|---|
| 0 | 41.1% | 70% | 155.3 | 180.2 |
| 100 | 20.0% | 28% | 180.7 | 223.3 |
| 200 | 18.9% | 26% | 171.0 | 194.8 |
| 400 | 10.6% | 11% | 173.3 | 198.1 |
OLS slope vs W: +2.9 lines/100 W (LB), +1.3 (strict), tiny relative to seed SD. Pattern: alarm rate falls monotonically (41 -> 20 -> 19 -> 11%); latency jumps from 155 (w0) to ~170-180 once any W is added, then is flat/noisy (w100 is worst, driven by seed 0 strict 285 and seed 2 k=2). Not monotone, so a smooth dose-response in latency is not supported; "any W costs ~15-25 lines" is the best reading and is below resolution.

## Interpretation
- Invariance: switch training cuts clean-tip alarms on stitched surfaces strongly and robustly (base 28% -> 9%; hard 41% -> 11%), also replicating exp14 (hard_switch 10.6%, exp14 10%; hard 41% vs exp10 40%).
- Sensitivity cost: hard training gives the best LB-tau latency (155, SD 1.7; -16 vs base, consistent in all seeds, still < 65 lines); adding W removes that gain (hard_switch 173), i.e. cost ~+18 lines vs hard (CI on interaction [-1, 28] LB). Switch alone vs base: +5 +- 9 (nothing). The interaction is positive (hard's latency benefit is diminished when W is present) but its CI touches 0 and it is below resolution; the tension between hard and switch is suggestive, not established.
- Strict tau is much noisier (SD up to 54), because tau is set by the single worst clean scan; the hard benefit does not appear there (180 vs 180).
- Seed effects: k selection on synthA flips between seeds (k=0 for hard cells, 1-2 for others), a source of variance. Selection of k is noisy with 20 clean synthA scans.

## Deviations / notes
- Official val untouched. W subsets are nested within seed (prefix of one permutation); S subset is a prefix of a per-seed permutation, drawn before W.
- Double-tip valid count is out of 20 (double-tip scans among the 120 degraded; dt_n in JSON).
- switchTest tau from synthA clean peaks (20 scans) per model, as in exp14. synthA mean latency is the exp10 `score_set` mean at the model's own tau.
- Runtime: 18 models ~13 min of training/eval in total (772 s sum; 20-90 s each, slower when machine was loaded), plus analysis.
