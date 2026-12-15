# EXP15: improvement headroom and operating-point comparison (analysis only, no training)

Scripts:
- `regen_exp13_pdeg.py` rebuilds exp13's p_deg; triggers match the leaderboard with 0 mismatches.
- `analyze.py`.

Outputs:
- `results/metrics/exp15_headroom.json`
- `results/metrics/exp15_fix_value_exp10_hard.csv`
- `results/figures/exp15_latency_vs_fa.png`

Data: the 150 official train scans only, with existing predictions. Val is untouched. The oracle is an offline diagnostic, not a method.

## 1. Where exp10_hard's 154.5 lines come from
Each outcome's contribution to the mean latency over the 120 degraded scans:

| | valid | premature | missed |
|---|---|---|---|
| exp10_hard | 93 → 59.1 | 15 → 42.9 | 12 → 52.5 |
| exp09 | 86 → 52.4 | 13 → 31.6 | 21 → 89.9 |
| D3 | 73 → 46.7 | 10 → 27.3 | 37 → 148.4 |

- **Physics floor:** first_observable_line − onset gives a mean of 6.1 lines over the 116 observable scans. Counting the 4 unobservable scans as missed, the floor is **18.6 lines**.
- **Premature alarms are confident, scene-driven alarms, not slightly-early detections.**
  - They fire a median 356 lines before onset, and 11 of 15 are at 1 nm/px (bacteria, pores, fibres, DNA).
  - The count does not change with the threshold: it is 15–16 at 0–4 clean false alarms.
  - This matches exp12-B (surface texture change triggers the detector), so exp14 is the right intervention.
- **Value of fixing each error** (`exp15_fix_value_exp10_hard.csv`). Each error is assumed to be fixed with the best valid latency of another model, or else the class-median valid latency:
  - total value 73.3 lines: missed 41.1, premature 32.2;
  - **double tips 40.8**, fracture 18.4, blunting 8.7, debris 5.4;
  - 1 nm 46.8, 5 nm 26.6;
  - only 10 of 27 errors are fixed by any existing model;
  - the 4 physically unobservable double tips (003, 052, 102 and 061) carry 8.3 of it and cannot be fixed. 061 was a lucky valid trigger.
  - Fixing the top 5 would give ≈ 125. These are mostly early-onset misses, 4 of them double tips, each worth 5–7 lines.

## 2. Complementarity and oracle headroom (fold τ)
- **Errors are strongly correlated.** The error phi is 0.72 for exp09 vs exp10_hard, 0.59–0.63 for D3 vs either, and 0.41–0.54 vs the baseline. The latency Spearman correlation is 0.78–0.93.
- **Oracle (hindsight, per-scan minimum latency):**
  - D3 + exp09 + exp10_hard: **131.0** (98 of 120 covered by a valid detection), vs 154.5 for the best single model;
  - exp09 + exp10_hard: 141.3;
  - all 7 models: 114.7 (103 covered).
- Even this hindsight upper bound gains only 13–23 lines over the best single model. That is below the ~65-line resolution, and exp07 showed that real fusion loses to its components. **Conclusion: no evidence fusion (§7 not justified).**

## 3. Latency vs false alarms (operating points)
The in-sample curves use a global τ that lets exactly m of the 30 clean scans alarm.

| clean FAs | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| exp10_hard | 156.8 | 155.7 | 153.6 | 153.4 | 149.7 |
| exp09 | 234.6 | 175.5 | 171.2 | 165.4 | 150.6 |
| exp10_n3000 | 195.3 | 191.1 | 169.4 | 168.8 | 154.1 |
| D3 | 211.8 | 196.0 | 195.2 | 196.2 | 190.2 |
| exp13_V1 | 245.0 | 222.7 | 200.2 | 199.2 | 186.7 |
| exp13_V2 | 209.8 | 208.2 | 205.3 | 195.0 | 176.6 |
| baseline | 320.4 | 323.8 | 325.6 | 325.5 | 328.4 |

CV points (per-fold τ letting m of 24 training-fold clean scans alarm; nested peaks for D3):

| m | exp10_hard | exp09 | D3 |
|---|---|---|---|
| 0 | 1 FA, 156.6 | 1 FA, 226.2 | 0 FA, 262.9 |
| 1 (leaderboard) | 3 FA, 154.5 | 2 FA, 173.9 | 0 FA, 222.4 |

Paired bootstrap (2000, seed 20261215):

| | m = 0 (strict) | m = 1 |
|---|---|---|
| exp10_hard vs exp09 | **−69.7 [−95.8, −46.0]** | −19.5 [−42.0, +0.6] |
| exp10_hard vs D3 | −106.3 [−141, −73] | −68.0 [−102, −36] |

- **exp10_hard is nearly insensitive to the threshold.** A strict false-alarm policy costs it about 2 lines, but costs exp09 about 50. Under the safety-margin threshold we planned anyway (allow fewer clean alarms than the rule permits), the hard model's lead over exp09 is resolved, with a CI that excludes 0. The earlier concern about its 3/30 false alarms is therefore largely removed: we can tighten τ almost for free.
  - *Caveat:* the m = 0 policy was proposed before this analysis (as a "margin"), but this is the first time it was evaluated. Declare it.
- **exp13's drop in early alarms is not a threshold artefact.** It persists at matched false-alarm levels (e.g. 2 clean FAs: 4 vs 13 premature), but at every level it is paid for by more misses (35 vs 20). The ghost features make the evidence less discriminative overall, so exp13 is worse at every operating point. That is not useful ghost information.

## 4. Implications
1. Freeze candidate: **exp10_hard** (pending exp14). Final τ with a margin, i.e. allow fewer clean alarms than the official 2-of-40.
2. The biggest remaining levers are (a) scene-driven confident early alarms at 1 nm (exp14), (b) early-onset double-tip misses, and (c) latency of valid detections, which contributes 59 of the 154.5 lines.
3. No fusion and no more ghost work.
