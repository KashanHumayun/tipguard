# Root-cause audit (2026-12-15, after R13/R14). Reporting only: no training, no selection, sealed sets untouched

Scripts: `audit_complementarity.py` (+ `fusion`). Results: `results/metrics/exp22_audit_complementarity.json`, `exp22_audit_fusion_headroom.json`.

## 1. Complementarity: R13 standard GRU (saved nets) vs frozen bagD, official 5 % calibration
| set / class | bagD valid | GRU valid | only bagD | only GRU | GRU recovers bagD-missed | latency Spearman | φ (valid) |
|---|---|---|---|---|---|---|---|
| synthD all (400) | 305 | 319 | 15 | 29 | 27 | 0.90 | 0.68 |
| synthD double tip (100) | 42 | 54 | 4 | 16 | 15 | 0.86 | 0.62 |
| synthB all (400) | 311 | 344 | 9 | 42 | 37 | 0.89 | 0.60 |
| synthB double tip (100) | 45 | 69 | 1 | 25 | 25 | 0.82 | 0.56 |

- **Clean false-alarm overlap:** 3 of 5 (synthD), 1 of 5 (synthB).
- **The GRU is slower on debris** (+38 / +37 lines) and on blunting and fracture (synthD).
- **Replicated finding:** on double tips, bagD's valid detections are almost a subset of the GRU's, and the GRU recovers 15–25 % of all double tips that bagD misses.
- The GRU sees the temporal history of the same 41 features, which the per-line HGB + CUSUM discards. This is a representation gap specific to double tips, not an information gap in the features.
- **Single pre-fixed fusion** (equal-weight mean of the two evidence streams, then the unchanged CUSUM; headroom estimate only, no tuning):
  - synthD: −4.0 [−14.4, 6.3] lines (double tips 333 → 300; strict 208 → 225, worse; obsDev healthy 16 → 15);
  - synthB: −14.9 [−27.2, −1.9] (double tips 322 → 263; strict 192 → 156).
  - **Headroom ≈ −4 to −15 lines, inconsistent across the two dev sets.** Compute cost: none (models exist; inference only).

## 2. Hybrid synthetic + official-label training: never tested
- All 8 detector training scripts (exp09–exp19) use official train only in `llr_all` (scoring), never in `fit`. The radius and class models were trained on official train; the detector never was.
- **Where it could help (bagD CV per-scan table):**
  - real-derived degraded scans: 15 (8 afMLevel, 7 SimuScan), mean 343.7 vs analytic 136.0;
  - they contribute **43.0 of the 162 mean lines**, with 4 premature alarms (16.1 lines) and 4 misses.
  - Ceilings: real-derived at analytic level = −26.0 lines; real-derived premature removed = −16.1 (upper bound).
  - Several misses are 5 nm/px DNA, where R7 shows the change is largely unobservable.
- **The specific mechanism hybrid training could address:** premature alarms caused by healthy real-derived lines scoring high (domain shift). Official train offers about 9k healthy real-derived lines (pre-onset lines of the 15 degraded scans plus 3 clean scans) that the detector has never seen.
- **Statistical limit:**
  - only 15 real-derived degraded scans (about 12 per training fold);
  - the SE of their mean latency is about 70 lines, i.e. about 9 lines on the overall mean;
  - val has 50 scans in total.
  - **A real gain of 5–10 lines could not be demonstrated** with the data available, in CV or in val.
- **Cost:** 5 folds × 9 HGB members ≈ 45 fits × 25 s ≈ 20–30 min. CV would become a selection set, leaving val as the only independent real-domain check.

## 3. R13 failure: mathematics
- **The scan-level constraint saturates.** P_FA = 1 − e^{−Λ}, so ∂P_FA/∂Λ = e^{−Λ}. A clean scan with Λ ≫ 1 contributes ≈ 1 to the FA mean with zero gradient.
- **What happened:**
  - 4 saturated clean scans per 100 already use about 0.04 of the 0.05 budget;
  - so the dual variable rose (λ = 4–6) and suppressed hazard on every other scan;
  - this explains the 48 new misses and higher early-onset delay, while the saturated outliers were never corrected.
- **Non-saturating alternatives:**
  - mean Λ (= −log(1 − P_FA); gradient 1; the expected alarm count) or CVaR₉₅(Λ) over clean scans;
  - the deterministic evaluator only counts clean scans above its 95 % quantile τ, so a quantile/CVaR-matched constraint (soft rank at 0.95) is the aligned surrogate.
- **Headroom from existing evidence:**
  - the only aligned-loss advantage seen was a faster delay on events both arms detect (−13.9 lines vs standard on 263 events, ≈ −9 on the mean);
  - added to the standard GRU this gives about +5 (synthD) or −15 (synthB) vs bagD;
  - **expected 0 to −15, speculative.** It would reopen a rejected direction.
- **Cost:** about 25 min for 3 seeds.

## 4. Diagnosis: a combination, dominated by representation and distribution, not optimisation
- **Representation / information ceiling on analytic scenes:**
  - the M3 information budget predicts 140 lines vs 136 observed for bagD's own evidence;
  - raw-image additions (R4, R11, R14) add ≤ 0.006 AUC;
  - the exception is double tips, where temporal context over the existing features helps (§1).
- **Distribution mismatch on real-derived scenes:** 27 % of the penalty from 12.5 % of scans. Part of it is physical (R7), part is untested domain adaptation (§2).
- **Optimisation mismatch: not the bottleneck.** R2 (statistics) and R13 (objective) did not help; R13's failure is a conditioning defect of the constraint, not evidence of missing alignment headroom.
- **Measurement resolution is itself a limit:**
  - bagD scores 150.0 vs 166.7 on two 500-scan draws from the same generator;
  - a 50-scan validation or test set cannot resolve differences much below about 20 lines.

## Opportunities ranked by evidence and cost
1. **Fusion of bagD + R13 standard GRU** (genuinely overlooked mechanism: temporal context for double tips).
   - Replicated complementarity; zero training cost.
   - Headroom −4 to −15 lines; strict-threshold risk on synthD.
   - Would need a fresh dev set and the single synthC use to be accepted.
2. **Hybrid official-label adaptation.**
   - Untested; targets 16–26 lines of real-domain penalty (optimistic ceilings); cheap.
   - But its gain is statistically undemonstrable with 15 real-derived scans.
3. **Tail-risk R13 objective.** Speculative 0 to −15; reopens a rejected line. Lowest priority.

## Feasibility audit of four further directions (A10 period; reporting only, no training)
Script: `audit_feasibility.py`. Result: `results/metrics/exp22_audit_feasibility.json`.

| direction | genuinely different mechanism? | headroom (existing evidence) | cost | verdict |
|---|---|---|---|---|
| **Category-conditioned evidence learning** | Weak. Reference-period features already predict the category with 90.6 % CV accuracy (chance 18.5 %, 1,000 synthTrain scans), so the HGB can already condition on surface type through interactions. The blind test strips `sample_category`, so explicit conditioning would need a predicted category, i.e. information the model already has. | Upper bound ≈ R9 V5 (−13.6 synthB), which failed robustness 10× | retrain 9 members | **Do not launch** |
| **Hybrid synthetic + official-label training (fold-isolated)** | **Yes:** domain adaptation to real-derived healthy lines, never tested (audit §2) | Ceiling −16 (real-derived premature) to −26 (real-derived at analytic level); realistic a few lines; **SE ≈ 9 lines** with 15 real-derived scans, so a ≥ 10-line gate cannot be cleared reliably in CV, and val (50 scans) is the only independent real-domain test | ≈ 20–30 min (45 HGB fits) | **Feasible but statistically undemonstrable.** Recommended as future work, not as a candidate |
| **R16 oracle-likelihood supervision (privileged-information distillation)** | Partly. It changes the targets, not the information in the inputs. bagD is at its own information budget (M3: 140 predicted vs 136 observed); the GRU result locates the remaining gain in temporal context, not in target quality. | Not estimable; expected small | Oracle per-line LLRs exist only for synthB (dev, 400) and train analytic (confirmatory, 105), not for the training pool. Needs recomputation on ≥ 1,000 pool scans plus retraining | **Do not launch** |
| **R15 sparse spatial evidence** | In principle yes. The true degradation signal is **very sparse**: observable pixels per line are 5.4 % (double tip), 6.9 % (blunting), 9.4 % (debris), 11.1 % (fracture), and the top 5 % of pixels hold 98–100 % of the signal energy for double tips and blunting (top 1 %: 55–60 %). The 41 features are line summaries, but several are tail statistics (slope_q99, peak_curv_q90, peak_width_q10) and the tip-bound features are extreme-value certificates, so localised signals are partly preserved. Two spatially resolved models (R4 pixel statistic; R14 CNN with max pooling) added ≤ 0.006 AUC because the sparse signal sits on feature edges, where clean surfaces vary too. | Unknown; two direct attempts at about 0 | New model; days | **Do not launch.** Sparsity is real and documented, but existing spatial evidence shows no exploitable increment |

**Conclusion:**
- Only the pre-registered fusion (A10) has replicated evidence and negligible cost.
- Hybrid adaptation is the one genuinely overlooked mechanism, but with 15 real-derived scans its effect cannot be demonstrated before the deadline.
- It is documented as the principal next step.
