# TipGuard: online, observability-aware detection of AFM tip degradation
**Team MicroMind** · ML for Microscopy Hackathon 3 · Challenge 3.10 (SPM tip degradation detection)

## Problem and physics
An AFM image is the sample *dilated* by the tip: the recorded height is the morphological dilation of the surface by the tip shape (Villarrubia). A degraded tip (blunted, fractured, double, or carrying debris) therefore changes the image without any change in the sample. The inverse problem is ambiguous in a single image: a blunt tip on a sharp sample looks like a sharp tip on a smooth sample, and a double tip on a sparse scene may produce no visible ghost at all. Dilation can only remove detail, so a sharp feature proves the tip is at least that sharp. This gives one-sided upper bounds on apex radius, but not a lower bound, and the bound loosens whenever the scene stops containing sharp features. <!-- src: docs/methodology.md §2, §5 -->

The task: process each scan line once, in order, and output a degradation probability p(y) using lines 0..y only. The score is detection delay at a false-alarm rate of at most 5 % on clean scans, plus type macro-F1 and tip-radius and surface RMSE. A premature alarm costs as much as a miss (`1024 − onset` lines). <!-- src: docs/methodology.md §1; data/raw/tip_degradation_dataset/CHALLENGE.md -->

## Method
1. **Causal per-line evidence.** Scene statistics are referenced to lines 0-102, which the challenge guarantees are clean. Features also include one-sided upper bounds on apex radius (morphological certificate, flank slope) and informative-line fractions. A gradient-boosted classifier turns the 41 features into a per-line log-likelihood ratio. Nine models are bagged at the evidence level. <!-- src: docs/methodology.md §2; docs/experiment_log.md (41 causal per-line inputs, EXP-09) -->
2. **CUSUM.** One one-sided CUSUM accumulates the evidence, `S = max(0, S + LLR − k)`, and p_deg = S/(S+s0). This is the classical change detector for a fixed false-alarm budget. Core detector: **bagD** (gradient-boosted evidence + CUSUM). **[TBD-DETECTOR]**: an optional candidate averages bagD evidence with GRU evidence (equal weights) before the same CUSUM. <!-- src: docs/methodology.md §2; experiments/exp22_research/REPORT_post_A11_selection.md §2 -->
3. **Observability-aware training.** Models train on simulator scans, with scenes whose feature density changes for non-tip reasons. This teaches that failure to certify a sharp tip is not by itself evidence of blunting. Hand-coded gates for this hurt detection, because real blunting also erases certifiable sharpness (informative fraction 0.98 to 0.75). <!-- src: docs/methodology.md §5 -->
4. **Type and reconstruction.** A logistic-regression type classifier runs at the trigger line. A gradient-boosted regressor estimates the tip radius, and the surface is reconstructed offline after the scan. <!-- src: experiments/exp22_integrate/REPORT.md -->

## Validation design
- **Synthetic sets.** Training uses simulator scans only. The simulator wrapper reproduces all 132 analytic official-train scans bit-exactly. CUSUM drift k was chosen on a pre-declared synthetic selection set (synthB, 500 scans), not on official data. <!-- src: docs/methodology.md §3-4 -->
- **Official-train 5-fold CV** on 150 scans with frozen folds. The threshold τ is set per fold by the official rule. These are CV scores, not independent validation. <!-- src: README.md (Evaluation protocol) -->
- **Pre-registration.** A fusion-versus-bagD protocol with pre-declared endpoints and margins was evaluated once on a fresh synthetic set. <!-- src: experiments/exp22_research/REPORT_A11_final.md -->
- **Causality audits.** The official `audit_causality` (replay with decoy future lines) passes. Online and offline p_deg agree to about 1e-16 for bagD. <!-- src: experiments/exp22_integrate/REPORT.md --> Fusion online-vs-offline agreement is below 1e-9. <!-- src: experiments/exp22_research/REPORT_post_A11_selection.md §2 -->
- **Matched twins.** The same surface was scanned with healthy and degraded tips. Detection rises monotonically with severity (blunting to R = 4 nm: 5/20; to 35 nm: 19/20). Of 240 double-tip scans, 32 are physically unobservable and none is detected. <!-- src: docs/methodology.md §6 -->

## Results (official train, 5-fold CV; mean latency in lines)
| | Official baseline | bagD | Fusion candidate |
|---|---|---|---|
| Mean / median latency | 321.2 <!-- src: README.md --> / 232 <!-- src: README.md --> | 162.0 <!-- src: experiments/exp22_integrate/REPORT.md --> / 50.5 <!-- src: experiments/exp22_integrate/REPORT.md --> | 148.5 <!-- src: experiments/exp22_research/REPORT_A11_final.md --> / [TBD-DETECTOR: median not sourced] |
| Δ vs baseline [95 % CI] | – | −159 [−202, −121] <!-- src: experiments/exp22_integrate/REPORT.md --> | not sourced |
| Δ vs bagD [95 % CI] | – | – | −13.5 [−34.2, +6.4] <!-- src: experiments/exp22_research/REPORT_A11_final.md --> |
| Clean false alarms | 2/30 <!-- src: README.md --> | 2/30 <!-- src: README.md --> | 3 <!-- src: experiments/exp22_research/REPORT_A11_final.md --> (of 30, per README denominator) |
| Valid / premature / missed | 50 / 13 / 57 <!-- src: README.md --> | 90 / 13 / 17 <!-- src: README.md --> | 92 / 11 / 17 <!-- src: experiments/exp22_research/REPORT_A11_final.md --> |
| Type macro-F1 | 0.289 <!-- src: README.md --> | 0.519 [0.442, 0.588] <!-- src: experiments/exp22_integrate/REPORT.md --> | 0.496 [0.419, 0.568] <!-- src: experiments/exp22_research/REPORT_post_A11_selection.md §3 --> |
| Radius RMSE, blunting + fracture (nm) | 11.17 | 8.40 <!-- src: experiments/exp22_integrate/REPORT.md --> | identical (reconstruction does not read p_deg) <!-- src: experiments/exp22_research/REPORT_post_A11_selection.md §3 --> |
| Surface RMSE, degraded analytic scans (nm) | 3.22 | 2.92 <!-- src: experiments/exp22_integrate/REPORT.md --> | identical |
| **Official validation** | [TBD-VAL] | [TBD-VAL] | [TBD-VAL] |

The −13.5-line fusion gain has a CI that includes 0 on official CV. On the fresh synthetic set, fusion improved the mean at the 5 % operating point (139.3 vs 158.7; −19.4 [−27.3, −12.3]), but it failed the pre-registered zero-false-alarm ("strict") non-inferiority endpoint (+43.5 [37.3, 49.4] vs a +10 margin). That endpoint is set by a single extreme clean scan, so it is high-variance. <!-- src: experiments/exp22_research/REPORT_A11_final.md --> The detector choice is **[TBD-DETECTOR]**. Differences under about 65 lines are within noise on 150 scans. <!-- src: README.md -->

## Limitations
- **Simulation is not instrument evidence.** Degradation is simulated, including on scenes derived from real AFM images. All robustness results come from simulator scenarios of the same generator family as the training data. <!-- src: docs/methodology.md §9 -->
- **Double tips** are the weakest class (about 14 of 30 detected), partly because some are physically unobservable. <!-- src: README.md -->
- **Sim-to-real gap.** The false-alarm tail is set mostly by real-AFM-derived scenes. Training is simulation-only. Hybrid official/synthetic training was never tested and could not be demonstrated with 15 real-derived degraded scans. <!-- src: experiments/exp22_research/AUDIT_root_cause.md §2 -->
- **Robustness-sensitivity trade-off.** A clean tip with an abrupt change of surface category can alarm. Training against this costs 10-20 official lines. <!-- src: docs/methodology.md §6 -->
- Type classification is detection-limited, and fusion's classification score is nominally lower than bagD's (not significant). <!-- src: experiments/exp22_research/REPORT_post_A11_selection.md §3 -->

## What is and is not claimed
Claimed: a strictly causal, audited detector that beats the official baseline in CV and in simulation, with documented negative results. Not claimed: novelty of online tip assessment, CUSUM, synthetic training or blind tip estimation (each has precedent); real-instrument performance; hardware integration or closed-loop control; any official validation or test score yet. <!-- src: README.md; docs/methodology.md §9 -->
