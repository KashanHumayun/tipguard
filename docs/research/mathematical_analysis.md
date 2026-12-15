# TipGuard: mathematical analysis of the remaining performance ceiling (Claude track)

This is the independent analysis track, to be compared with the external (GPT) analysis of the same research bundle.

**Data and standards:**
- All numbers come from official **train** data or our own simulations; synthC, official validation and hidden test were never used.
- Every claim is labelled:
  - **[proved]** a derivation that holds under the stated assumptions;
  - **[verified]** checked numerically on our data or the official simulator, with the script named;
  - **[estimate]** a model-based approximation;
  - **[hypothesis]** not yet tested.

Scripts: `experiments/exp22_research/math_info_budget.py` (M3, M4). The other checks are reproducible snippets recorded in the session log; they will be folded into a script before submission.

---

## 0. Setup

**Observation model.** For a scan line y, the official twin observes, per channel c ∈ {trace, retrace}:

  o_c(y, x) = Par_c[(S ⊕ T_y)(y, ·)](x) + b(y, x) + ω_c(y) + σ_s ε_c(y, x)

where:
- ⊕ is grey dilation (the tip T_y ≤ 0 of line y);
- Par is the deterministic parachuting (feedback descent limit);
- b is deterministic drift, tilt and bow (given the confounders);
- ω_c is one 1/f-correlated offset per line and channel;
- ε is i.i.d. N(0, 1).

R1 confirmed this replica to 1e-6 nm, with whiteness on residuals 0.9987–1.0013.

**Detection problem.** The tip is nominal T⁰ for y < y₀, then degraded. The detector sees lines one at a time (causal) and must stop at ŷ₀.
- Penalty: ŷ₀ − y₀ if y₀ ≤ ŷ₀ (valid), otherwise 1024 − y₀ (premature or missed).
- False-alarm control: τ at the 5 % clean-scan quantile.

---

## M1. Observational equivalence: every challenge degradation is a surface change in disguise  [proved + verified]

**Lemma (associativity of dilation).** If T′ = T ⊕ K for some structuring function K, then for every surface S:

  S ⊕ T′ = (S ⊕ K) ⊕ T.

So the noise-free image under tip T′ equals the image under tip T of the modified surface S ⊕ K. The noise and confounders are additive and tip-independent, so the full observation distributions are also equal: **p(o | S, T′) = p(o | S ⊕ K, T)**.

**Corollaries for the simulator's degradation classes:**

| Degradation | K | Status |
|---|---|---|
| Double tip, second apex with the main radius | two-point element {0 at 0, −dz at d} | **exact: max diff 0.0000 nm** with the official kernels |
| Double tip, second apex blunter (2–6 nm) | approximately the same | mean diff 0.10 nm, max 6.7 nm (approximate) |
| Blunting R₀ → R (sphere-capped cone, same half-angle) | upper hemisphere (ball) of radius R − R₀; convex-body offset | **mean diff 0.017 nm** (below sensor noise σ_s = 0.02–0.15 nm); max 0.4–1.0 nm, from point-sampled kernels on the cone flanks |
| Fracture with plateau / debris | flat disc / multi-lobe elements | not verified (expected by the same lemma where T′ is T-divisible) |

(The paraboloid version of the blunting identity is worse, mean 0.10–0.24 nm, because the official apex is spherical.)

**Consequence [proved].** Without knowledge of S, **no detector can identify a degradation from a single image**. Every image a degraded tip produces is also a nominal-tip image of some other surface. Detection is therefore always a test between two **surface priors**:

  H₀: images of S ~ p_S through T⁰      vs      H₁: images of S′ = S ⊕ K, with S ~ p_S, through T⁰.

The optimal surface-blind detector is the likelihood ratio between the image distributions under p_S and under the pushforward (·⊕K)#p_S. Its information is the KL divergence between them.

This explains three observations from one principle:
- **Gratings and sharp beads are easy.** p_S puts mass on sharp edges that S ⊕ K cannot have.
- **Sparse and real DNA scenes are hard.** Real base images are *already* broadened by the original instrument's tip, so S ⊕ K remains a plausible surface. The KL is small and separation collapses (0.7 against 3.7–3.9 for analytic fibres; R7 tests this directly).
- **Double tips on repetitive surfaces are near-unidentifiable.** For a periodic S with period d, S ⊕ K ≈ S shifted.

R4's two-point openness statistic is the direct implementation of the double-tip row of this table (§M7).

---

## M2. Information bounds  [proved; the T1 comparison is verified]

**Lorden / Moustakides.** For any stopping rule whose average run length to false alarm is at least γ, the worst-case mean delay is at least approximately log γ / I, with I the per-observation KL divergence (asymptotically as γ → ∞; i.i.d. or suitably mixing data).
- Our operating point: about 920 monitored lines per scan with 5 % clean alarms gives γ ≈ 920/0.05, so h = log γ ≈ **9.8 nats**.

**Surface ignorance can only cost information.** By joint convexity of KL:

  I_blind = KL(∫ p(·|S,T′) dp_S ‖ ∫ p(·|S,T⁰) dp_S) ≤ E_S KL(p(·|S,T′) ‖ p(·|S,T⁰)) = I_known.

The R1 oracles (T1 ≈ 9–15 lines, T1b ≈ 31) are therefore *upper* references for a surface-blind detector, never targets.
- The gap T1b → bagD (≈ 105–120 lines) contains the unavoidable cost of not knowing the surface **plus** any information bagD's features throw away.
- R1b (running) separates out the onset, tip-geometry and noise knowledge. The remainder bounds the surface share from above.

---

## M3. bagD's effective information rate predicts its latency  [estimate, verified against data]

Treat the clipped per-line evidence x_y as a Gaussian AR(1) stream (official train, lines ≥ 103):

| quantity | value |
|---|---|
| pre-change mean μ₀, sd s₀ | −1.77, 1.68 |
| post-observable mean μ₁ | +2.48 |
| lag-1 autocorrelation φ | 0.957 |
| variance inflation VIF = (1+φ)/(1−φ) | **45.8** |
| KL/line if lines were independent, (μ₁−μ₀)²/(2s₀²) | 3.22 nats |
| **effective KL/line, I_eff = that / VIF** | **0.070 nats** |
| predicted CUSUM delay h / I_eff | **140 lines** |
| observed bagD mean (analytic train, 105 scans) | 136 lines |

Per-scan effective rates are very uneven: quantiles (10/25/50/75/90 %) = 0.007 / 0.026 / 0.072 / 0.166 / 0.177 nats/line.

**Why R2 (better sequential statistics) could not help [proved for the AR(1) Gaussian model].** For an AR(1) stream with mean shift δ:
- the innovations e_y = x_y − φ x_{y−1} have shift δ(1−φ) and variance s₀²(1−φ²);
- their per-line KL is δ²(1−φ)² / (2 s₀² (1−φ²)) = δ² / (2 s₀² VIF), the same I_eff.

No linear whitening, GLR, mixture or re-scaling of the *same* evidence creates information. Only better evidence does.

---

## M4. How much better must the evidence be?  [verified sensitivity analysis, official train]

What-if: post-observable evidence deviations are multiplied by c (information ×c²). The official per-fold τ is unchanged because the clean scans are unchanged. Optionally, pre-change excursions above μ₀ are removed (an oracle for "premature alarms solved"). This uses the true first-observable line: it measures *required strength*; it is not a detector.

| c (info ×c²) | mean penalty (valid/prem/miss) | with premature removed |
|---|---|---|
| 1.00 (×1) | 162.0 (90/13/17) | 139.5 |
| 1.25 (×1.6) | 129.5 | 105.6 |
| 1.50 (×2.3) | 108.9 | 82.7 |
| 1.75 (×3.1) | 96.3 | **69.3** |
| 2.00 (×4) | 86.1 | 58.4 |
| 2.50 (×6.3) | **72.2** | 43.3 |
| 3.00 (×9) | 66.4 | 36.0 |
| 5.00 (×25) | 62.7 | 30.2 |

**Reading:**
- **75 lines requires about 3× the information with premature alarms eliminated, or about 6× without.**
- **Premature alarms set a floor of roughly 60 lines** that stronger post-change evidence cannot remove.
- 100 lines needs about 2.3× (c ≈ 1.5) plus a partial fix of premature alarms.

---

## M5. Premature alarms are a stratified false-alarm problem  [verified on train + synthB; the remedy is a hypothesis]

1. **Excess.** At the clean-scan per-line hazard (2/30 clean alarms over about 921 lines), the pre-change segments (mean 432 lines) should produce about **3.8** premature alarms. We observe **13** (Poisson P(X ≥ 13) = 1.7 × 10⁻⁴).
   - They are not leakage: most fire 100–600 lines before onset.
   - 10 of 13 are at 1 nm/px. The categories are bacteria, pores and circular/linear fibres.
2. **The threshold is calibrated on average but not per stratum.** At the official CV τ ≈ 0.705, synthB's 100 clean scans alarm at 7.0 % overall:
   - 1 nm/px: 12 %; 5 nm/px: 2 %;
   - 1 nm/px fibres: 29 %; bacteria: 17–20 %;
   - beads and gratings: 0 %.
   So one global threshold spends the whole false-alarm budget on a few strata.
3. **Remedy (candidate R9) [hypothesis].**
   - Pixel size and sample category are **public inputs** (`PUBLIC_FIELDS`).
   - A per-stratum monotone calibration p = F_stratum(S), mapping CUSUM values to the clean-peak quantile of the scan's stratum, makes one official τ produce chosen per-stratum false-alarm rates.
   - It is causal, deterministic and needs no retraining.
   - Neyman–Pearson allocation of a fixed total budget across strata (spend it where a marginal alarm buys the most delay reduction) is the principled generalisation; equal rates are its simplest instance.
   - Calibration needs many clean scans per stratum. They are cheap to simulate; unseen strata fall back to pooled calibration.
   - It must be developed on simulated development data and confirmed on official CV and synthC per the pre-registration.

---

## M6. Blunting information is set by the density of certifying features  [estimate]

- Per line, the one-sided radius certificate (Villarrubia-type bound) is informative only where the surface has a feature sharper than the tip.
- With q = P(line certifies "sharp"), a Bernoulli model gives KL(Bern(q₁) ‖ Bern(q₀)) per independent line.
- Using the informative fractions from exp18 (0.98 healthy → 0.75 blunted): 0.43 nats/line if lines were independent, i.e. ≈ 23 lines of delay.
- Lines are strongly correlated (features span many rows), so the effective rate is lower.
- The model makes the surface dependence explicit: KL → 0 as q₀ → q₁, i.e. sparse or pre-broadened scenes. That is M1 in another form.

---

## M7. Evidence-generation directions ranked by the information argument

1. **R9: stratified false-alarm allocation (M5).**
   - Targets the 36.5-line premature component and spends the false-alarm budget where it buys delay.
   - Cost: hours. Risk: low, as a monotone re-mapping per public stratum.
   - **Highest expected value per hour.**
2. **Prior-based (model-based) evidence for analytic surfaces (M1).**
   - About 85 % of scans come from the public generator, with known feature families: beads have height = radius; fibres have radius 3–7 nm and height 1–3 nm; and so on.
   - Example: a bead of radius r imaged by a spherical apex R appears as a sphere of radius r + R. Its height gives r, so its apparent width gives R directly.
   - Fitting feature-level parametric surfaces recovers part of the T1 information that bagD loses. Potentially large; cost: days. Not feasible before the deadline beyond a pilot.
3. **R4: two-apex openness test (M1, the double-tip row).** The exact identity is verified. Pilot running.
4. **R6/R7: geometry features and realistic DNA training (M1, the real-DNA case).** Pilots running.
5. **Measure features in nats/line, not AUC.**
   - Use a Donsker–Varadhan / classifier-based lower bound on per-line KL, with a block bootstrap for dependence, divided by the evidence's VIF.
   - This directly predicts latency through M3. We propose adopting it as the selection metric for feature work.
6. **End-to-end penalty optimisation.**
   - Smooth the CUSUM recursion (softplus) and the trigger (sigmoid) so the official penalty becomes differentiable.
   - Train a small evidence model on it, maximising I_eff = (μ₁−μ₀)² / (2 s₀² VIF) or the smoothed penalty directly.
   - Sensible only after the evidence (inputs) improves. On fixed features, M3 says the gain is limited.

---

## M8. Realistic outlook  [estimate]

- **162 → about 135–145:** R9 if it removes most of the excess premature alarms. Expectation, not a promise.
- **Toward about 100–120:** only if R4/R6/R7 also pass their pilots (information ×1.5–2.3).
- **75:** needs about 3× the information **and** premature alarms solved. That is only conceivable through prior-based inference (M7.2), which cannot be validated before the deadline.

**Comparison protocol for the two tracks:** for each claim, record the statement, its derivation, whether it was verified numerically, and the testable prediction. Claims from either track enter the pipeline only through a pre-registration amendment, with development data, the replacement rule, and synthC used once.

---

## Comparison with the independent (GPT) track — 2026-12-15

GPT's script `tipguard_independent_analysis.py` was rerun by us on the same bundle. **Every number reproduced exactly** (total 19,436; class contributions 11.76 / 26.10 / 49.06 / 5.09; double-tip counterfactual 84.89; the four-pair pilot table).

| Topic | GPT track | Claude track | Assessment |
|---|---|---|---|
| Stationary identifiability | max-plus radius addition of sphere-capped cones; damaged images are nominal-open (RMS 0–0.028 nm) | M1 lemma T′ = T ⊕ K: double tip exact (0.0000 nm), blunting via ball (mean 0.017 nm) | **Independent agreement.** Both tracks found the same theorem by different routes. |
| Transient (seam) information | the onset transition is *not* nominal-open (seam RMS 0.0097 nm and 1.85 nm on the two 1 nm/px pairs; 0 at 5 nm/px) | M1 stated only for a single *stationary* image | **GPT refines M1.** The kernel spans neighbouring rows, so lines just before and after onset image overlapping surface rows under different tips. No single surface explains both, so the change itself carries surface-independent information. Its size is tiny except for large damage (0.0097 nm against σ 0.12 nm per pixel; aggregated over a seam window it could still matter). **[hypothesis, worth a pilot]** |
| Headroom to 75 | 75 ⇒ recover 94.5 % of the analytic T1b gap (T1b everywhere: 69.96) | 75 ⇒ about 3× the information plus premature alarms solved, or about 6× without | **Agreement:** 75 is roughly oracle level, not a realistic near-term target. |
| Double-tip share | 47.6 % of penalty; perfect double-tip detection → 84.89 | — | Arithmetic correct. "Perfect" means **zero** latency (T1b itself needs 52–65 lines for double tips), so the realistic ceiling of a double-tip fix is above 85. |
| Prior-based inversion | R9: beads have height = radius, so R_tip = 1/κ − height; bead 1 nm/px headroom 21.72 lines | M7.2: same idea (bead apparent radius r + R) | **Independent agreement.** Correction: GPT says the surface family must not come from "privileged metadata", but `sample_category` and `sample_source` are **public** detector inputs (`PUBLIC_FIELDS`), so the family is known at inference. Caveats: beads have radius 12–45 nm (2.4–9 px at 5 nm/px, too coarse); overlapping beads; the cone flank takes over away from the apex; per-line 1/f offsets need a 2D fit. |
| Onset-innovation features q1/q2 | separates the two 1 nm/px pairs, fails at 5 nm/px | — | **Very weak evidence:** n = 4, all double tips (the claim is about fracture, but no fracture case was tested), and q1 is not separating. Pilot only. |
| Premature alarms | not covered | M5: 13 observed against 3.8 expected (p = 1.7e-4); per-stratum clean alarm rate 0–29 % at one τ | **Claude-only finding.** |
| Information-rate model | not covered | M3: I_eff = 0.070 nats/line predicts 140 against observed 136; proves R2's negative result | **Claude-only.** |

Naming: the GPT "R9" becomes **R10** here, because R9 is the stratified false-alarm calibration (M5). The onset-innovation features are **R11** and the seam statistic is **R12**.

### M5 correction (2026-12-15): censoring- and nonstationarity-aware check

The first M5 expectation (3.8) assumed a constant per-line hazard. Replaced by an exposure-matched count over **actual** clean CUSUM trajectories: for each degraded scan, the fraction of reference clean trajectories that cross the same fold τ before that scan's onset.

| Reference | Expected premature (official train) | Observed |
|---|---|---|
| synthB clean, pooled | 3.1 | 13 |
| synthB clean, matched pitch × category | 3.6 | 13 |

Follow-up checks:
- **The simulator alters nothing before onset.** All 9 analytic premature scans regenerated: max|ideal − nominal| = 0.0000 nm before onset; radius exactly 2 nm.
- **synthB at its own τ:** 9 observed vs 7.9 expected (no excess).
- **synthB at the official CV τ 0.705:** 16/400 (4.0 %) vs 9.9 expected, a modest **1.6× excess** that is general.
- **Official analytic:** 9/105 (8.6 %), about 2× synthB's rate (binomial P ≈ 0.03).
- Pre-onset evidence means are identical (official −2.05 vs synthB −2.05, MWU p = 0.71).
- 4 of the 13 are non-analytic (3 SimuScan, 1 afMLevel), i.e. domain shift.

**Revised reading of the 13:**
- ≈ 4 come from the ordinary clean hazard;
- ≈ 2–3 from a general excess in degraded scans' pre-change segments (cause not identified; the simulator itself is exonerated);
- ≈ 2–3 look like a chance fluctuation of this particular draw;
- 4 come from real-derived domain shift.

**Consequence for R9:** stratification by public pitch × category evens out the clean-hazard part, which varies 0–29 % across strata. It cannot touch the chance part, and it touches the domain part only where calibration data exists.

**Revised expectation:** a recovery of roughly 5–10 lines, not the 22-line hindsight ceiling (GPT's 139.65 and our 139.5 are both upper bounds).

