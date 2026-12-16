# Stage 5B: Decision-aware Bayesian optimisation of a sequential detection policy

Challenge 3.10, SPM tip-degradation detection. CPU only, at most 4 workers, 1 BLAS thread per process.
- **Data used:** the 100/25/25 split and the five grouped fitting folds are unchanged.
- **Data never read:** the calibration and official validation scans.
- **Base detectors:** none was retrained.
- **Earlier results:** the Stage 5 selection outcome stands as recorded, and every earlier file is
  unchanged (checksums, section 6).

## 0. Summary

**Policy.** A three-parameter policy fuses three frozen detectors: GBDT A, the change-only GBDT and the
out-of-fold (OOF) CUSUM.
- **Alignment:** each detector's score is turned into log odds above that detector's own clean threshold.
- **Fusion:** the three aligned scores are averaged with simplex weights and smoothed by a causal EWMA.
- **Alarm:** the policy alarms at the official first threshold crossing.

**Optimisation.** The weights and half-life were chosen by Gaussian-process Bayesian optimisation (BO).
- **Objective:** the exact official objective, OOF mean penalised latency on the 80 degraded fitting
  scans. The threshold comes from the official 5 % rule on the 20 fitting-clean scans.
- **Budget:** 32 evaluations: 3 anchors, 8 Sobol points and 21 expected-improvement steps.

**Selected policy (frozen before dev).**
- Weights: GBDT A 0.150, change-only 0.472, CUSUM 0.379.
- Half-life 31.9 rows.
- Threshold `tau = 0.1831` on `p_deg`.

| | OOF k = 1 latency | k = 0 | valid / premature / missed | macro-F1 | dev latency | dev clean FA |
|---|---|---|---|---|---|---|
| **BO policy** | **201.8** | **225.0** | 58 / 13 / 9 | 0.392 | **230.6** | **2/5** |
| Change-only GBDT (strongest single detector) | 242.3 | 327.9 | 50 / 15 / 15 | 0.349 | 269.1 | 1/5 |
| GBDT A | 262.2 | 382.4 | 42 / 8 / 30 | 0.330 | 307.6 | 1/5 |
| CUSUM | 327.3 | 337.9 | 33 / 4 / 43 | 0.321 | 330.4 | 1/5 |

**These OOF numbers are policy-development results.** The policy was selected on these same scans.

**Outcome of the frozen rule.** The policy is adopted, and dev is consistent with it:
- Policy minus change-only at k = 1: −40.5 rows (rule: at least 20 rows lower).
- k = 0: 225 against 328.
- Premature alarms: 13 against 15.
- Dev latency: lower than the fallback's.

**Caveats** (section 5):
1. **Optimism.** In a nested check, choosing among the same 32 policies without the held-out fold gives
   236 rows against 239 for the change-only GBDT, at the nominal one-alarm point. Most of the in-sample
   gain at k = 1 is selection optimism.
2. **The strict operating point holds up.** With no clean training alarm allowed, the nested estimate is
   217 against 326 rows.
3. **Dev false alarms.** The lower dev latency came with one more clean false alarm (2/5 against 1/5).
   - Each base detector's dev false alarm falls on a different clean scan, and the fused policy inherits
     both.
   - At matched dev false-alarm counts the policy ties the change-only GBDT (250 against 251 rows with
     1 of 5 clean scans alarming).

**Recommendation.** By the frozen rule, the policy is the proposed primary detector for final
calibration, and the change-only GBDT stays as the preserved fallback. I'd call the evidence
**tentative**: the gain is solid when false alarms must be very rare, and unproven at the nominal 5 %.

## 1. Inputs and protocol

| Item | Source | Status |
|---|---|---|
| GBDT A | `models/stage3_standard.npz`, OOF `runs/stage3/standard/oof` | frozen, not retrained |
| Change-only GBDT | `models/stage5_changeonly.npz`, OOF `runs/stage5/changeonly/oof` | frozen, not retrained |
| CUSUM | `configs/detector_cusum.json`, OOF refits `runs/stage5/cusum/oof` | frozen, not retrained |
| Centres `tau_m` | `reports/stage5_oof.json` (official rule on each detector's 20 OOF clean peaks) | 0.9028 / 0.8605 / 0.7864 |

**Order of work:**
1. `configs/stage5b_spec.json` was frozen before any fused policy was scored. It fixes the transform,
   clip, parameter space, BO design, seeds, budget, incumbent rule, adoption rule and post-freeze
   diagnostics.
2. BO ran once (`scripts/stage5b_bo.py`) and wrote `configs/stage5b_policy.json`.
3. The policy was then applied to dev once (`scripts/stage5b_evaluate.py`).
4. After dev, two diagnostic blocks were added to the same script, and the script was rerun with
   identical results and no parameter change. They were the matched-dev-false-alarm curves and the
   nested selection check. Neither feeds back into the policy.

## 2. Mathematical methodology

**Score alignment.** For base detector `m` with OOF threshold `tau_m`:

    u_m(t) = clip( logit(clip(p_m(t), 1e-12, 1 - 1e-12)) - logit(tau_m), -4, +4 )

- `u_m = 0` is the detector's own clean operating threshold, and `u_m > 0` means it would alarm alone.
- **GBDTs:** `logit(p)` is the model's damage log odds.
- **CUSUM:** `p = s/(1+s)`, so `logit(p) = log s`, and `u` is the log of the CUSUM statistic relative
  to its threshold value.
- **Why location-only alignment is enough:** the weights are free on the simplex, and the threshold is
  re-derived for every policy, so any spread difference is absorbed by the weights.
- **Why the clip is ±4 (fixed in advance):**
  - **Lower bound.** Without it, a zero CUSUM statistic would be an unbounded veto, since log 0 = −∞.
  - **Upper bound.** It stops one detector from dominating through extreme confidence.
  - **It keeps the anchors exact.** The clip must exceed 1.58, the largest `u` among the anchors'
    highest clean peaks. Then every anchor reproduces its base detector exactly at k = 0, 1 and 2.

**Policy** `theta = (w_A, w_C, h)`, with `w_U = 1 − w_A − w_C` and all `w >= 0`:

    x(t) = w_A u_A(t) + w_C u_C(t) + w_U u_U(t)
    S(96) = x(96);   S(t) = a x(t) + (1 - a) S(t-1),   a = 1 - 2^(-1/h)  (a = 1 at h = 0)
    p_deg(t) = 1 / (1 + exp(-S(t)))  for t >= 96;  p_deg = 0, class probabilities clean, for t < 96

**Interpretation.** If the `p_m` were calibrated, with conditionally independent evidence, the
unweighted sum of log odds would be the naive-Bayes posterior log odds. Here the weights temper the
strong dependence between the two GBDTs: their clean-peak rank correlation is 0.95.
- **Output:** `p_deg` is a monotone score, **not a calibrated probability of the tip state**.
- **Memory:** the EWMA holds one scalar, and nothing is absorbing (no new Bayesian filter).

**Alarm and threshold.** The alarm row is `t_hat = min{t : p_deg(t) >= tau(theta)}`.
- `tau(theta) = calibrate_threshold(peaks of the 20 fitting-clean scans, 0.05)`: the next float above
  the second-highest peak, so k = 1 of 20 alarms.
- Strictly increasing transforms of `S` leave every alarm unchanged, which is why the weights live on
  the simplex.
- **Anchors:** a vertex with h = 0 is a strictly increasing function of one detector's `p_deg`. It
  therefore has exactly that detector's alarms at every k, and its classes too. This was checked
  exactly (section 6).

**Classes.** A linear opinion pool of the base detectors' conditional damage-class distributions:

    c_m(t) = q_m(t)[1:4] / sum(q_m(t)[1:4])   (uniform if the detector puts zero mass on damage)
    class_probs(t) = (1 - p_deg(t), p_deg(t) * sum_m w_m c_m(t))

The rows are valid distributions. The official class is the argmax of the pooled `c` at the last row
of a scan that alarmed.

**Objective (exact official metric).** With true onset `t_i` and `N = 1024` lines:

    J(theta) = (1/80) sum over degraded i of  L_i
    L_i = t_hat_i - t_i  if t_hat_i >= t_i;  N - t_i  if premature (t_hat_i < t_i) or missed

This is computed with `evaluation.metrics.score_scans` at `tau(theta)`.
- `J` is piecewise constant in `theta`.
- The policy also records k = 0 and k = 2, false alarms, valid / premature / missed counts, and
  macro-F1.

**Bayesian optimisation.**
- **Surrogate.** A Gaussian process on `(w_A, w_C, h/32)` with kernel
  `sigma_f^2 * Matern_5/2(ARD) + sigma_n^2 * I` and normalised targets.
  - `n_restarts_optimizer` = 8; seed 20261214.
  - The white term absorbs the jumps of a latency computed on 80 scans.
- **Acquisition.** Expected improvement, with `xi = 0` and the latent (noise-free) standard deviation:

      EI(theta) = (y* - mu) Phi(z) + sigma phi(z),   z = (y* - mu) / sigma,   y* = best observed J

- **EI search.** EI is maximised over a fixed set of 9,920 candidates:
  - 8,192 Sobol points mapped uniformly to the simplex × [0, 32];
  - 512 points on each simplex edge;
  - the 3 vertices at 64 values of `h`.
- **Initial design.** The 3 anchors (h = 0), then 8 scrambled Sobol points.
- **Incumbent.** The lowest J. Ties go to the lower k = 0 latency, then fewer premature alarms, then
  the earlier evaluation.

## 3. Bayesian optimisation run

`reports/stage5b_bo.json` records every evaluation and the incumbent trajectory. For each EI step it
also records the parameters, the GP mean and its latent and total standard deviation before
evaluation, EI, the fitted kernel and the log marginal likelihood. Run time was 7 s.

![BO](reports/figures/stage5b_bo.png)

| Evaluations | J (rows) |
|---|---|
| Anchors: GBDT A / change-only / CUSUM | 262.2 / 242.3 / 327.3 |
| 8 Sobol policies: min / median / max | 208.8 / 232.3 / 243.0 |
| 21 EI steps: min / median / max | 201.8 / 216.6 / 257.1 |
| Selected (evaluation 26, EI) | 201.8 |

**What the run shows:**
- **The improvement is broad, not a narrow optimum.** 26 of the 32 evaluations beat the best anchor,
  and 7 are within 10 rows of the best. Even before any EI step, 6 of the 8 random Sobol mixtures
  beat it.
- **The selected point is partly a lucky draw.** A GP refitted on all 32 evaluations (descriptive,
  `reports/stage5b_gp_final.json`) gives:
  - noise standard deviation 5.3 rows;
  - posterior mean at the selected point 207.1 ± 2.8 rows, against 201.8 observed.
- **Half-life matters little.**
  - The GP length-scales are 0.52 and 0.52 for the weights, and 3.18 in units of h/32 for the half-life.
  - Policies with h ≈ 0.5-0.7 reached 205-208 rows.
  - The selected h = 31.9 lies at the edge of the permitted range [0, 32]. The range was not extended.

## 4. Results

### 4.1 OOF (policy development)

Every method's threshold comes from its own 20 OOF clean peaks. The baseline was fitted externally on
all 150 training scans. The BO policy was selected on these scans.

| Method | k = 0 | k = 1 (median) | valid / premature / missed (k = 1) | k = 2 | macro-F1 (k = 1) |
|---|---|---|---|---|---|
| Official baseline (external fit) | 316.4 | 313.9 (212) | 35 / 6 / 39 | 309.6 | 0.310 |
| CUSUM (OOF) | 337.9 | 327.3 (309) | 33 / 4 / 43 | 299.0 | 0.321 |
| GBDT A | 382.4 | 262.2 (158) | 42 / 8 / 30 | 247.8 | 0.330 |
| Change-only GBDT | 327.9 | 242.3 (133) | 50 / 15 / 15 | 250.6 | 0.349 |
| Bayes B | 372.8 | 352.7 (290) | 39 / 6 / 35 | 278.6 | 0.286 |
| **BO policy** | **225.0** | **201.8 (128.5)** | 58 / 13 / 9 | **203.8** | **0.392** |

**Per class at k = 1:** mean / median latency (valid / premature / missed), with F1 in the last two
columns.

| Method | blunting | fracture | double tip | debris | F1 clean | F1 double tip |
|---|---|---|---|---|---|---|
| Change-only | 216 / 129 (17/2/1) | 255 / 163 (10/7/3) | 370 / 340 (6/3/11) | 128 / 62 (17/3/0) | 0.70 | 0.00 |
| GBDT A | 213 / 150 (14/3/3) | 248 / 134 (12/3/5) | 431 / 451 (1/1/18) | 157 / 72 (15/1/4) | 0.55 | 0.00 |
| CUSUM | 329 / 278 (9/0/11) | 301 / 305 (11/1/8) | 362 / 309 (4/2/14) | 317 / 298 (9/1/10) | 0.46 | 0.17 |
| **BO policy** | 188 / 98 (18/1/1) | 201 / 133 (13/6/1) | **289 / 249 (10/3/7)** | 129 / 70 (17/3/0) | 0.79 | 0.13 |

**Per pitch at k = 1:**

| Pixel size | BO policy | Change-only | GBDT A | CUSUM |
|---|---|---|---|---|
| 1 nm/px | 271.5 (24/10/6) | 315.0 (20/12/8) | 308.7 | 439.6 |
| 5 nm/px | 132.0 (34/3/3) | 169.6 (30/3/7) | 215.6 | 215.0 |

**Paired source-group bootstrap** (70 groups, OOF, policy minus method):
- Change-only: −40.6 rows (95 % interval −76.9 to −11.4).
- GBDT A: −60.4 (−108.1 to −19.1).
- CUSUM: −125.5 (−166.2 to −84.0).
- Macro-F1 against change-only: +0.042 (−0.015 to +0.102).

These intervals ignore the selection of the policy on the same scans, so they are too narrow.

### 4.2 Development (25 scans, evaluated once after freezing; examined in earlier stages)

Each threshold is the method's OOF k = 1 threshold. The full models are used.

| Method | FA / 5 clean | latency mean (median) | valid / premature / missed | macro-F1 |
|---|---|---|---|---|
| NullDetector | 0 | 564.4 (604.5) | 0 / 0 / 20 | 0.067 |
| Official baseline | 0 | 366.4 (275.5) | 7 / 1 / 12 | 0.258 |
| CUSUM | 1 | 330.4 (281.5) | 10 / 0 / 10 | 0.345 |
| GBDT A | 1 | 307.6 (275.5) | 10 / 0 / 10 | 0.184 |
| Change-only GBDT | 1 | 269.1 (188.0) | 12 / 1 / 7 | 0.282 |
| Bayes B | 0 | 377.1 (284.5) | 8 / 1 / 11 | 0.256 |
| **BO policy** | **2** | **230.6 (175.5)** | 14 / 1 / 5 | 0.289 |

**Breakdowns:**
- **Per class (BO policy):**
  - blunting 90 rows (5/0/0);
  - fracture 188 (2/1/2);
  - double tip 537 (2/0/3);
  - debris 108 (5/0/0).
- **Per pitch (BO policy):** 1 nm/px 255.4 (1/3 false alarms); 5 nm/px 205.7 (1/2 false alarms).
- **Paired dev bootstrap (20 groups):**
  - against change-only: −38.5 (−97.8 to +8.5);
  - against GBDT A: −77.0 (−152.4 to −13.0);
  - against CUSUM: −99.8 (−179.8 to −28.7).
- **Macro-F1 against change-only:** +0.007 (−0.133 to +0.145).

Full tables, including the confusion matrices, are in `reports/stage5b_comparison.md`.

![Trajectories](reports/figures/stage5b_trajectories.png)

## 5. Does it combine evidence, or only allow more false alarms?

These are post-freeze diagnostics, outside the BO budget and not used for selection.

![Comparison](reports/figures/stage5b_comparison.png)

**For genuine combination (OOF):**
1. **Matched false alarms.** Every OOF comparison is at the same number of clean alarms (k). The policy
   leads at every k from 0 to 5, and most clearly at k = 0: 225 rows against 328 for the best single
   detector.
2. **Smoothing alone does not explain it.**
   - The change-only GBDT with the same half-life reaches 234.5 at k = 1 and 303.7 at k = 0.
   - The full policy reaches 201.8 and 225.0.
3. **Leave-one-detector-out (k = 0 / 1 / 2):**

   | Removed | k = 0 | k = 1 | k = 2 |
   |---|---|---|---|
   | GBDT A | 248.3 | 213.9 | 207.9 |
   | change-only | 295.9 | 248.7 | 241.0 |
   | CUSUM | 324.1 | 237.1 | 240.9 |

   - The working pair is change-only + CUSUM. GBDT A adds about 12 rows in-sample, which is within the
     noise.
   - Removing CUSUM loses most of the k = 0 gain.
4. **Mechanism.** The detectors' clean false peaks fall on different scans.
   - The highest clean peaks are 066 and 069 for GBDT A, 066 and 123 for change-only, and 075 and 130
     for CUSUM.
   - Clean-peak rank correlations: GBDT A–CUSUM 0.62, change-only–CUSUM 0.58, but 0.95 between the two
     GBDTs.
   - Scan 066 sets the GBDT k = 0 threshold (u = +1.6 and +1.1) but has u = −2.0 for CUSUM. Averaging
     lowers the clean maximum relative to damage.
   - Post-onset separation AUC: 0.939 for the policy, against 0.906 (change-only), 0.886 (GBDT A) and
     0.814 (CUSUM).
5. **Complementarity at k = 1.**
   - Valid alarms: 58 for the policy, against 50 / 42 / 33 for the single detectors.
   - 7 damaged scans are detected validly only by the policy; 6 are detected by some anchor but not by
     the policy.
   - The per-scan best anchor (an oracle bound) would give 197 rows.
   - The gain comes from fewer misses (9 against 15) and fewer premature alarms (13 against 15). The
     policy's valid alarms come slightly later than change-only's (mean 139 against 132 rows), so the
     policy is slower on 40 scans and faster on 20.
   - Double tip improves most: 10 valid against 6 for change-only and 1 for GBDT A.

**Against (honest estimates):**
6. **Nested selection check.** For each held-out fold, the policy among the 32 that is best on the
   other four folds is chosen and applied with their threshold (16 clean scans). The BO itself saw all
   folds, so this still flatters slightly.

   | Threshold on 16 clean scans | BO selection | Change-only | GBDT A | CUSUM |
   |---|---|---|---|---|
   | k = 1 (≈ 6 %) | 235.8 (3/20 FA) | 239.1 (2/20) | 274.5 (3/20) | 311.2 (2/20) |
   | k = 0 (the official rule for 16 scans) | **216.7** (2/20) | 326.1 (1/20) | 363.2 (1/20) | 332.0 (1/20) |

   - At the one-alarm point the 40-row in-sample gain shrinks to about 3 rows, with one more false
     alarm.
   - At the strict point a gain of about 110 rows survives, again with one more false alarm.
7. **Dev false alarms and matched counts** (5 clean scans, so very coarse):
   - The policy's dev false alarms are 091 (also change-only's false alarm) and 120.
   - CUSUM's dev peak on 120 (u = +0.29) is above all 20 of its OOF clean peaks. The policy's peak on
     120 is likewise above all its OOF clean peaks.
   - When exactly k of the 5 dev clean scans alarm:

     | Dev clean scans alarming | BO policy | Change-only | GBDT A | CUSUM | Bayes B |
     |---|---|---|---|---|---|
     | 1 of 5 | 249.7 | 250.8 | 266.3 | 210.7 | 226.1 |
     | 0 of 5 | 323.4 | 330.9 | 357.6 | 359.9 | 248.6 |

   - At matched dev false-alarm counts the policy only ties change-only.
   - The fused score inherits CUSUM's response to some clean scans. Earlier stages linked those
     responses to content drift (Stages 4 and 5).

**Verdict.** On the fitting scans the policy genuinely combines complementary evidence, especially at
very low false-alarm rates. Its gain at the nominal 5 % point is mostly selection optimism. On dev it
gave lower latency at the official thresholds, but with one more false alarm, and no gain at matched
false-alarm counts.

## 6. Verification

**Tests:** `tests/test_stage5b.py`, 24 tests. 23 pass in the official environment (122 s). The 24th,
BO reproducibility, needs scikit-learn: it is skipped there and passes in ml-env (6 s). Log:
`logs/stage5b_tests.log`.

| Check | Result |
|---|---|
| Transform, clip, half-life and conditional-class formulas by hand; invalid policies refused | pass |
| Fusion core equals a hand computation row by row; warm-up rows clean whatever the inputs | pass |
| Fast vectorised objective path equals the row-by-row detector core | bit-identical |
| Anchors reproduce GBDT A, change-only and CUSUM (alarms, classes, k = 0, 1, 2) | exact |
| Stored probabilities valid (`p` in [0, 1), rows sum to 1, `P(clean) = 1 − p_deg`, rows 0-95 clean) | pass |
| Official causality audit (cuts 60, 95, 96, 103, 150, 300); truncated runs equal prefixes | pass |
| Streaming detector equals cached fusion (fit and dev samples) | bit-identical |
| Official gated runner: 25 dev and 100 fit scans equal cached; official CLI score equals ours | bit-identical / match |
| Fresh state per scan (interleaved instances); line order and pixel size checked; prohibited metadata ignored | pass |
| Threshold = official rule on the 20 OOF fused clean peaks; BO history follows the protocol; incumbent and adoption follow the frozen rules | pass |
| BO reruns to an identical history (parameters, objectives, EI) | pass |
| Calibration scans refused and absent from every output | pass |
| Base detector models, configs and their stored OOF and dev predictions unchanged (sha256) | pass |
| Stage 2-5 OOF and dev metrics reproduced by the Stage 5B scripts | pass (assertions) |

**Sharing.** The detector runs one `CausalFeatureExtractor` per scan. It feeds both tree models and
CUSUM, so the features are computed once.

**Checksums.** 2,910 earlier files are unchanged: cache, configs, models, reports, runs, scripts,
`spm`, tests, logs, and the Stage 0-5 reports. The official environment's file list, sizes and times
are unchanged, and so is the upstream package.

One test had a bug in the test itself: it imported the BO script, which needs scikit-learn. It now
applies the frozen tie-break rule directly, and the suite was rerun.

## 7. Runtime

| | Value |
|---|---|
| BO, 32 evaluations including GP fits | 7 s |
| Official runner, 4 workers | dev 48 s, fit 171 s |
| Single core, full detector | 3.7 ms per row (1 nm/px), 8.7 ms per row (5 nm/px) |
| Fusion layer alone | 0.013 ms per row |

Feature extraction dominates the cost. The detector costs about the same as one GBDT.

## 8. Limitations

1. **The OOF policy results are optimistic.** The nested check, not the in-sample table, is the honest
   estimate at k = 1.
2. **20 clean fitting scans.** At k = 1 the threshold is the second-highest clean peak. Averaging packs
   the fused clean peaks closely together, so small shifts change the false-alarm count. On dev, 2 of 5
   clean scans alarmed.
3. **Dev is small, has been examined in five stages, and has only 5 clean scans.**
4. **The OOF CUSUM centre comes from out-of-fold refits, but dev uses the full Stage 2 CUSUM.** The
   same holds for the two GBDTs: OOF uses fold models, dev uses full models.
5. **The selected half-life sits at the bound of the specified range.** The surface is flat in h, so
   this is weakly determined.
6. **The class fusion reuses the detection weights.** Macro-F1 gains are not significant.
7. **Mostly synthetic surfaces.**

## 9. Recommendation and decisions for review

**By the frozen rule, the BO policy proceeds as the proposed primary detector for final calibration.**
The change-only GBDT is preserved unchanged as the fallback, and the Stage 5 selection outcome is
unchanged. I'd call the recommendation **tentative**:
- **Supports it:** a large gain at very low false-alarm rates (OOF and nested); more double-tip
  detections; the lowest dev latency.
- **Weakens it:** at the nominal one-alarm point, the nested estimate equals the change-only GBDT; dev
  false alarms doubled (2/5 against 1/5); and at matched dev false-alarm counts there is no gain.

**Decisions for you:**
1. **Which detector goes to final calibration:** the BO policy, the change-only fallback, or both with
   a rule fixed before calibration. Calibration then sets the threshold on scans none of them has seen.
2. **Which operating point the final calibration targets.** The policy's advantage is largest where
   no clean training alarm is allowed. That matters if the final threshold is set on few clean scans.
3. **Whether to accept the inherited CUSUM false-alarm risk** shown by dev scan 120, or to cap
   CUSUM's weight. Capping it would be a new, separately frozen variant, so I did not do it.

I started nothing beyond Stage 5B: no final calibration and no official validation.

## 10. Deliverables and reproduction

| Deliverable | Path |
|---|---|
| Detector (official interface `spm.fusion:FusionDetector`) | `spm/fusion.py` |
| Frozen specification / selected policy | `configs/stage5b_spec.json`, `configs/stage5b_policy.json` |
| BO script / history and selection | `scripts/stage5b_bo.py`, `reports/stage5b_bo.json`, `reports/stage5b_gp_final.json` |
| Shared helpers, exact objective | `scripts/stage5b_common.py` |
| Comparative results | `scripts/stage5b_evaluate.py`, `reports/stage5b_results.json`, `reports/stage5b_comparison.md` |
| Figures | `reports/figures/stage5b_bo.png`, `stage5b_trajectories.png`, `stage5b_comparison.png` |
| Streaming, runtime | `scripts/stage5b_stream.py`, `reports/stage5b_stream.json`, `runs/stage5b/official_policy_{dev,fit}/` |
| Predictions | `runs/stage5b/policy/{oof,fit,dev}/` |
| Tests, logs | `tests/test_stage5b.py`, `logs/stage5b_*.log` |

```sh
cd $ROOT
. ./env.sh
export MPLCONFIGDIR=$P/.home/mpl
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python     # official environment
ML=$P/ml-env/bin/python                                      # project ML environment (scikit-learn)
run() { taskset -c 0-3 nice "$@"; }

run $ML scripts/stage5b_bo.py              > logs/stage5b_bo.log 2>&1        # GP-BO, 32 evaluations; writes the frozen policy
run $PY scripts/stage5b_evaluate.py        > logs/stage5b_evaluate.log       # OOF comparison, dev once, diagnostics
run $ML -W ignore scripts/stage5b_plots.py > logs/stage5b_plots.log
run $PY scripts/stage5b_stream.py          > logs/stage5b_stream.log         # official runner, about 4 min
run $PY -m unittest -v tests.test_stage5b  > logs/stage5b_tests.log 2>&1
run $ML -W ignore -m unittest -v tests.test_stage5b.ProtocolTests.test_bo_is_reproducible >> logs/stage5b_tests.log 2>&1
```

The earlier stages' inputs must exist: the Stage 1 cache and splits, Stage 2-5 predictions and models,
and the Stage 0 baseline predictions.
