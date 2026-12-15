# TipGuard methodology: what we do and why

This document explains the design of TipGuard and the evidence behind each decision. Experiment IDs (EXP-NN) refer to entries in [experiment_log.md](experiment_log.md); commands to reproduce them are in [reproducibility.md](reproducibility.md).

---

## 1. The problem as the scorer defines it

An AFM image is acquired line by line. At some unknown line `y0` the tip degrades: it blunts gradually, fractures abruptly, becomes a double tip, or picks up debris. The detector receives each line (trace and retrace) once, in order, and must output `p_deg(y)`. The predicted onset is the first line with `p_deg ≥ τ`. The official scorer ([scoring_protocol.md](scoring_protocol.md)) then measures:

- **latency:** `ŷ0 − y0` for a valid trigger. A **premature** trigger (`ŷ0 < y0`) or a **missed** event both cost `1024 − y0`, so a false early alarm is as bad as never detecting;
- **false-alarm rate:** on clean scans, with τ calibrated so that at most 5 % of clean scans alarm;
- class macro-F1, radius RMSE and surface RMSE as secondary outputs.

Two consequences shaped everything:
- It is a **sequential change-detection** problem with a hard false-alarm budget. The quantity to optimise is *delay at a fixed false-alarm rate*, not per-line accuracy.
- Because premature alarms cost the maximum, a detector must accumulate evidence, not fire on single suspicious lines.

## 2. Architecture

```
line y ─► causal features (lines ≤ y only) ─► 9 evidence models ─► mean log-likelihood ratio ─► one-sided CUSUM ─► p_deg(y)
           • scene statistics z-scored against the guaranteed-clean lines 0–102
           • one-sided UPPER bounds on the tip apex radius (morphological certificate, flank bound)
           • their low-quantile trends and informative fractions
```

- **Per-line evidence.** A gradient-boosted classifier estimates `P(line is visibly degraded | features)`. Its log-odds minus the training prior gives a per-line log-likelihood ratio (LLR).
- **CUSUM:** `S_y = max(0, S_{y−1} + clip(LLR_y) − k)` and `p_deg = S/(S + s0)`. CUSUM is the classical minimax-optimal detector of a change in distribution under a false-alarm constraint (see the change-detection references in [literature_review.md](literature_review.md)). The drift `k` trades delay against robustness to transient evidence.
- **Bagging (EXP19).** Nine models trained on different subsets are averaged *at the evidence level* into one stream, then one CUSUM. This is not alarm fusion. It reduces the training-draw variance of the clean-scan peak that sets τ: the spread under a strict threshold halved, SD 27 → 14 lines.

**Why these features.** A degraded tip changes the image in physically constrained ways. Morphological dilation can only *remove* detail, so a sharp feature in the image proves the tip is at least that sharp. We use the official certificate (the smallest cap radius still leaving a residual after opening) and a flank-slope bound. Both are **one-sided upper bounds** on the apex radius, the same logic as Villarrubia's blind tip estimation. Scene statistics (roughness, gradient energy, high-frequency content) are referenced to lines 0–102, which the challenge guarantees are clean.

**Why trace − retrace is not used as tip evidence.** The forward and backward channels share the tip, so their difference carries scanner and feedback effects rather than tip state. On our data it does not separate clean from degraded lines (AUROC 0.44–0.52, EXP01).

## 3. Training on simulated scans

**What.** The evidence models are trained **only on scans generated with the organizers' simulator**: line-by-line morphological dilation with seeded surfaces, tip schedules and confounders. No official scan is used for training.

**Why.**
- The simulator is the data-generating process of the challenge. Our wrapper reproduces all 132 analytic training scans **bit-exactly** (EXP04), so simulated scans are draws from the same distribution and come with exact per-line labels.
- The starter material describes the simulator as a means "to generate synthetic training data".
- It yields thousands of labelled scans instead of 150, and keeps all 150 official train scans available for honest evaluation.

**Line labels.** A line is positive from the `first_observable_line` onward (the first line where the degraded image differs from the nominal one by > 0.3 nm) and negative before the onset. Lines between onset and observability are excluded. That way the model is never asked to detect something physically invisible.

**What the simulated data contains (final model, per member):** 2180 standard balanced scans, 400 "hard" 1 nm/px textured scenes, and 420 scenes whose **feature density changes along the scan** (Section 5). Evidence for each ingredient:
- **Scaling plateaus.** Mean latency flattens near ~185 lines after ~2000 scans (EXP10), so more of the same data does not help.
- **Hard scenes** reduce misses (21 → 12) and improve double-tip and real-AFM-derived scenes (EXP10). The gain is consistent across seeds at the leaderboard threshold (EXP16).

## 4. Choosing hyperparameters without touching official data

- CUSUM `k ∈ {0, 1, 2}` is chosen on a **synthetic selection set**, never on official scans.
- The first selection set (synthA, 100 scans) proved too small: its choices were non-monotone in k. We therefore **pre-declared** synthB (500 scans, 100 clean, fresh seeds) before looking at any result on it, and re-selected every candidate there (EXP20).
- Consequence we report honestly: an earlier model's 154.5-line result came from the noisier synthA choice; under synthB selection it is 167.1. All final comparisons use the synthB protocol.
- The official threshold τ is never tuned. It follows the official rule: per fold in CV, and on the pooled clean scans for the final submission.

## 5. Observability: the central finding

**Diagnosis (EXP17).** The remaining premature alarms are not explained by simulator confounders (drift, tilt, noise, feedback parachuting; no association). In 8 of 15 cases the alarm is preceded by the upper bound on the apex radius loosening ≈ 2.4× while the fraction of informative lines falls. The scene stopped containing features sharp enough to certify a sharp tip, and the model read "cannot certify sharp" as "blunt".

**Causal confirmation (EXP18b).** We generated fresh scenarios in which only feature *density* changes (smooth masks, healthy tip). A healthy tip scanning into a sparser region alarms in **~60 %** of cases in every earlier model.

**Why the obvious fix fails (EXP18a).** Treating uninformative bound evidence as missing (censoring), using a warm-up after an empty reference, or vetoing alarms when the bound certifies a healthy radius all *hurt* (+23 to +80 lines). The reason is physical: **blunting itself erases certifiable sharpness.** The informative fraction falls from 0.98 to 0.75 after blunting onset (debris 0.96 → 0.80), so uninformativeness is also genuine degradation evidence. A veto also destroys double-tip detection, because an apex-radius bound says nothing about a second apex.

**The principle we adopt.** Failure to certify a sharp tip is not *by itself* evidence of blunting. Its weight depends on whether the scene is *expected* to be informative. A single line cannot resolve this (the tip–sample identifiability limit: a blunt tip makes a sharp sample look smooth). Context can, so we let the model learn it. We train on scenes whose informativeness changes for non-tip reasons, with degradations placed in both informative and uninformative contexts.

**Result (EXP18c, EXP20; final detector vs the same architecture without these scenes):**
- official latency unchanged (+0.6 lines [−18, +25]);
- on fresh held-out scenarios: 27 fewer healthy-tip false alarms (p = 1.5·10⁻⁸) and 16 fewer premature alarms on degraded scans (p = 3·10⁻⁴), with no loss of detections (p = 0.84).

The remaining cost is physical: in very sparse scenes some degradations are detected later or not at all, because they are barely observable.

## 6. Physical validation of the detector (EXP12)

The detector was tested on **matched twins**: the same simulated surface and noise, scanned with a healthy tip and with each degradation kind.
- **Response:** the detector responds to the tip (76 % detected, 2/60 twin false alarms; the official baseline gets 41 % and 5/60).
- **Severity:** detection rises monotonically with physical severity (e.g. blunting to R = 4 nm: 5/20; to 35 nm: 19/20).
- **Double tips:** of 240 double-tip scans, 32 are physically unobservable (apex height difference 3 nm on low-relief fibres), and none of them is detected, as it should be. Observability depends on the height difference relative to relief, not on lateral separation.
- **Limitation:** a clean tip with an abrupt change of surface *category* mid-scan can trigger alarms. Training to ignore such switches (EXP14, EXP16) works in simulation (41 % → 9 % false alarms) but costs 10–20 official lines. This robustness–sensitivity trade-off is real and reported rather than hidden.

## 7. What we tried that did not work, and why it matters

| Idea | Result | Lesson |
|---|---|---|
| Generic features + CUSUM (EXP01) | +41 lines vs baseline | Scene content dominates clean-scan peaks; reference-relative physics is needed |
| Alarm-level fusion of specialists (EXP07) | +26 to +35 lines | With a first-alarm metric at fixed FAR, fusion inherits the union of clean tails, so τ rises |
| Ghost (double-tip) features stacked into the model (EXP13) | +33 to +43 lines | The signal is weak and scene-dependent; 3× slower |
| More synthetic data of the same kind (EXP10) | plateau ~185 | Diversity, not volume, matters |
| Hand-coded observability gates (EXP18a) | +23 to +80 lines | Uninformativeness is ambiguous evidence (Section 5) |
| Oracle over all models (EXP15) | ≤ 23 lines of headroom | Errors are highly correlated (φ 0.6–0.7); no fusion pursued |

## 8. Secondary outputs

- **Classification** (EXP05, EXP11): a lag-trained classifier is applied at the trigger line. Macro-F1 is 0.459 [0.385, 0.527] vs 0.289 for the baseline. With perfect detection the bound is 0.555–0.617, so classification is detection-limited.
- **Reconstruction** (EXP06, offline after the scan): radius RMSE 8.40 vs 11.17 nm and surface RMSE 2.92 vs 3.22 nm vs the baseline (both CIs exclude 0).

## 9. Limitations and open questions

- Double tips remain the weakest class; part of this is physical non-observability.
- The clean-scan false-alarm tail is set mostly by real-AFM-derived scenes (a sim-to-real gap). Training is simulation-only.
- Robustness results come from simulated scenarios of the same generator family as part of the training data. They are not evidence of performance on a physical instrument.
- No real hardware integration or closed-loop control is implemented.
