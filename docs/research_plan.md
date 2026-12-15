# Research Plan — TipGuard

_Draft v0.1, 2026-12-15. To be revised after reviewing Azza's methodology. Nothing here has been run yet. All "expectations" are hypotheses._

## 1. Research question

> Can physics-informed, **self-referenced** per-line features combined with sequential change-point detection detect SPM tip degradation earlier, at the same false-alarm budget, than the official windowed-quantile baseline? And can the same features classify the degradation type?

## 2. What the scoring rewards (see docs/challenge.md §6)

- Latency is averaged over **all** degraded scans. Misses and premature triggers both cost N_y − y₀ (≈ 100–920 lines). **Avoiding misses matters more than shaving a few lines off valid triggers.** The baseline misses 23 of 40 on val.
- τ is fixed by the **3rd-highest clean-scan peak** of p_deg across 40 clean scans. One noisy clean scene sets the threshold, so p_deg must stay flat on clean scans *for the whole scan*.
- A trigger on a degraded scan before y₀ counts as premature. The detector must be quiet on the pre-onset part of degraded scans too.
- The class is read from the **last line only**, so classification can use all post-trigger evidence.
- Reconstruction is offline (whole scan).

## 3. Structural priors we can legitimately exploit

1. **Lines 0–102 are always clean** (y₀ ∈ [103, 921] by spec; the generator samples strictly within 10–90 %). Every scan supplies its own clean reference of ≥ 103 lines, and there's no need to trigger before line 103.
   _Caveat: this is a property of the challenge generator, so state it in the write-up as an assumption that does not transfer to real instruments._
2. **Degradations persist** (no detachment in the current data). Post-onset evidence accumulates, which suits CUSUM-type statistics.
3. **Most degradations are visible on the onset line** (median first-observable delay 0 lines for fracture, double tip and debris; 8.5 for blunting). Low latency is physically possible.
4. **Physics of dilation:** the image can never be sharper than the tip. Sharpness-floor statistics (minimum apparent feature radius, maximum slope, high-frequency PSD) are one-sided tip bounds. Scene content can only make them look *blunter*, never sharper.

## 4. Candidate approach (layered, each layer testable on its own)

### Layer A — causal per-line preprocessing
- Row-wise levelling (polynomial fit per line) only; no image-wide normalisation.
- Combine channels: `min(trace, retrace)` removes parachuting tails (as the baseline does). Keep `trace − retrace` as a separate feature stream for testing H3.
- Resample 5 nm/px lines to a common physical scale, or build pitch-specific features (the 2 nm apex is sub-pixel at 5 nm/px, so cone-dominated).

### Layer B — per-line physics features (all causal, O(N_x))
| Feature family | Targets | Rationale |
|---|---|---|
| Apparent apex radius / cap-fit certificate (baseline's) | blunting, fracture | 1-D Villarrubia certainty test |
| Max local slope, slope quantiles | blunting, fracture | Tip flanks bound the measurable slope |
| High-frequency PSD fraction (line-wise) | blunting | Lit. [13] |
| Peak-width distribution (narrowest features) | blunting, debris | Lit. [14] |
| Self-similarity at a lag: autocorrelation of the derivative within a line; cross-correlation with earlier lines at (Δu, Δv) | double tip, debris | Ghost features repeat at a fixed offset |
| Trace/retrace residual stats | confounder or tip? | H3 |

### Layer C — sequential detection on self-referenced statistics
- Standardise each feature against **this scan's own lines 0–102** (robust median/MAD), and optionally update with an exponentially weighted reference that is frozen once evidence starts to accumulate.
- Detectors to compare: one-sided **CUSUM** (step model, for fracture/debris/double tip), **CUSUM on a drift/slope model** (blunting), **FOCuS** [5], **BOCPD** [17].
- Map the statistic to `p_deg` monotonically (e.g. 1 − exp(−S/s₀)). The official τ calibration then sets the operating point.

### Layer D — learned components (only if A–C leave headroom)
- Per-line or short-window classifier (HistGradientBoosting, then a small 1-D CNN) over the self-referenced feature vector. Its log-odds feed CUSUM (likelihood-ratio CUSUM).
- **Training data:** the official train split, plus **synthetic scans from the digital twin** (exact labels, unlimited). Check the organizer's position on synthetic training (open question #4). Sweep surface kinds and confounder seeds disjoint from evaluation.
- Classification (last line): features aggregated over post-trigger lines → 4-way classifier.

### Layer E — reconstruction (offline, in `finalize()`)
- R̂(y): the post-trigger trend of the apparent-radius statistic, mapped to nm with a calibration fitted on train (blunting = linear ramp to a plateau; fracture = step). Classes 1–2 only are scored. Use R₀ elsewhere.
- Ŝ: Villarrubia erosion of the levelled image by the estimated per-line tip (the baseline does this to 12 nm depth). Optional: block-wise blind tip estimation on post-onset lines (Gwyddion stripe idea [6]); differentiable BTR [4] is too slow for the time budget.

### Optional research add-on — perpendicular rescan
Not part of the scored API. If time allows, an **offline study** on twin-generated scans: does a 90° rescan requested at a candidate trigger separate tip artifacts from scan-direction feedback artifacts, and what does it cost in extra lines? Report it separately from official metrics.

## 5. Hypotheses

- **H1** Self-referenced CUSUM on sharpness-floor features reduces val mean latency vs the baseline at FAR ≤ 5 %, mainly by reducing misses.
- **H2** Lag self-similarity features detect double tips that the radius-based baseline misses (baseline: 0 of 10 on val).
- **H3** Trace − retrace statistics carry little tip information (feedback-dominated). An 8-scan first look agrees; test on all 200.
- **H4** Standardising against lines 0–102 reduces clean-scan peak p_deg (lower τ) compared with history-quantile references.
- **H5** Training a per-line classifier on twin-generated data improves on train-only training without hurting val. Watch for simulator overfitting.

## 6. Baselines (all run through the official harness)

1. Do-nothing (`NullDetector`).
2. Official `BaselineDetector`. **Reproduce the organizer's numbers first.**
3. Single-feature CUSUM (apparent radius only).
4. Simple per-line statistic thresholding (max slope / PSD) without sequential accumulation.
5. Our full detector, plus ablations removing each feature family and each layer.

## 7. Evaluation protocol

- **Development:** K-fold (K = 5) on **train only**, stratified by class × pitch. Verified: every train/val scan has a unique base surface and train ∩ val = ∅, so scan-level folds don't leak scenes. As a stricter **scene-generalisation** check, also run leave-one-`sample_category`-out (val contains `kinetoplast_DNA`, which is absent from train). τ is calibrated within each fold on that fold's training clean scans.
- **Val:** used sparingly as a held-out check of selected configurations (≤ a handful of looks, all logged). Report val numbers with τ from **train only** (honest) *and* with the official pooled train + val τ (protocol-conformant).
- **Final:** official `calibrate` on pooled train + val clean scans, then `blind_submit.py` on the blind test.
- **Metrics:** FAR (clean scans), valid/premature/missed counts, mean/median latency (all degraded scans, as official), valid-only latency, per-class latency, macro-F1, radius RMSE (classes 1–2, computed locally from `tip_params`), surface RMSE (on twin-generated scans only), ms/line on M5, causality audit pass.
- **Uncertainty:** bootstrap CIs over scans; ≥ 3 seeds for anything stochastic. With 40 val degraded scans, differences under ~30 lines in mean latency are likely noise.

## 8. Risks

| Risk | Mitigation |
|---|---|
| τ dominated by one weird clean scene | Self-referencing; cap the feature contribution; inspect the top-3 clean peaks |
| Overfitting 150 train scans / simulator idiosyncrasies | Grouped CV, simple models first, twin data with disjoint seeds |
| Blind-test package or submission format unknown | Ask the organizer now; keep the detector in the official `step()` contract |
| Double tips invisible on low-relief scenes (5 unobservable) | Accept the floor; report it |
| Runtime | Target < 5 ms/line; full val pass < 5 min on M5 |
| Scope creep | Detection first (primary metric), then classification, then reconstruction |

## 9. Timeline (CET)

| When | Goal |
|---|---|
| Tue 15 Dec | ✅ Setup, data verified. Next: review Azza's method; reproduce baseline on train/val; feature exploration |
| Wed 16 Dec AM | Layers A–C, grouped CV, first val look |
| Wed 16 Dec PM | Classification + double-tip features; reconstruction v1 |
| Thu 17 Dec AM | Freeze model; final τ; blind-test run (if released); ablations, figures |
| Thu 17 Dec PM | Video, 1–2 page summary, code clean-up; submit well before 05:59 CET Fri |
