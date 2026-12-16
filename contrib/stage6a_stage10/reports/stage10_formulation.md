# Stage 10 — mathematical formulation

Code: `spm/classify.py`. Frozen settings: `configs/stage10_spec.json`, `configs/stage10_frozen.json`.

## 1. What may change

The detector emits, causally, `p_t` (p_deg) and `q_t ∈ Δ⁵` for rows t = 0..1023. With
alarm row `a = min{t : p_t ≥ τ}` the official prediction is

    ĉ = 0                              if no alarm
    ĉ = 1 + argmax_{c=1..4} q_1023[c]  otherwise

Only `q_1023` is emitted after all rows are seen, so a function of rows 0..1023 written
there is causal. Stage 10 sets, when `a` exists,

    q_1023 = (1 − p_1023,  p_1023 · π),      π ∈ Δ⁴

and changes nothing else. `p_t`, hence `a`, latency and FAR, are identical by construction
(verified bitwise in `reports/stage10_verify.json`).

## 2. Retrospective change point

Evidence `e_t = clip(logit p_t, −8, 8)`, warm-up w = 96, N = 1024 − w. For a split k with
n₁ = k − w rows before and n₂ = N − n₁ after,

    S(k) = sqrt(n₁ n₂ / N) · (mean(e_k..e_1023) − mean(e_w..e_{k−1}))
    k_shift = argmax S(k)

(the standardised one-change mean-shift statistic, upward changes only). Candidates:

| name | estimate |
|---|---|
| first_alarm | a |
| shift_free | k_shift |
| shift_bounded | k_shift restricted to about k ≤ a |
| geo_shift_free | first t with G_t > 2 nm if any, else shift_free |
| geo_shift_bounded | first t with G_t > 2 nm if any, else shift_bounded |

`G_t` is the Stage 6A geometric statistic. The candidate with the smallest median
`|k − onset|` on detected selection scans is used. The onset is used only to score this
choice, never as an input.

## 3. Descriptors at k

Each levelled row z_t gives ten statistics s_j(t): log roughness (MAD), log 2–98 % range,
log 95th-percentile slope, log peak and pit curvature, apparent log tip radius, up/down
slope asymmetry, log trace–retrace residual, log short-wavelength (< 40 nm) power and log
autocorrelation length.

Baseline from the P = 256 rows before k: b_j = median, σ_j = max(1.4826·MAD, floor_j).

    early_j = clip((median s_j[k, k+48) − b_j) / σ_j, ±20)          transient response
    late_j  = clip((median s_j[last 256 rows] − b_j) / σ_j, ±20)    persistent change
    rise_j  = (early − b) / (late − b), clipped to [−1, 2]          step ≈ 1, gradual ≈ 0
                                                                    (radius, slope, peak curvature;
                                                                     0.5 if the late shift is < 2σ)
    trend_radius = 100 × slope of radius over [k, k+200) / σ_radius, clipped to ±10

Also: the unscaled radius shift; change in the fraction of rows with no radius estimate;
geometric alarm (ever fired, max G, log1p of rows with G > 2 from k, fired within ±8 rows
of k); ghost gain, the largest increase of the off-centre slope autocorrelation from the
rows before k to the 400 rows after it, and its lag in nm (double-tip signature); the
fraction of the scan after k; a 5 nm pitch flag. Non-finite entries are set to 0.

No debris-only descriptor was designed: the simulator's debris is a change of tip shape, so
debris evidence enters through the slope, curvature, asymmetry, rise and geometric entries.

## 4. Classifiers

Input x = 34 descriptors, or x plus m̄ (the detector's conditional class mix
q_t[1:5]/Σ averaged over [k, k+1024)).

* `lr_*`: standardised multinomial logistic regression, C = 1, balanced class weights.
* `hgb_*`: histogram gradient boosting, depth 3, learning rate 0.05, 200 iterations,
  minimum leaf 20, balanced class weights.

Trained on synthetic TRAIN scans that alarmed, with k from the frozen rule. Stored as JSON
and evaluated with numpy. Comparison arms: existing (q_1023 as emitted), and retrospective
only (argmax of the mix averaged over [k, k+W), W chosen on SELECTION).

## 5. Metrics

Macro-F1 = mean of the five per-class F1. Because `ĉ = 0` is fixed by the alarm, the clean
class F1 and every missed degraded scan are unaffected by this stage; improvement can only
come from re-labelling alarmed scans (false alarms on clean scans stay errors).
Intervals: 10 000 bootstrap draws of whole surfaces (synthetic) or scans (official), paired
across arms.
