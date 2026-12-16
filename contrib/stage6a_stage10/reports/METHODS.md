# Baseline learned detector (Stage 5B)

Needed to reproduce the standalone detector; not proposed for TipGuard. The geometric rule and
typing model are in the [README](../README.md) and [stage10_formulation.md](stage10_formulation.md).
Feature definitions: [FEATURES.md](../FEATURES.md).

## Causal features

Per row: remove the trace-retrace median offset, take the pointwise minimum of the channels,
remove a quadratic in x. Compute 21 base values (morphology, spatial spectrum, trace-retrace,
official apparent radius), five temporal summaries of each (32-row level; 8, 32 and 96-row
change against rows 0..95; persistence), four ghost-correlation values and two indicators.
Exact definitions are in [FEATURES.md](../FEATURES.md).

```
for each row t:
    base[t]   = 21 values from row t only
    if t == 95: R, S = median and floored 1.4826*MAD of base[0..95]   (frozen)
    x[t]      = [temporal summaries over trailing windows, ghost(t), indicators]
```

## GBDT detectors

`q_t = softmax(F0 + 0.05 Σ_m f_m(x_t))` over five classes, `p_deg = 1 - q_t[0]`, rows 0..95
return clean. Histogram gradient boosting: 150 iterations, depth 3, 8 leaves, at least 500 rows
per leaf, L2 = 1. Row labels are the class from onset, else 0. Weights balance scans (clean part
mass `min(rows,256)/256`, damaged part mass 1, rows later than 256 after onset down-weighted) and
classes (clean 0.5, each damage class 0.125). **GBDT A** uses all 111 features; **change-only**
drops the 21 absolute levels and two other columns (88 remain). Trees are stored as `.npz` and
evaluated in numpy.

## CUSUM detector

Seven channels (radius, roughness, coarse convex curvature, 10-40 nm power, correlation length,
trace-retrace decorrelation, ghost excess) in five families. With reference rows 0..95:

```
z_j = asinh((x_j - R_j) / max(1.4826 MAD_j, sigma_j(pitch)))
g+  = max(0, g+ + z - 1);   g- = max(0, g- - z - 1)
e_j = max(g+, g-)  (radius and ghost: g+ only),  divided by its clean 95th percentile
s_t = mean of the two largest family means;   p_deg = s_t / (1 + s_t)
```

## Fusion with Bayesian-optimised weights

```
u_m(t) = clip(logit p_m(t) - logit τ_m, -4, 4)          m in {GBDT A, change-only, CUSUM}
x(t)   = Σ w_m u_m(t)
S(96)  = x(96);  S(t) = a x(t) + (1-a) S(t-1),  a = 1 - 2^(-1/h)
p_deg  = 1 / (1 + exp(-S)),  0 before row 96
```

`w = (0.150, 0.472, 0.379)`, `h = 31.9` rows, `τ_m = (0.9028, 0.8605, 0.7864)`
(`configs/stage5b_policy.json`). Gaussian-process BO, 32 evaluations (3 anchors, 8 Sobol, 21
expected improvement), minimising out-of-fold penalised latency with τ re-derived per candidate.
Class probabilities are the weighted mixture of the members' conditional damage distributions.
`p_deg` is a monotone score, not a calibrated probability.
