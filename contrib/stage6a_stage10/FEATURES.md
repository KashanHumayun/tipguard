# Stage 1 feature definitions

Implementation: `spm/features.py`. 111 features per row. `log` is log10 unless noted.
`P_q` is the q-th percentile. All lengths are in nm.

## Notation
Row `t`, columns `i = 0..N-1` (N = 1024), pixel pitch `p` (1 or 5 nm).
`a` = trace row, `b` = retrace row, both stored left to right (same column = same position).

- Offset `o = median(a - b)`.
- Combined line `m = min(a, b + o)`: drops the parachuting tail of the descending direction.
- `z = m` minus its least-squares quadratic in `x` (removes per-row offset, drift, tilt, bow).
  `z = 0` if the line is flat (peak-to-peak <= 1e-6 nm).
- `D z`: first difference.

Everything in sections A-D uses row `t` only.

## A. Surface morphology (9)
| Name | Definition | Why |
|---|---|---|
| `rough` | `log(1.4826 MAD(z) + 1e-3)` | robust height variation |
| `range` | `log(P98(z) - P2(z) + 1e-3)` | relief including sparse features |
| `asym` | `(P98 + P2 - 2 P50) / (P98 - P2)` | dilation widens peaks and narrows pits |
| `grad_med`, `grad_p95` | `log(median or P95 of \|D z\| / p + 1e-4)` | flank slope at native pitch |
| `grad10_p95` | `log(P95 \|z[i+k] - z[i]\| / (kp) + 1e-4)`, `k = round(10/p)` | slope at one physical scale for both pitches |
| `curv_peak` | `log(P98 max(-c, 0) + 1e-5)`, `c = (z[i+1] - 2 z[i] + z[i-1]) / p^2` | sharpest convex top, bounded by about 1/R |
| `curv_pit` | as above with `max(c, 0)` | sharpest concave crease |
| `curv10_peak` | convex curvature with step `k` | less noise sensitive, comparable across pitches |

## B. Spatial frequency (7)
Hann window `w`. `S_j = g_j |rfft(z w)_j|^2 / (N sum w^2)`, `g_j = 2` except at DC and Nyquist.
Wavelength `lambda_j = N p / j`.

| Name | Definition |
|---|---|
| `band_fine` | `log(sum S_j + 1e-8)` over 2 <= lambda < 10 nm; **undefined at 5 nm/px** |
| `band_high` | same, 10-40 nm |
| `band_mid` | same, 40-160 nm |
| `band_low` | same, >= 160 nm |
| `acf_len` | `log(p l*)`, `l*` = first lag where `r(l) < 1/e` (interpolated), `r(l) = sum z_i z_{i+l} / sum z^2` |
| `acf_10nm`, `acf_40nm` | `r(10/p)`, `r(40/p)` |

Blunting acts as a morphological low-pass, so it should move energy to long wavelengths and lengthen `l*`.

## C. Trace-retrace (4)
`e = a - b - o`. `za`, `zb`: each channel detrended like `z`.

| Name | Definition |
|---|---|
| `tr_resid_mad` | `log(1.4826 median\|e\| + 1e-3)`, noise floor |
| `tr_resid_p99` | `log(P99 \|e\| + 1e-3)`, parachuting tails |
| `tr_decorr` | `log(max(1 - rho, 0) + 1e-6)`, `rho = za.zb / (\|za\| \|zb\|)` |
| `tr_lag` | `(k* + delta) p`, `k*` maximising `c(k) = sum Dza_i Dzb_{i+k} / (\|Dza\| \|Dzb\|)` over `\|k\| <= ceil(20/p)`, `delta` = parabolic refinement. Positive: retrace features at larger x. Undefined if `k*` is at the search limit or `c < 0.2` |

## D. Physical (1)
| Name | Definition |
|---|---|
| `app_log_radius` | natural log of the official baseline's apparent apex radius (`evaluation.baseline.apparent_log_radius`, unchanged): smallest spherical cap, 3-54 nm, that no longer fits under every convex feature. Undefined if every candidate fits |

## E. Temporal summaries (21 base values x 5 = 105)
For each base value `f` of sections A-D:

| Suffix | Definition | Available from row |
|---|---|---|
| `__lvl32` | median of `f` over the last 32 rows (raw level) | 7 |
| `__d8`, `__d32`, `__d96` | `clip((median_W f - R) / S, -50, 50)` over the last W rows | 95 |
| `__persist96` | `(#{z_s > 2} - #{z_s < -2}) / n_valid` over the last 96 rows, `z_s = (f_s - R) / S` | 95 |

- Reference, frozen at row 95: `R = median(f_0..f_95)`, `S = max(1.4826 MAD, floor)`.
- Floors: 0.05 (log, `asym`, `acf`, log radius), 0.1 (`tr_decorr`), 0.25 nm (`tr_lag`).
- A median needs at least 25 % of its window to be defined (2, 8 or 24 rows), else it is undefined.
- Windows are trailing and include row `t`. Before row W they hold rows `0..t`.

## Ghost evidence (4), available from row 95
`u_t = D z_t` minus its mean. For row lags `d = 0..D` and column lags `q = -D..D`, `D = ceil(45/p)`:

`C_t(d, q) = sum_i u_{t-d}(i) u_t(i+q) / sqrt(E_t E_{t-d})`, `E = sum u^2`.

`C_W` = mean of `C_s` over the last W rows (rows with `s >= d`); `C_ref` = mean over rows 0..95.
Search set `A`: `5 <= p sqrt(q^2 + d^2) <= 45` nm, with `d > 0` or `q > 0`.

| Name | Definition |
|---|---|
| `ghost_excess32`, `ghost_excess96` | `max_A (C_W - C_ref)`: newly appeared correlation |
| `ghost_peak96` | height of the highest positive 3x3 local maximum of `C_96` in `A`, 0 if none |
| `ghost_lag96` | distance (nm) of `argmax_A (C_96 - C_ref)` |

A second apex at `(du, dv)` adds a shifted copy of the surface, hence correlation at that lag.
The reference subtraction cancels the sample's own periodicity.

## Indicators and context (2)
| Name | Definition |
|---|---|
| `radius_missing32` | share of the last 32 rows with no apparent radius |
| `pitch_is_5nm` | 1 for 5 nm/px, else 0 |

## Missing values
Undefined values are NaN; nothing is imputed. Sources: warm-up (before row 7 or 95), `band_fine` at
5 nm/px, rows with no certified radius, unreliable `tr_lag`, flat lines.

## Excluded on purpose
Row index, window fill counts, scan identity, sample source and category, onset, class, tip
parameters, seeds, confounder values and observability metadata.
