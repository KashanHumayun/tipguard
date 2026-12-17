# Stage 9 — derivation of the max-type double-tip constraint

Written before the residual was evaluated on released scans. Every statement marked **checked** was
verified numerically against the official simulator by `scripts/stage9_verify_math.py`
(`reports/stage9_math_check.json`, 26 replayable TRAIN double-tip scans, tolerance 2e-4 nm).

## 1. What the simulator does (read from `upstream/code/simulator/tips.py`, `twin.py`)

- Image formation, row by row: `I(x, y) = max_{u,v} [S(x-u, y-v) + T_y(u, v)]`. The surface is absent
  (−inf) outside the field of view. The kernel is point-sampled at the pixel pitch, apex `T(0,0) = 0`.
- Single apex (cone of half-angle 15° with tangent spherical cap of radius R): `T_R(r) = −depth_R(|r|)`,
  `depth_R(r) = R − sqrt(R² − min(r, R cos α)²) + max(r − R cos α, 0)/tan α`. For r beyond the tangent
  point, `depth_R(r) = r cot α − R(1/sin α − 1)`, so **a larger radius gives a pointwise higher kernel**:
  `T_R ≤ T_R'` for `R ≤ R'`.
- Double tip from row `y0` on (rows before `y0` use the nominal tip, there is no height offset):
  `T1(u, v) = max( T_R0(u, v), T_Rsec(u − du, v − dv) − dz )`, with `R0 = 2 nm`,
  `Rsec ~ U(2, 6) nm`, `dz ~ U(0, 3) nm`, distance `U(5, 40) nm`, uniform bearing, and
  **(du, dv) rounded to the pixel grid**, so the lag is an integer number of pixels at both pitches.
- Channels: `trace = P→(I) + f(x) + g_t(y) + noise`, `retrace = P←(I) + f(x) + g_r(y) + noise`, where
  `P→` limits the descent per pixel along the scan direction (running maximum with a ramp), `f` is
  tilt + bow in x (the same in every row), `g` collects drift, tilt/bow in y and one 1/f offset per
  line and channel (rms 0.03–0.3 nm), and the sensor noise is white (0.02–0.15 nm rms).
- **Checked:** replaying the 26 analytic TRAIN double-tip entries with these functions reproduces the
  released files bit for bit in 24 scans; the other two differ at one pixel by one float32 unit
  (≤ 6e-8 nm). The manifest fields `max_abs_D_nm` and `first_observable_line` are reproduced in 26/26.

Notation: `I0 = S ⊕ T_R0` (nominal image), `Isec = S ⊕ T_Rsec` (image the second apex alone would give),
`J` = noise-free image of a row imaged with the double tip, `d = (du, dv)`, `b = Isec − I0 ≥ 0`.

## 2. Proposition 1 — max decomposition (exact on the grid)

For every pixel `q` of a post-onset row,

    J(q) = max( I0(q), Isec(q − d) − dz ).

Proof: the maximum over `(u, v)` of a sum with a pointwise maximum splits into two maxima; substitute
`u' = u − du, v' = v − dv` in the second. The substitution is exact because `d` is on the grid.
`Isec(q − d)` is needed for `q − d` outside the field of view as well (a flank can still touch features
inside); it is finite there only through features inside the field.
**Checked:** max |error| 3.9e-6 nm over all post-onset pixels of the 26 scans.

Two consequences used below: `J ≥ I0 ≥ S` everywhere (any row), and `Isec ≥ I0` because `T_Rsec ≥ T_R0`.
`0 ≤ b ≤ (Rsec − R0)(1/sin α − 1)`, up to 11.5 nm for `Rsec = 6 nm`; the bound is attained on
flank-limited contacts at both pitches (**checked:** attained in 14 of 26 scans, never exceeded).

## 3. Proposition 2 — two-point constraint, and where the review's form is wrong

Let `q` be a post-onset pixel with `q ± d` inside the field of view.

- (A) If `q` is a **main contact** (`J(q) = I0(q)`) and the row of `q + d` is post-onset:
  `J(q + d) ≥ Isec(q) − dz ≥ I0(q) − dz = J(q) − dz`. Exact for every `Rsec ≥ R0`.
- (B) If `q` is a **ghost contact** (`J(q) = Isec(q − d) − dz`): `J(q − d) ≥ I0(q − d) = J(q) + dz − b(q − d)`.

So the review's residual `ρ(q) = max(0, min(J(q) − J(q+d) − dz, J(q) − J(q−d) + dz))` satisfies
`ρ(q) = 0` at main contacts and only `ρ(q) ≤ b(q − d)` at ghost contacts.

**Correction 1.** "ρ ≡ 0 under the double tip" holds for all pixels only when `Rsec = R0`. The earlier
remark that the constraint is exact at 5 nm/px because the cap is below one pixel was wrong: `b` does
not vanish with coarse sampling (it is a height offset on the cone flank).
**Checked (noise-free):** the all-pixel form has post-onset violations in 17 of 26 scans, largest ρ
8.99 nm; in 6 of the 23 scans with any pre-onset violations the post/pre rate ratio is already ≥ 0.2
without any noise (0.38, 0.39, 0.73, 0.93, 1.6, 2.8).

## 4. Proposition 3 — exactness at local maxima, and its limit

If `q` is a 2-D local maximum of `J` (≥ its eight neighbours) and `q` and its neighbours are imaged
with the double tip, then either (A) holds or `J(q − d) ≥ J(q) + dz` exactly.

Proof: in a dilation by a kernel that strictly decreases with distance, a pixel whose contact point is
not under the apex has a neighbour closer to the contact point with a strictly larger image value, so
every local maximum is an apex contact. For a ghost contact this gives `Isec(q − d) = S(q − d)`, hence
`b(q − d) = 0`.

**Correction 2.** The neighbours must be post-onset rows: a pixel of the first double-tip row can top
its pre-onset neighbours without being an apex contact (found in scan 097; one violation of 1.28 nm).
The maxima form therefore starts at row `y0 + 1`. **Checked:** with that, zero violations in 26 scans.

**Correction 3.** The review claimed the test "has power wherever a ghost would be visible". That is a
property of the all-pixel form only. Terraces and pores have no maxima, and a bead or a bacterium has
one. On the six bead and bacteria scans the noise-free pre-onset violations at maxima number 0, 3 and 8
at 1 nm/px and 235–502 at 5 nm/px, against 1,611–6,911 and 14,752–28,146 for the all-pixel form. The
maxima form is exact but nearly blind on those samples.

## 5. Proposition 4 — a sound all-pixel form (revised statistic)

For a ghost contact, `J(q) + dz = Isec(q − d) = max_s [S(s) + T_Rsec(q − d − s)]`, and `S(s) ≤ J(s)` for
every `s`, in any row. Hence, with `Rsec ≤ Rmax = 6 nm`,

    J(q) + dz ≤ (J ⊕ T_Rsec)(q − d) ≤ (J ⊕ T_6)(q − d).

This is exact on the pixel grid (it uses the sampled kernels themselves, not the continuous identity
`T_R = T_R0 ⊕ T_(R−R0)`, which fails at 5 nm/px). Revised residual, for any image `X` and source bound
`D = X ⊕ T_6`:

    A(q) = X(q) − X(q + d),      B(q) = X(q) − D(q − d),
    ρ(q; d, dz) = max(0, min(A(q) − dz, B(q) + dz)).

`ρ = 0` at every post-onset pixel for **every** double tip of the simulator family, whatever `Rsec`.
The dilation must reach as far as `T_6 ≥ −relief`; a truncated kernel is not sound.
**Checked:** zero post-onset violations in 26/26 scans (largest ρ 2.8e-6 nm), with `D = X ⊕ T_6` and with
the oracle `D = X ⊕ T_Rsec`. Cost in power: pre-onset violations fall by < 3 % in 19 of the 23 informative
scans, by 3.5–10 % in three, and by 73 % in one (scan 103, bacteria, 1 nm/px, |d| = 13 nm).

Row windows: (A) needs the row of `q + d` to be post-onset; (B) holds for any source row. Post window:
rows `≥ y0 + max(0, −dv)`.

## 6. Proposition 5 — feedback tails, background, noise

- `P→` is a row-wise dilation by a one-sided ramp, and dilations commute. With the line rate constant in
  a scan, `trace_noise-free = S→ ⊕ T_y` with `S→` the row-wise parachuted **surface**; likewise the retrace.
  Each channel is therefore itself a double-tip image of some surface, and Propositions 1–4 hold for each
  channel separately. A pixel-wise minimum of two dilations is not a dilation, so `min(trace, retrace)`
  has no such guarantee. **Checked:** zero post-onset violations on the noise-free trace and retrace
  (26/26). The minimum also gave zero in these 26 scans (tails overlap on ≤ 0.02 % of pixels), so the
  objection is one of principle here, not an observed failure.
- `f(x)` and `g(y)` are not dilations and must be removed. Uncorrected, `f` contributes up to 0.6 nm
  over 40 px at 1 nm/px and `g` up to about 1 nm over 40 rows. With `stage9_common.level` (x background
  from modal slopes of rows 0–99, row offsets by substrate tracking) the remaining error over the
  largest lag is ≤ 0.13 nm in rows and ≤ 0.05 nm in columns on the 26 scans (both channels; exact
  maxima in `reports/stage9_results.json`, `train.level_error_nm`).
  A first version that aligned rows by the modal difference of all pixels was biased by up to 4 nm on
  beads, pores and bacteria at 1 nm/px and was replaced before any residual was computed.
- Noise enters `A` and `B` as a difference of two pixels (std √2 σ; the dilation in `B` adds a
  positive bias, which only removes violations). Ghost pixels sit exactly on the boundary `B + dz = 0`,
  so a margin is necessary: `ε = 4√2 σ̂ + 0.1 nm`, σ̂ from trace − retrace (within 0.002 nm of the true
  sensor noise on 26 of the 30 scans; overestimated by 0.003–0.03 nm on four gratings, where feedback
  tails cover up to 15 % of the pixels).

## 7. Predictions fixed before the experiment

1. **True lag.** With the sound form the post-onset violation rate at the true `(d, dz)` is zero up to
   noise leaking over `ε`, for any second-apex radius. With the naive form it is not.
2. **Control lags do not stay fixed.** A ghost is an additional feature. At a lag other than `±d` the
   ghost violates the constraint like any other feature, so control-lag rates should **rise** by a
   factor between 1 (ghost merged into a broad feature) and about 2 (well-separated copies).
   Criterion 2 of the review ("within 30 % of the reference") assumed invariance and is expected to
   fail for this reason. The property that matters for specificity is that control lags do not fall
   while the true lag collapses; that is `C2_revised` in `configs/stage9_protocol.json`.
3. **Lag −d.** At `dz = 0` the residual is symmetric in `d → −d`. The lag `−d` is therefore not a
   control and is excluded, with bearings within 30° of `±d`.
4. **Uninformative lags.** Where the pre-onset image already satisfies the constraint (lag along a
   terrace or a fibre, or `|d|` small against the feature size) there are no pre-onset violations and
   no evidence can be collected. A double tip can still be officially observable there through `b`
   alone (scan 065: grating, `du = 0`, max |D| 6.75 nm, all of it from the blunter second apex).
   Such scans fail criterion 1 by construction and are reported as a separate mechanism.
5. **Periodic samples.** A lattice vector inside the lag range satisfies the constraint without any
   double tip. A sample that turns periodic during the scan is the one sample change expected to
   produce lag-specific evidence with a healthy tip.

## 8. Observability, defined without the residual

`D = J − I0` on post-onset rows (official definition; observable when `max D > 0.3 nm`). With the clean
image, `D = D_ghost + D_blunt`, `D_ghost = max(I0, I0(· − d) − dz) − I0` (what a second apex of the same
shape would add) and `D_blunt ≥ 0` (the extra height from `Rsec > R0`). The residual can only use
`D_ghost`: its pre-onset violations are the pixels `q` with `I0(q) − I0(q + d) > dz` that are not
themselves below `I0(q − d) − dz`, which are the sources of the ghost-visible pixels.
