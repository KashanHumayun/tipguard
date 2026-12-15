# EXP02 — Hard cases: invisible double tips and ghost-feature detectability (train only)

_2026-12-15. Train split only; val and hidden data were not read. All numbers were produced by the scripts in this folder._

## A. Verification of the "invisible double tips" (exact, not inferred)

**Method** (`verify_observability.py`):
1. Analytic base surfaces were regenerated with `simulator.surfaces.generate_surface(category, seed=surface_seed, pixel_size_nm)`. **All 26 analytic class-3 train surfaces match the manifest `surface_sha256` bit for bit.**
2. D = dilate(S, degraded schedule) − dilate(S, nominal) was computed noise-free with the official `tip_schedule` / `dilate_rows`.

**Result** (`results/metrics/exp02_observability_cls3.json`):
- Our `max|D|` matches the manifest `max_abs_D_nm` for **26/26** scans (|Δ| < 1e-3 nm).
- The first row with max|D| > 0.3 nm equals the manifest `first_observable_line` for **26/26** scans.

**Verified definitions:** `first_observable_line` = first row whose noise-free |I_degraded − I_nominal| exceeds 0.3 nm (−1 if never); `max_abs_D_nm` = the maximum of that difference. The generator script that writes these fields is **not shipped**; the definition was established by reproduction.

**The 4 invisible train scans, and why:**

| Scan | Scene | Δu, Δv, Δz (nm) | Scene relief | max\|D\| | Reason |
|---|---|---|---|---|---|
| 052 | grating, 1 nm/px | 0, 21, 2.53 | 23.8 nm | 0.000 | The grating is invariant along y (simulator docstring: "terraces along x"), and the lobe is offset only along y (Δu = 0), so the effective 1-D tip is unchanged |
| 102 | circular fibers, 1 nm/px | 26, 27, 2.97 | 2.9 nm | 0.000 | Recess Δz > relief: the second apex never touches anything |
| 061 | circular fibers, 1 nm/px | 20, 6, 2.65 | 2.9 nm | 0.199 | Δz ≈ relief: the ghost exists but stays below the 0.3 nm threshold |
| 003 | SimuScan DNA, 5 nm/px | 5, −5, 2.70 | assumed 2.0 nm (manifest) | 0.0 (manifest) | Δz > assumed relief. **Inferred**: a SimuScan base cannot be re-simulated (PNG not shipped) |

Contrast: scan 065 (grating, Δu = 0) **is** visible (6.75 nm) because its second apex is wider (R = 5.4 nm at 5 nm/px), so its flank rises above the main cone. That is physically consistent.

## B. Ghost features (causal) — mostly negative

`src/features/ghost_features.py`, tests in `tests/test_ghost_features.py` (2 causality tests pass; 4 geometry tests marked `xfail` as a documented negative):

1. `GhostCorrelationTracker`: derivative cross-correlation between the current line and past lines, C(m, k), z-scored against lines 0–102, EWMA over 16 lines.
2. `PeakDropTipTracker`: online 2-D Villarrubia bound from line maxima, I(x₀+k, y₀+v) − I(x₀, y₀) ≥ T(k, v). Per-cell median drop, z-scored the same way.
3. `EnvelopeAsymmetryTracker`: asymmetry of the recent envelope. It failed a synthetic probe and was not run on data.

**Single-feature detector evaluation** (train, 150 scans; τ = official `calibrate_threshold` on the 30 train clean scans, so **in-sample, screening only**; `results/metrics/exp02_tracker_eval.json`, `exp02_tracker_per_scan.csv`):

| Score | Valid/Prem./Missed, all 120 | Mean latency | Class 3 V/P/M | Class 4 V/P/M | Line AUROC, class 3 / class 4 vs clean |
|---|---|---:|---|---|---|
| corr_s_pos | 25/9/86 | 383 | 6/1/23 | 9/1/20 | 0.65 / 0.79 |
| corr_s_max | 21/7/92 | 403 | 5/1/24 | 7/2/21 | 0.66 / 0.76 |
| pd_s_pos | 17/2/101 | 424 | 3/0/27 | 7/0/23 | 0.56 / 0.60 |
| pd_s_max / s_top10 | 0/0/120 | 489 | — | — | saturated |
| *Official baseline (exp00 τ)* | 49/12/59 | 324 | **0/3/27** | 17/2/11 | — |

- **What limits τ:** a few clean 1 nm/px **bacteria and beads** scenes (027 top for every score; 075, 069, 116). Large, sparse features enter and leave the view, which violates the stationarity assumed by a 103-line reference. Premature triggers are likewise concentrated in pores and bacteria.
- **Complementarity:** corr_s_pos gives **6 valid double-tip detections the baseline misses completely** (004, 020, 065, 082, 100, 112: 5 gratings + 1 bacteria), plus 3 debris scans (union with the baseline: 20/30). It adds nothing for blunting.
- **Online offset estimation failed:** the final argmax cell matches the true (Δv, Δu) in 1/30 (peak-drop) and 2/30 (correlation) scans.

**Physics lesson** (`results/figures/exp02_double_tip_examples.png`): a double tip mostly does **not** produce a separate copy of a feature.
- Pores: the lobe **fills** the depression.
- Beads: it **broadens** the bead to one side.
- Thin fibers only: it gives a classic displaced copy (031).

Copy-detection features therefore only work on thin or periodic scenes (fibers, gratings).

## B2. Shared-harness CV results (identical protocol to all methods; `cv_ghost.py`)

Untrained scores, p = 1 − exp(−max(s, 0)/5) (monotone). Train 5-fold CV, τ per fold from the training-fold clean scans. See `docs/leaderboard.md` and `results/metrics/leaderboard/exp02_*.json`.

| Method | FA | V/P/M of 120 | Mean / median latency | Valid-only median | Double tip V/P/M (mean) | Debris V/P/M (mean) | Δ mean vs baseline [95 % CI] | ms/line (1 / 5 nm) |
|---|---|---|---|---|---|---|---|---|
| official_baseline | 2/30 | 50/13/57 | 321 / 232 | 85.5 | **0/3/27** (504) | 18/2/10 (248) | ref | 3.0 |
| exp02_ghost_corr_pos | 2/30 | 25/12/83 | 389 / 358 | **4.0** | **6/1/23** (418) | 10/1/19 (354) | +67.6 [+21, +112] | 0.61 / 0.20 |
| exp02_ghost_corr_max | 2/30 | 22/8/90 | 399 / 365 | 5.5 | 5/1/24 (431) | 7/2/21 (391) | +77.9 [+34, +119] | 0.61 / 0.20 |
| exp02_peakdrop_tipbound_pos | 2/30 | 17/2/101 | 424 / 384 | 24.0 | 3/0/27 (457) | 7/0/23 (392) | +102.7 [+60, +145] | 9.0 / 1.9 |

**Verdict:** as universal detectors these are significantly worse than the baseline (CIs exclude 0). As a **specialised double-tip/debris detector**, `exp02_ghost_corr_pos` is valuable:
- It is the only method so far with valid double-tip detections (6 vs 0).
- It is near-instant when it fires (valid-only median 4 lines).
- It is cheap (≤ 0.6 ms/line).
- It catches 3 debris scans the baseline misses.

Per-line p_deg for all 150 train scans is in `data/processed/exp02/pdeg_<method>.npz` (keys = scan_id) for the ensemble study.

## C. Figures
- `results/figures/exp02_invisible_double_tips.png`: the 4 invisible scans with the reasons.
- `results/figures/exp02_double_tip_examples.png`, `exp02_debris_examples.png`: measured image, regenerated true S, exact D map.
- `results/figures/exp02_tracker_trajectories.png`: score trajectories for clean, class-3 and class-4 scans, with onsets and τ.

## D. Caveats
- τ is in-sample on train; all detection numbers are optimistic screening values.
- One configuration per tracker (EWMA 16, max offset 65 nm, ≤ 8 peaks per line); no tuning was done.
- Runtime ≈ 9 s per 1 nm/px scan for both trackers together (pure NumPy), roughly 2× the baseline.

## E. Recommendation
1. Don't build the detector on hand-designed ghost features alone. Keep `corr_s_pos` only as a **complementary input** for double tips and debris (fusion with radius features or a learned per-line model).
2. **Exploit exact regeneration.** True S, the exact R(y) and the exact D maps are available for all 132 analytic train scans. That enables (a) local surface/radius RMSE scoring, (b) learning detectors on exact per-line labels, and (c) generating many more training scans with the official twin over these scene kinds. This is the most valuable finding here.
3. Fix the clean-scene false alarms (bacteria and beads at 1 nm/px) before anything else, since they set τ. Candidates: normalising by the current peak count or feature density, and slowly adapting references.
