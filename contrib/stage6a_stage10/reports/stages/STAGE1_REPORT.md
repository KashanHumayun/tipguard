# Stage 1 report: data splitting and causal feature extraction

Date: 2026-12-14. No classifier, statistical detector, Bayesian inference or comparative experiment
was built. CPU only, 4 workers, 1 BLAS thread per process.

## 0. Summary
- Split: **fit 100 / dev 25 / cal 25**, class-balanced, no related sources across splits.
- **111 causal features** per row, cached for all 150 training scans. **20/20 tests pass.**
- On fitting scans, blunting, fracture and debris move several features. **Double tip barely does.**
- Items needing your decision are in section 7.

| Deliverable | Path |
|---|---|
| Split configuration | `configs/splits.json` |
| Row labels | `cache/labels/train_labels.npz` |
| Feature module / definitions | `spm/features.py` / `FEATURES.md` |
| Feature cache and index | `cache/features/train/*.npz`, `cache/features/index.json` |
| Tests and log | `tests/test_stage1.py`, `logs/stage1_tests.log` |
| Figures | `reports/figures/feature_evolution.png`, `shift_by_class.png` |
| Numbers behind this report | `reports/stage1_exploration.json`, `reports/stage1_checks.json` |

## 1. Splits (seed 20261214)

| | Fit | Dev | Cal |
|---|---|---|---|
| Scans | 100 | 25 | 25 |
| Per class (5 classes) | 20 | 5 | 5 |
| 1 nm / 5 nm | 50 / 50 | 13 / 12 | 12 / 13 |
| Clean scans, 1 nm / 5 nm | 10 / 10 | 3 / 2 | 2 / 3 |
| analytic / afMLevel / SimuScan | 84 / 10 / 6 | 23 / 0 / 2 | 25 / 0 / 0 |
| Onset range (median) | 132-921 (537.5) | 108-840 (419.5) | 127-921 (671.5) |
| Degraded, never observable | 4 | 0 | 0 |

| Category | Fit | Dev | Cal |
|---|---|---|---|
| grating / beads / pores | 16 / 14 / 14 | 6 / 2 / 4 | 2 / 8 / 6 |
| circular / linear fibers | 16 / 12 | 3 / 3 | 3 / 5 |
| bacteria | 14 | 5 | 1 |
| DNA_supercoiling / dna / geometric / mixed | 10 / 2 / 2 / 0 | 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 |

**Grouping.** All 10 afMLevel training scans come from one study and form one group. SimuScan images
with the same category and variant index at 1 and 5 nm form a group. Each analytic surface is its own
group. Multi-scan groups are placed first; the rest are filled by class x pitch stratum with
category-spread systematic sampling.

**Provenance checks** (all zero): groups spanning splits; surface hashes, surface, scan and tip seeds,
raw-source hashes, afMLevel IDs or SimuScan image hashes shared between internal splits or between
train and val. afMLevel pairwise image correlation has median 0.08 and maximum 0.20, against 0.04 and
0.13 for unrelated analytic scans: slightly higher, with no sign of a repeated field of view
(rotation and scale changes were not tested).

**Validation set.** Its 50 scans were not opened in this stage; only manifest IDs, hashes and seeds were
read for the leakage check. It is in no split and no feature cache. (Stage 0 ran the baseline on it.)

**Labels.** `label = class` from `onset_line` on, else 0; binary = `label > 0`.
**Gradual-blunting convention, verified** by rebuilding all 120 degraded schedules with the simulator:
blunting first changes the tip at `y0 + 1` (row `y0` still has R0, 30/30); the other three classes
change at `y0` (90/90). Labels follow the official `y0`; `tip_changed` records the physical onset.
Blunting becomes observable a median of 7 rows after onset (range 1-141).

## 2. Features
| Group | Base values | Scientific motivation |
|---|---|---|
| A. Morphology | 9 | a blunter or extra apex dilates the surface: wider tops, gentler slopes, lower convex curvature |
| B. Spectrum and autocorrelation | 7 | dilation suppresses short wavelengths and lengthens correlation |
| C. Trace-retrace | 4 | separates feedback and noise effects from tip geometry |
| D. Apparent radius (official code) | 1 | direct geometric bound on the apex |
| E. Temporal summaries of A-D | 21 x 5 | persistence and change against the scan's own start |
| Ghost autocorrelation | 4 | a second apex repeats the surface at a fixed 2-D lag |
| Indicators | 2 | missing radius; pitch |

**Dimensionality: 111** = 105 temporal + 4 ghost + 2 indicators. Definitions are in `FEATURES.md`.

Pitch handling: lags, steps and bands are set in nm. Temporal windows are in rows, so they span five
times more distance at 5 nm/px.

## 3. Causality and consistency

| Test | Result |
|---|---|
| Prefix consistency (cuts 1, 9, 95, 96, 97, 200; both pitches) | bit-identical |
| Future-tail perturbation (decoy and noise tails; cuts 40, 94, 95, 210) | bit-identical up to the cut |
| Negative control: whole-image normalisation | detected |
| Stationary input gives stationary output (no row-position term) | pass |
| Cache vs fresh row-by-row run (10 scans, every class x pitch, 1024 rows) | bit-identical |
| Two interleaved extractors share no state | pass |
| Zero, constant, 1e5 offset, spike, noise, ramp, 1e4 amplitude rows | no inf, no warnings |
| NaN/inf or wrong-length rows | rejected with `ValueError` |
| Per-row offsets (drift, line noise) | features unchanged within 1e-3 |
| Band energy, lag sign and units, radius equals official code, synthetic ghost at both pitches | pass |
| Split membership, grouping (4 seeds), label onsets | pass |

20 tests, all pass, 148 s. By construction, the cache is extracted through the prediction-gated reader,
so row `t+1` is still encrypted while row `t` is processed. "Causal" is per row: row `t` uses its
whole trace and retrace, which are both available at the end of that line.

## 4. Runtime and data checks
| | |
|---|---|
| 150 scans, 4 workers | 229 s wall (load average about 20 from other processes) |
| Per scan, 1 nm / 5 nm | 4.0 s / 8.0 s (about 4 / 8 ms per row) |
| Cache size | 41 MB |
| Infinite values / constant features (fit) | 0 / 0 |
| Change values at the +-50 clip (fit) | 0.2 % (at most 1.7 % for any feature) |
| Feature pairs with \|r\| > 0.95 (fit) | 15, mostly `d8` with `d32` |

Missing rates on fitting rows >= 95:

| Base value | 1 nm | 5 nm |
|---|---|---|
| `band_fine` | 0 % | 100 % (below resolution) |
| `app_log_radius` | 30 % | 25 % |
| `tr_lag` | 28 % | 2 % |
| all others | 0 % | 0 % |

The radius is missing mostly on smooth or sparse scenes: bacteria 77 %, dna 65 %, DNA_supercoiling 58 %,
against grating 2 % and linear fibers 9 %.

## 5. Behaviour before and after onset (fitting scans only)
Shift = post-onset median (rows y0+96 to y0+352) minus pre-onset median, in reference units. The
percentage is the share of scans beyond the 90th percentile of clean pseudo-shifts at that pitch (clean
is 10 % by construction). Each cell has only 6-10 scans: these are descriptions, not detection rates.

| Class | 1 nm/px | 5 nm/px |
|---|---|---|
| Gradual blunting | radius +6.0 (56 %); 10-40 nm energy -2.9 (60 %); 10 nm peak curvature -2.4 (60 %); `acf_10nm` +2.6 (60 %) | radius +6.6 (100 %); trace-retrace decorrelation -2.3 (89 %); correlation length +1.3 (89 %) |
| Abrupt fracture | weak: roughness -0.6 (67 %); radius +1.3 (38 %) | radius +4.7 (100 %); correlation length +2.9 (78 %); decorrelation -3.0 (78 %) |
| Debris | roughness -2.3 (90 %); 10 nm peak curvature -3.5 (70 %) | radius +5.3 (100 %); `band_high` -1.4 (90 %); roughness +0.5 (90 %) |
| Double tip | weak: roughness +0.3 (50 %), nothing higher | small shifts: roughness +0.3 (78 %); radius +1.2 (67 %) |

- **Shape in time** (figure 1): blunting ramps over about 100 rows; fracture and debris step within a
  few tens of rows in apparent radius, most clearly at 5 nm. Clean curves stay near zero.
- **Sign can depend on pitch or scene.** Debris lowers roughness at 1 nm and raises it at 5 nm.
  Methods should not assume one direction of change.
- **Trace-retrace:** correlation changes help at 5 nm. Residual spread and lag hardly move.
- **Ghost excess is not specific to double tips.** `ghost_excess96` rises for all four degraded
  classes. Treat it as a general change statistic.
- **Ghost localisation mostly fails.** Even averaged over all post-onset rows, the largest excess lies
  within 2 px of the true offset in only 3 of 20 fitting double-tip scans (true lag in the top 2 % of
  lags in 4). It does work on the synthetic test. Likely causes are low-relief surfaces, apex depth up
  to 3 nm and max-type (not additive) ghosting; these were not tested separately.

Figure 1 clips the widest interquartile bands and leaves gaps where fewer than 4 scans have a value.

## 6. Implementation decisions
- Combined line `min(trace, retrace + offset)` and per-row quadratic detrending, as in the baseline's
  channel combination; no whole-image step anywhere.
- Change features exist only from row 95, after the reference is frozen. **Exclude rows < 95 from any
  fitting**: their NaN pattern marks row position. All training onsets are >= 108, and the specified
  minimum is 103, so the reference rows are clean under the challenge protocol.
- Labels are stored apart from features; extraction reads only the label-free gated manifest.
- Three changes were made after looking at fitting data, followed by re-extraction and a full retest:
  1. Reference-scale floors raised from 0.02 to 0.05 (0.1 for decorrelation): clipping of 32-row changes
     fell from 2.3 % to 0.4 % in the floor comparison.
  2. `ghost_lag96` now uses the largest excess over the reference, not the highest absolute peak.
  3. A `radius_floor32` indicator was dropped because it was always zero.

## 7. Limitations and questions for review
1. **Calibration cannot certify 5 % FAR.** Cal has 5 clean scans, so the steps are 20 %, and 0/5 false
   alarms still allows a true rate up to 45 % (one-sided 95 %). Option: calibrate on out-of-fold
   predictions over all 30 clean training scans. **Your decision; the split is unchanged.**
2. **Dev and cal contain no real-AFM (afMLevel) surfaces**, because the study is grouped and placed in
   fit. Splitting it by image would cover all splits at some leakage risk. **Keep study grouping?**
3. Surfaces are mostly analytic (88 % of training scans), so transfer to real surfaces is weakly tested.
4. Double-tip evidence is weak; new features or a different evidence model may be needed.
5. Onset positions differ between splits by chance (median 420 in dev, 672 in cal), which matters for
   missed-detection penalties of `1024 - y0`.
6. The chance of being degraded rises with row number in this data. Features carry no row index, but a
   sequential model could learn that prior; check it.
7. Temporal features are correlated across rows and columns; the effective sample is near the number of
   scans, not rows.
8. The reference cannot detect damage already present in the first 96 rows.
9. Per-row cost is dominated by the official radius routine, especially at 5 nm/px.

## 8. Reproduction
```sh
cd $ROOT
. ./env.sh
export MPLCONFIGDIR=$P/.home/mpl
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python   # environment from Stage 0
run() { taskset -c 0-3 nice "$PY" "$@"; }

run scripts/stage1_splits.py  > logs/stage1_splits.log      # splits, labels, provenance
run scripts/stage1_extract.py > logs/stage1_extract.log     # feature cache, about 4 min
run -m unittest discover -v -s tests > logs/stage1_tests.log 2>&1   # about 2.5 min
run scripts/stage1_explore.py > logs/stage1_explore.log     # fit-only analysis and figures
run scripts/stage1_checks.py  > logs/stage1_checks.log      # ghost, clipping, missingness
```
Feature configuration hash: `c145ccdc81a79d4c28028892b0b137a89b0ba1bc3ef97d0b0a385dcbd55f3145`
(configuration, `spm/features.py`, the official `baseline.py`, numpy 2.5.5). Editing any of these
makes the cache test fail until features are re-extracted. The official files under `upstream/` are
unchanged.
