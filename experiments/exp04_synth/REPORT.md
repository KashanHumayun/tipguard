# EXP-20261215-04 — Exact train truth + synthetic scans from the official digital twin

_All numbers come from the scripts in this folder. Val scans were never read; the val manifest was read only for its seed values, to guarantee disjoint synthetic seeds._

**Justification:** the official starter notebook (`starter/quickstart_challenge_3_10.ipynb`, section 1) says the simulator can be used "to generate synthetic training data".

## 1. Official train scans are exactly reproducible (`reproduce_train.py`)
Recipe, reconstructed from the code and verified:
```
S     = generate_surface(sample_category, seed=surface_seed, pixel_size_nm=pitch)    # sha256 == surface_sha256
sched = sample_tip_schedule(kind, seed=tip_seed, pixel_size_nm=pitch)                # == manifest onset + tip_params
conf  = sample_confounders(seed);  rate = sample_line_rate_hz(seed, pitch)          # == manifest confounders / line_rate_hz
scan  = simulate_scan(S, sched, pitch, seed=seed, confounders=conf, line_rate_hz=rate)
```
- **132/132 analytic train scans are bit-exact** (max |Δ| = 0.0 on trace and retrace vs the decoded `.afmr`).
- `first_observable_line` and `max_abs_D_nm` match 132/132 with the definition: first line ≥ y₀ where max_x |ideal_degraded − ideal_nominal| > 0.3 nm (noise-free).
- 18 non-analytic scans (8 SimuScan, 10 afMLevel): base images are not shipped, so there is no surface. Their tip schedules still replay from `tip_seed` (18/18).
- Simulation: 0.84 s/scan mean, 10 s max (blunting at 1 nm/px).

**Truth set** `data/processed/synth/train_truth/<scan_id>.npz` (1.0 GB):
- 132 analytic scans: `true_surface`, `tip_radius_per_line` (= max(R, plateau), the official effective radius), `ideal`, `max_abs_D_per_line`, `tip_kernel_pre`, `tip_kernel_post`.
- 18 non-analytic scans: `tip_radius_per_line` and `has_surface=False`.

→ Local **surface RMSE** and **radius RMSE** on official train scans are now possible (88 % surface coverage, 100 % radius coverage).

## 2. Synthetic sets (`generate.py`, `generate_stream.py`, `src/preprocessing/synth.py`)
| Set | Scans | Balance | Seeds | Stored | Time | Disk |
|---|---:|---|---|---|---|---|
| synthA (held-out generalisation set) | 100 | 10 per class × pitch | SeedSequence(2026121504) | trace, retrace, true_surface, R(y), ideal, max\|D\|, kernels | 1.51 s/scan (3 procs; 51 s wall) | 1.6 GB |
| synthTrain (training corpus) | see §4 | interleaved round-robin over class × pitch | SeedSequence(2026121506) | trace, retrace, max\|D\|/line, R(y); surface regenerable from `surface_seed` | see §4 | see §4 |

- Surface kinds are drawn at the train analytic frequencies. Onset and tip parameters come from the official sampler.
- Seeds are asserted disjoint from all train/val manifest seeds (and from synthA).
- synthA has 3 unobservable double tips (of 20).
- Manifests use the official label schema plus `generation_seconds`.

## 3. Sim gap (`simgap.py` → `results/metrics/exp04_simgap_ks.csv`, `results/figures/exp04_simgap.png`)
Per-scan statistics on 32 sampled lines per scan:
- **synthA vs all of train:** no significant differences (KS p ≥ 0.23 for every statistic at both pitches). Expected, since the recipe is identical.
- **The gap is the non-analytic scenes** (12 % of train): SimuScan/afMLevel DNA-type images. At 5 nm/px they have much lower relief (height range median 7.4 vs 30.8 nm; row std 0.61 vs 5.47 nm; KS p = 0.01 and 0.002), and **0 % of their lines are informative for the baseline certificate** (vs 100 % for synthA; KS p = 3e-5). At 1 nm/px the differences are smaller and not significant (n = 9).
- ⇒ Models trained on synthetic data will see no real-image scenes. Evaluate separately on the 18 non-analytic train scans (and val's 9) before trusting synthetic-trained models on the hidden test.

## 4. synthTrain (complete)
- **1000 scans**, exactly 100 per class × pitch, interleaved so any prefix is balanced. `manifest_synthTrain.json` was rewritten every 10 scans.
- Generation: 2.17 s/scan mean (median 0.55 s, max 33 s for 1 nm/px blunting), with 3 processes sharing the CPU with other agents. 725 s wall in total.
- Disk: **7.8 GB** (`data/processed/synth/synthTrain/`); 223 GB free afterwards.
- Categories: grating 185, beads 181, pores 174, circular_fibers 167, linear_fibers 159, bacteria 134. 12 unobservable double tips.

## Caveats
- Synthetic data come from the very simulator that generated the hidden test. That helps the score, but says nothing about real instruments.
- Only analytic surface kinds can be generated.
- Bit-exactness depends on NumPy's PCG64 and float behaviour; verified with NumPy 2.5.5 on macOS arm64.
