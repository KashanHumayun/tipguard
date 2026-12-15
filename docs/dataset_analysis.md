# Dataset and Emulator Analysis — Challenge 3.10

_Verified 2026-12-15 against the official package. All counts below were computed by us from the manifests or decoded scans; nothing is copied from secondary sources unless marked._

## 1. Provenance and integrity

| Item | Value |
|---|---|
| Source | `https://auburn.box.com/shared/static/zx0ykai4grtyyp7w9atx21nwoxdhcuyn.zip` (from the Miro challenge card) |
| Size | 1,682,038,263 bytes (1.68 GB), 246 entries, 1.683 GB uncompressed |
| SHA-256 | `962f873abf9696b8af63c8aa5ceef7ff21cec3f2430fc8281c564f350a977fd8` — **matches** the published value |
| Archive safety | No absolute paths, no `..` components, no symlinks |
| Local copy | `data/raw/tip_degradation_dataset.zip` (original) and `data/raw/tip_degradation_dataset/` (extracted, **read-only**; only the root dir is writable so the official setup can create `.afm-runtime/`) |
| Branch | **Gated-only participant branch**: `.afmr` row containers + label manifests. The ground-truth `.npz` arrays (`true_surface`, `tip_radius_per_line`, tip kernels) are **not** included. The blind-test branch is a separate, not-yet-obtained package. |
| Licence of real base images | `Heath-AFM-Lab/afMLevel-data`, CC-BY-4.0. Per-scan attribution is in `data/*/attribution.json` and `source_details`, and must be cited if we show these images. |

## 2. Layout

```
tip_degradation_dataset/
├── CHALLENGE.md, NOTATION.md, README.md     # canonical docs (Frozen v1.0)
├── setup_env.sh / setup_env.cmd             # micromamba + CPython 3.12.16 + hash-locked wheels
├── requirements.txt, runtime-locks/         # pinned environments per platform
├── starter/quickstart_challenge_3_10.ipynb  # twin demo, gated streaming, CLI smoke test
├── code/simulator/{surfaces,tips,twin}.py   # digital twin
├── code/evaluation/                         # harness, gated reader, scorer, baseline
├── code/tests/                              # 94 unit tests
├── data/gated/{train,val}/                  # 150 + 50 .afmr containers + public manifest.json
├── data/release/{train,val}/manifest_*.json # LABELS (no .npz truth arrays in this branch)
└── workstreams/                             # spec, physics notes, evaluation note, baseline scores
```

## 3. File formats

### `.afmr` (AFMROW01) row container — `code/evaluation/row_container.py`
- Header `>8sBII16s` (magic, hidden-flag, Ny, Nx, nonce), followed by Ny AES-GCM records of `2 × Nx` little-endian float32 (trace row, retrace row).
- Each row key is chained from the previous record, so rows can only be decrypted in order. The reader refuses to release row y+1 until a prediction for row y is submitted.
- **Practice containers (train/val) use a public, intentionally recoverable key.** We can stream them fully for offline development by submitting dummy predictions. Hidden containers use a secret organizer key.
- Every file is 8,405,025 bytes = 33-byte header + 1024 × (8·1024 + 16).

### Label manifests (`data/release/*/manifest_*.json`)
Fields: `scan_id, file, sha256, split, pixel_size_nm, fov_nm, sample_source, sample_category, source_details, nominal_R0_nm, nominal_alpha_deg, degradation_class, onset_line, detach_line, tip_params, seed, surface_seed, tip_seed, surface_sha256, confounders{drift, tilt, bow, line_noise, sensor_noise, parachute}, line_rate_hz, first_observable_line, last_feature_line, observable_threshold_nm, max_abs_D_nm, plateau_radius_nm, resample_count, scan_angle_deg`.

`tip_params` by class (examples):
- 1 blunting: `{max_radius_nm, rate_nm_per_line}`. **R(y) can be regenerated exactly**: R(y) = min(R₀ + β(y − y₀), R_max).
- 2 fracture: `{radius_nm, plateau_radius_nm}`. R_eff = max(R₁, r_plat) from y₀.
- 3 double tip: `{offset_nm: [Δu, Δv, Δz], radius_nm}`.
- 4 debris: `{debris_shape_id}` (one of 10 catalog shapes).

→ **We can compute the radius RMSE locally** for classes 1–2 from `tip_params` (to be validated against `simulator.tips.tip_schedule`). The **surface RMSE cannot be computed locally** for the official scans without `true_surface`. Analytic base surfaces could in principle be regenerated from `surface_seed`, but this is unverified.

### Gated manifest (`data/gated/*/manifest.json`) — what the detector sees
`scan_id, file, sha256, pixel_size_nm, fov_nm, nominal_R0_nm, nominal_alpha_deg, sample_source, sample_category, n_lines, n_columns, scan_angle_deg`.

## 4. Composition (computed)

| | clean | blunting | fracture | double tip | debris |
|---|---:|---:|---:|---:|---:|
| train | 30 | 30 | 30 | 30 | 30 |
| val | 10 | 10 | 10 | 10 | 10 |

Each class is 50/50 at 1 nm/px and 5 nm/px in both splits. All scans have `scan_angle_deg = 0`.

**Base-surface sources:** train has 132 analytic, 8 SimuScan and 10 afMLevel (real AFM); val has 41 analytic, 6 SimuScan and 3 afMLevel.

**Categories** (train / val): grating 24/8, beads 24/6, pores 24/6, circular_fibers 22/8, bacteria 20/8, linear_fibers 20/7, DNA_supercoiling 10/0, **kinetoplast_DNA 0/3**, dna 2/2, geometric 2/2, mixed 2/0.
→ Real-image categories differ between train and val (and presumably test). Expect a **scene-type shift**.

## 5. Onset and observability labels (computed)

- Onset y₀ ∈ [108, 921] in train and [114, 909] in val, consistent with the uniform [103, 921] spec.
- `first_observable_line − y₀`. _Interpretation inferred, not documented:_ the first line where the degraded image differs from the nominal-tip image by more than `observable_threshold_nm` = 0.3 nm. The evaluation note refers to "double-tip scans that never exceed the 0.3 nm observability threshold". `max_abs_D_nm` is presumably the maximum of that difference. Verify in organizer code before relying on either.

| Class | n | min | median | max |
|---|---:|---:|---:|---:|
| 1 blunting | 40 | 1 | 8.5 | 141 |
| 2 fracture | 40 | 0 | 0 | 38 |
| 3 double tip | 35 | 0 | 0 | 76 |
| 4 debris | 40 | 0 | 0 | 79 |

- **5 double-tip scans (4 train, 1 val) are never observable** (`first_observable_line = −1`). They still count in the latency average with penalty N_y − y₀, so they put an irreducible floor on mean latency.
- For most degraded scans the change is physically visible **on the onset line itself**. In principle the achievable latency is near zero, and the baseline's ~100-line delay on valid triggers is mostly algorithmic.
- `max_abs_D_nm` (median by class): blunting 17.5, fracture 18.2, double tip 10.4, debris 20.4 nm. Double tips produce the weakest image change.

## 6. Signal characteristics (first look, 8 decoded train scans, descriptive only)

One scan per class×pitch, all happening to be afMLevel DNA scenes:
- Height range 10–77 nm per scan. Median per-row std 0.7–1.4 nm.
- Median per-row mean |trace − retrace| ≈ 0.13–0.18 nm, and **unchanged across onset** (e.g. 0.181→0.165, 0.199→0.201).
  - Hypothesis H0-TR: trace/retrace disagreement is dominated by parachuting/feedback and line noise, not by the tip (a tip change dilates both channels equally). To be tested on all 200 scans before using it as a feature.
- Raw rows carry tilt, bow, drift and 1/f line offsets. **Per-line levelling must be causal** (row-wise fits only, or running statistics of past rows).

## 7. Digital twin / emulator (verified by running)

- `simulator.surfaces.generate_surface(kind, seed, shape, pixel_size_nm)` with kinds `SURFACE_KINDS` (beads, pores, fibers, bacteria, grating, … — analytic presets). SimuScan and afMLevel bases are **not** shipped.
- `simulator.tips.sample_tip_schedule(kind, seed, n_lines, pixel_size_nm)` → per-line `TipState` list + metadata (onset, params). `radius_per_line(schedule)`, `tip_kernel(state, pitch, half_width)`, `hold_tip_state(...)`.
- `simulator.twin.simulate_scan(surface, schedule, pixel_size_nm, confounders=, seed=)` → `{height_trace, height_retrace, ideal}`. `sample_confounders(seed)`, `sample_line_rate_hz(seed, pitch)`.
- `simulator.twin.rescan_perpendicular(surface, schedule_or_tip, pixel_size_nm, seed=, after_line=)` gives a 90° rescan with the tip held fixed in lab coordinates.
- Smoke test (official env): all 5 classes + 90° rescan at 256×256 in 0.5 s total.

**Uses:** (a) unlimited synthetic training data with exact labels (onset, R(y), kernels, true surface); (b) local surface-RMSE evaluation on simulated scans; (c) studying the value of a 90° rescan offline.
**Caveat:** test data come from the same simulator, so heavy synthetic training risks fitting simulator idiosyncrasies. That's fine for the score, but it should be stated as a limitation for real-instrument transfer.

## 8. Official environment and harness (verified)

| Check | Result |
|---|---|
| `sh setup_env.sh` on macOS 26.6.2 arm64 | ✅ micromamba 2.3.3 SHA verified; CPython 3.12.16; numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, cryptography 48.0.1 |
| `python -m unittest discover -s code/tests` | ✅ 94 tests OK (2.1 s) |
| `test_evaluation.py --break-causality` (negative control) | ✅ fails as designed (exit 1) |
| `score.py run` baseline on 2 gated val scans | ✅ prediction-gated delivery, 4.07 s/scan (≈ 4 ms/line) on M5 |

## 9. Limitations and risks of the data

1. **Synthetic degradation only.** Every degradation and confounder is simulated (organizer notes: "not calibrated to an instrument"). Real-world validity is unproven.
2. **Small clean set for τ.** 40 clean scans → τ is set by the 3rd-highest clean peak, so it's noisy.
3. **Scene shift** between splits (disjoint base images; different real-image categories).
4. **No truth arrays** in our branch → surface RMSE only measurable on our own simulated data.
5. **Unobservable double tips** cap the achievable mean latency.
6. `sample_source`/`sample_category` are absent in the blind test. Don't condition on them.
