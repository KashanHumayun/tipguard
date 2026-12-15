# Challenge 3.10 — SPM Tip Degradation Detection (verified requirements)

_Last verified: 2026-12-15. Sources are listed per section. "Package" = the official dataset ZIP
(SHA-256 `962f873a…a977fd8`, verified), extracted read-only to `data/raw/tip_degradation_dataset/`._

## 1. Sources and their status

| Source | Status | Notes |
|---|---|---|
| Package `CHALLENGE.md` (Frozen v1.0) | ✅ read | Canonical challenge description |
| Package `workstreams/WP1_challenge_spec/SPEC_challenge_3_10.md` (Frozen v1.0, 2026-12-02) | ✅ read | Full technical spec and scoring formulas |
| Package `NOTATION.md`, `README.md`, WP2/WP4 notes | ✅ read | Symbols, schema, simulator, harness |
| Package `code/evaluation/{score,metrics,harness,row_container,blind_submit}.py` | ✅ read | **The executable definition of scoring.** Where docs and code differ, the code is what will be run. |
| Miro challenge card | ❌ not machine-readable | JS-rendered board; dataset URL and SHA-256 were confirmed indirectly (download + checksum match). Someone should eyeball the card for any later edits. |
| Hackathon site (home, agenda, awards, api-credits, resources) | ✅ read | Challenge 3.10 is not described on the site itself |

## 2. Task

Build an **online, strictly causal** detector that streams an AFM scan line by line and:

1. Flags tip-degradation onset as early as possible after it happens (primary).
2. Classifies the degradation type (secondary).
3. Reconstructs the post-onset tip (effective apex radius per line) and a deconvolved surface (secondary).

## 3. Inputs

- **Scans:** paired height **trace** (+x) and **retrace** (−x) channels, float32, nm, `1024 × 1024`, at **1 nm/px** (1.024 µm FOV) or **5 nm/px** (5.12 µm FOV), 50/50 per class.
- **Nominal tip:** R₀ = 2.0 nm, cone half-angle α = 15°.
- **Splits:** 150 train / 50 val (public labels) / 50 hidden test. Train and val are balanced: 30/10 per class.
- **Base surfaces are disjoint across splits** (no base image shared between train and test).
- **Digital twin** (`code/simulator/`): Villarrubia morphological dilation, line by line, with confounders (drift, tilt/bow, 1/f line offsets, sensor noise, parachuting) and a 90° perpendicular rescan.
- **Per-scan metadata visible to the detector at run time** (`harness.PUBLIC_FIELDS`): `scan_id`, `pixel_size_nm`, `fov_nm`, `nominal_R0_nm`, `nominal_alpha_deg`, `sample_source`, `sample_category`, `n_lines`, `n_columns`. Note: in the **blind-test** package `sample_source` and `sample_category` are stripped, so we must not rely on them.

## 4. Classes

| ID | Label | Onset y₀ | Model |
|---|---|---|---|
| 0 | clean | −1 | Constant nominal tip + confounders |
| 1 | gradual_blunting | 103–921 | R(y) = min(R₀ + β(y − y₀), R_max), R_max ∈ [10, 35] nm; first changed line is y₀+1 |
| 2 | abrupt_fracture | 103–921 | Step R₀ → R₁ ∈ [10, 40] nm and/or flat chisel plateau |
| 3 | double_tip | 103–921 | Secondary apex offset (Δu, Δv, Δz) |
| 4 | debris_pickup | 103–921 | One of 10 fixed debris shapes, persists |

All degradations persist to the end of the scan (no detachment in the current data).

## 5. Detector contract (official code)

```python
detector = Detector(scan_info)                                   # fresh per scan
p_deg, class_probs = detector.step(y, row_trace, row_retrace)    # y = 0 … 1023
outputs = detector.finalize()   # optional: {"tip_radius_per_line": (Ny,), "surface": (Ny, Nx)}
```

- `p_deg ∈ [0, 1]`; `class_probs` = 5 probabilities summing to 1, otherwise `ProtocolError`.
- `step` outputs must be **causal and deterministic**. The harness replays each scan to a seeded cut line with decoy future lines, and any change in earlier outputs raises `CausalityError`.
- `finalize()` runs after the last line and **may use the whole scan** (reconstruction need not be causal).
- Gated `.afmr` containers release row y only after the prediction for row y−1 is submitted.
- **There is no API to request a 90° perpendicular scan during scoring.** The 90° rescan exists only in the simulator. It can be used for training or analysis, but not by a scored detector in the current protocol (to confirm with organizer).

## 6. Scoring (from `metrics.py` / `score.py`)

- **Predicted onset** ŷ₀ = first line with `p_deg ≥ τ`, else −1.
- **τ calibration:** smallest τ such that FAR ≤ 5 % on the **pooled 40 clean scans of train + val**. With 40 scans, at most `floor(0.05·40) = 2` clean scans may trigger. τ is set just above the 3rd-highest clean peak.
- **Latency** (degraded scans only, all of them, including unobservable ones):
  - valid (ŷ₀ ≥ y₀): ŷ₀ − y₀
  - premature (ŷ₀ < y₀): **N_y − y₀** (also counted as a false alarm)
  - missed: **N_y − y₀**
  - Reported: mean and median over degraded scans, plus breakdown by class and valid-only.
- **Classification:** predicted class = 0 if never triggered, else argmax of classes 1–4 on the **last line's** `class_probs`. Macro-F1 over 5 classes.
- **Radius RMSE:** classes 1–2 only, rows y ≥ y₀, against R_eff(y) = max(R(y), r_plat(y)).
- **Surface RMSE:** degraded scans, rows y ≥ y₀, after removing one constant offset.
- **Missing reconstruction** defaults to R₀ and the mean of trace and retrace.

### Implications for strategy

1. **A trigger before onset costs as much as a miss.** Any detector with a high pre-onset false-positive rate on degraded scans is heavily penalised. FAR is only measured on clean scans, but premature triggers on degraded scans are penalised through latency.
2. **τ is set by the 3rd-highest clean-scan peak** over the whole scan. Robustness on the *worst* clean scans matters more than average behaviour.
3. **Classification uses the final line only**, so the classifier can use all post-trigger evidence.
4. **Reconstruction is offline**, so it can use full-scan methods (e.g. blind tip estimation on the post-onset block).

## 7. Reference numbers (organizer baseline, from `baseline_t009_scores.json`, not reproduced by us yet)

| Val (50 scans) | Baseline τ from train | Do nothing |
|---|---:|---:|
| FAR on 10 clean | 10 % (fails) | 0 % |
| Valid / premature / missed (of 40) | 16 / 1 / 23 | 0 / 0 / 40 |
| Latency mean / median (lines) | 283.2 / 184.0 | 429.2 / 384.0 |
| Macro-F1 | 0.251 | 0.067 |
| Radius RMSE classes 1–2, mean (nm) | 12.07 | 17.57 |
| Surface RMSE degraded, mean (nm) | 3.19 | 3.93 |

Known baseline failure modes (organizer note): double tips almost never detected; smooth scenes (bacteria) give no radius certificate; scenes whose own features become blunter cause false alarms; its 96-line window adds about 70 lines of latency.

## 8. Submission (hackathon level, from agenda page)

- Deadline **Thu 17 Dec 2026, 11:59 PM EST** (= Fri 18 Dec 05:59 CET).
- ~2-minute video; 1–2 page summary (Google Docs preferred); code (GitHub link or shared drive).
- "Submission procedure will be updated soon" — **still unknown**.
- **Judging** (Organizer Q&A page, verified 2026-12-15): "Submissions are judged by a multi-person panel using a non-disclosed rubric focused on **domain understanding, physical significance, and solution robustness**." Some sponsors choose their award winners independently.
- FAQ: "All submitted data, code, and results must be fully open." No rule found on pre-launch work; the FAQ says challenges and datasets open one day before the event.
- Hidden test: the package README refers to a separate **blind-test package** (`challenge_3_10_participants_blind_test.zip`, ~420 MB, with `BLIND_TEST_README.md` and `starter/quickstart_blind_test.ipynb`), which is **not** in our ZIP. Participants run `blind_submit.py --tau τ` locally and return `predictions.csv` (onset, class, probabilities only).

## 9. Open questions for the organizer (Mohtadin Hashemi)

1. Where and when is the blind-test package released?
2. `predictions.csv` has no radius/surface columns. How is reconstruction graded for the hidden test?
3. Is a perpendicular 90° rescan request intended to be part of the scored protocol? If so, how is its acquisition cost accounted for?
4. May we train on synthetic scans generated with the provided digital twin (it shares the simulator with the test data)?
5. Is using the public val labels for model selection allowed, given that τ calibration officially pools train + val clean scans?
6. What is the overall ranking rule across latency, F1 and RMSE (weights or lexicographic order)?
