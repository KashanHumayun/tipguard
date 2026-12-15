# Post-A11: evidence for the competition-submission decision (bagD vs Fusion)

This record is post hoc. It does **not** change the A11 verdict. Under the pre-registered protocol, Fusion **failed** (synthC strict endpoint +43.5 [37.3, 49.4]), and bagD remains the protocol winner (REPORT_A11_final.md).

What follows is the evidence for a separate question: which frozen detector to submit to the competition, judged by the competition's own metric. No model was trained or changed. synthC was not reopened. Official validation is still sealed.

## 1. Is zero-FAR ("strict") an official requirement?
No. The challenge text specifies "detection latency … at false-alarm rate FAR ≤ 5 % on clean scans". τ comes from the official `calibrate_threshold(clean peaks, 0.05)`, calibrated on the train + val clean scans. In the blind test, τ is passed by the team (`--tau`). The strict (0-false-alarm) endpoint is our own robustness criterion, added in the preregistration.

## 2. Engineering audits of Fusion (`fusion_engineering_audit.py`, `exp22_fusion_engineering_audit.json`)

**Implementation.** `src/models/tipguard_fusion.py` is a `FusionDetector(TipGuardDetector)` written in pure numpy float64.
- The 3 frozen GRUs are exported from the SHA-checked `.pt` files.
- The bagD members, CUSUM, classifier and E5 code are inherited unchanged.
- The GRU state is warmed at line 102 over rows 0..102. These rows are all available at that line and are identical to the offline rows.
- After that, the GRU takes one step per line.

**Bundle.** `data/processed/final/tipguard_fusion_full.pkl` (git-ignored), sha256 7f631e08…
- It is `tipguard_full.pkl` plus `gru`, `fusion_w` = 0.5 and the Fusion `tau_internal` = 0.657909. That τ is 5 % on the 30 train clean peaks and is used only as the change line for typing.
- `tipguard_full.pkl` and `tipguard_bagD.pkl` were only read; their bytes are unchanged.

| Check | Result |
|---|---|
| numpy f64 GRU vs torch f64 (150 train scans) | max \|Δx_GRU\| 7.3e-13 |
| numpy f64 vs the A10/A11 torch f32 path | max \|Δx_GRU\| 6.1e-6, max \|Δp_deg\| 7.4e-6; **0 trigger changes**; CV identical (148.5, FA 3, premature 11, missed 17, strict 147.6) |
| Online (`harness.run_scan`) vs offline f64 (`feature_matrix` → members + GRU → CUSUM), 5 scans (1 and 5 nm/px; classes 0, 2, 3) | max 9.7e-14 (criterion ≤ 1e-9) |
| Official `audit_causality` | passed on all 5 scans (cuts 300/600; with the classifier run every 50 lines, cuts 150/300/600/899) |
| Blind input (scan_info without sample_source / sample_category / scan_id; and pixel size + shape only) | outputs bit-identical on all 5 scans |
| `finalize()` (radius, surface) vs the bagD full detector | bit-identical on all 5 scans |
| Dependency | runs with torch import-blocked (numpy + scipy only, both already in requirements.txt); torch is needed only to re-export the weights |
| Official streamer `score.py run` (practice key, 2 workers, 3 train scans) | all outputs written; p_deg vs offline ≤ 6.8e-9 (this offline reference uses the float32 cached rows) |
| Runtime, median ms/line (Fusion vs bagD, same load) | 8.6/8.6, 17.3/16.9, 12.6/12.1, 10.8/15.4, 16.8/16.7. p99 ≤ 34 ms. Criterion ≤ 50 ms: pass |

**Blind-test caveat.** `blind_submit.py` cannot open gated train containers because it streams without a key. Stripping fields from a train manifest breaks container authentication, so the blind condition is tested at the detector level (row above).

**Timing caveat.** The timings were taken while another job (the classification CV) was running, so they are pessimistic for both detectors.

## 3. Integrated outputs on permitted data (official train, 5-fold CV; `fusion_integrate_cv.py`)

| | bagD | Fusion | Fusion − bagD |
|---|---|---|---|
| Detection, mean latency at 5 % (per-fold τ) | 162.0 | 148.5 | −13.5 [−34.2, 6.4] |
| False alarms / premature / missed | 2 / 13 / 17 | 3 / 11 / 17 | |
| Strict mean latency | 166.1 | 147.6 | |
| Type macro-F1 (LR_aug at the detector's trigger) | 0.519 [0.442, 0.588] | 0.496 [0.419, 0.568] | −0.024 [−0.071, +0.022] |
| 4-way accuracy, 103 triggered degraded scans | 0.515 | 0.485 | |
| Radius RMSE / surface RMSE | 8.40 / 2.92 nm | identical (E5 does not read p_deg; `finalize` bit-identical) | 0 |

The classification loss is not significant, but its sign is against Fusion. A plausible cause: earlier triggers leave the type descriptors less post-onset evidence. This is not tested.

## 4. Latency vs FAR for evidence weights (`hybrid_far_analysis.py`, `exp22_hybrid_far.json`; descriptive only)
x_w = (1 − w) x_bagD + w x_GRU.

| | FAR 0 | 1 % | 2 % | 3 % | 5 % | 7.5 % | 10 % |
|---|---|---|---|---|---|---|---|
| synthB, w = 0 / 0.25 / 0.5 | 191.7 / 162.3 / 156.5 | 171.5 / 151.4 / 144.2 | 164.8 / 150.4 / 138.9 | 154.5 / 141.6 / 137.2 | 150.0 / 133.9 / 135.1 | 147.4 / 131.0 / 124.6 | 139.7 / 119.8 / 121.6 |
| synthD, w = 0 / 0.25 / 0.5 | 207.8 / 216.7 / 225.2 | 203.2 / 193.1 / 212.1 | 173.5 / 181.2 / 189.2 | 168.5 / 180.2 / 187.3 | 166.7 / 163.2 / 162.8 | 163.4 / 152.0 / 155.9 | 148.4 / 146.7 / 146.6 |
| synthE, w = 0 / 0.25 / 0.5 | 258.9 / 244.6 / 233.4 | 204.6 / 191.5 / 184.4 | 185.6 / 177.7 / 170.2 | 175.0 / 159.1 / 161.2 | 163.8 / 150.2 / 144.8 | 154.5 / 147.2 / 143.0 | 151.2 / 134.5 / 138.1 |

Official CV (w = 0 / 0.125 / 0.25 / 0.375 / 0.5):
- mean latency at 5 %: 162.0 / 145.0 / 142.7 / 139.9 / 148.5;
- false alarms: 2 / 3 / 2 / 3 / 3;
- strict: 166.1 / 155.3 / 149.6 / 153.6 / 147.6.

**Reading.**
- At the official operating point (5 %), every w > 0 beats bagD on all four sets.
- At FAR 0, results are inconsistent across sets: GRU weight helps synthB and synthE, hurts synthD (worse for every w > 0), and failed on synthC.
- So no linear weight recovers bagD's strict behaviour uniformly.

**Mechanism.**
- On clean lines, bagD and GRU evidence correlate at r = 0.80 to 0.84.
- GRU evidence is far more persistent: lag-1 autocorrelation is 0.89 to 0.92, against 0.69 to 0.72 for bagD.
- A few clean scans carry a sustained positive GRU drift while bagD is negative. Examples: synthE_0050 (GRU mean LLR +1.73, 87 % of lines positive), synthB_0130 and synthB_0460. These dominate the 0-FAR threshold.
- Other extreme clean scans are high in both detectors, e.g. synthE_0670, synthD_0140, synthD_0120. A disagreement gate would not touch those.
- The strict endpoint is decided by 1 to 3 scans per set.

## 5. Status of the options
- **bagD:** protocol winner; frozen; all audits passed earlier.
- **Fusion (w = 0.5, frozen):**
  - failed the pre-registered strict endpoint on synthC;
  - passed the synthC superiority endpoint (−19.4 [−27.3, −12.3]);
  - passed every official-metric non-inferiority check and all engineering audits;
  - classification −0.024 (n.s.); reconstruction identical.
  - Choosing it for the competition would be a documented post-hoc decision, justified by the official FAR ≤ 5 % metric. It does not mean the protocol passed.
- **Conservative weight (e.g. w = 0.25) or a disagreement-aware rule:** not selectable from these curves. A new pre-registered protocol (A12) and a fresh, unseen confirmation set would be required; synthC and val are excluded. The dev evidence also suggests no linear weight restores strict robustness: synthD gets worse for every w > 0. A disagreement gate would address only part of the clean-scan tail.
