# R10: bead-prior apex inversion (A7, A8.1, A8.2)

Code: `r10_r11_pilot.py` (apex_R2, sanity), `r10_latency.py`. Results:
- `results/metrics/exp22_r10_v2_sanity.json`
- `results/metrics/exp22_r10_v2_pilot.json`
- `results/metrics/exp22_r10_latency.json`
- logs `exp22_r10_r11_v1.log`, `exp22_r10_latency.log`

## 1. Estimator
- **v1 was invalid.** It did not track the known tip radius (Spearman 0.06). Its no-go is not evidence about the physics.
- **v2 (one declared fix, A8.1)** fits a sphere to each bead cap: R̂ = ρ_sphere − h (analytic beads have height = radius). It is causal, with each apex assigned after its fit rows have been scanned.
- **Validity on 40 matched clean/blunted pairs:** R̂ increases in 40/40; Spearman with the true final radius is 0.96; median +16.3 nm against a true median of 19.2 nm.

## 2. Line-level detection (A7 rule)
- r10Dev ΔAUC over bagD evidence: **+0.036 [0.022, 0.052] → go.**
- Fracture: +0.059. Blunting: +0.017.

## 3. Latency (A8.2)
Integration: a logistic on r10Train only (300 new scans). R10 adds incremental log-odds only to 1 nm/px bead scans.

**synthB, official global 5 % calibration:**

| subset | bagD | R10 | paired Δ [95 % CI] |
|---|---|---|---|
| all (400 degraded) | 149.97 (311/9/80), FA 5 | 148.90 (313/10/77), FA 5 | −1.1 [−6.8, 4.0] |
| beads 1 nm/px (34) | 194.4 (23/0/11) | 151.2 (27/2/5), 1 clean FA of 11 | **−43.2 [−99.5, 5.9]** |
| all other (366) | 145.8 | 148.7 | **+2.8 [−0.1, 5.9]** |
| strict τ, all | 191.7 | 186.8 | |

- **obsTrain healthy alarms:** bagD 5, R10 8.
- **r10Dev (beads 1 nm/px, its own clean τ; descriptive):** 164.5 → 106.8, Δ **−57.6 [−96.8, −23.9]**; valid 68 → 76, missed 12 → 4, premature 0 → 0.

**Finalist rule (A8.2): not met.**
- Beads −43.2 meets the ≥ 30-line point, but the CI upper bound is +5.9, not below 0.
- Other scans +2.8 exceed the +2 margin.
- Strict and healthy-alarm criteria pass.
- **No finalist. bagD is kept.**

**Answer to "does recalibration affect performance outside beads?": yes.**
- R10 leaves the evidence for every non-bead scan unchanged.
- But the bead clean scans' peaks rise slightly, so the global 5 % τ rises (in p units). That delays non-bead scans by +2.8 lines on average.
- This is a property of a single global threshold, not of the estimator.

## 4. Radius reconstruction (A8.2 separate endpoint): no-go
| set | E5 (current finalize) | R10 radius | change |
|---|---|---|---|
| r10Dev blunting + fracture (80) | 5.45 nm | 6.76 nm | worse by 24 %, CI of difference [0.67, 1.97] |
| synthB beads 1 nm/px cls 1–2 (14) | 5.27 nm | 5.81 nm | worse by 10 % |

The causal, windowed R̂ (2 nm + max(0, ΔR̂)) is noisier than E5's offline, isotonic per-line regression. The current finalize() is kept.

## Statement for the write-up
- A causal, physically interpretable estimator of the tip radius from bead caps tracks the true simulated radius (Spearman 0.96 on matched pairs).
- It shortens detection delay on bead scenes in development: −58 lines on an independent bead set; −43 lines on synthB beads, not significant at n = 34.
- It did not meet our pre-registered finalist rule:
  - its synthB bead CI included zero;
  - a single global false-alarm threshold shifted the other categories by +2.8 lines.
- It is reported as a validated physical module, not as an improvement of the submitted detector.
- Synthetic data only; no real-instrument claim.
