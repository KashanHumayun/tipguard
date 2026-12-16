# TipGuard research status (research branch `{COMMIT}`)

Challenge 3.10 (SPM tip degradation): online, causal detection of tip degradation, plus type classification and tip/surface reconstruction. Official metric: mean detection latency at the official 5 % false-alarm calibration, plus type macro-F1, radius RMSE and surface RMSE.

## Detectors (all frozen; see `models/`)
| | Description | Official-train 5-fold CV, 5 % (FA / valid / premature / missed) | CV strict | synthB / D / E (5 %) |
|---|---|---|---|---|
| **bagD** (fallback; A11 protocol winner) | 9 HGB members on 41 causal features. Evidence = mean member LLR. CUSUM (clip ±5, k = 1, h = 10, from line 103) | 162.0 (2 / 90 / 13 / 17) | 166.1 | 150.0 / 166.7 / 163.8 |
| **Fusion** (current competition candidate) | 0.5·bagD LLR + 0.5·GRU LLR (3 frozen R13 "standard" GRUs), same CUSUM | 148.5 (3 / 92 / 11 / 17) | 147.6 | 135.1 / 162.8 / 144.8 |

**Integrated outputs (CV).**
- Type macro-F1: bagD 0.519; Fusion 0.496 (difference −0.024 [−0.071, +0.022]).
- Radius RMSE 8.40 nm and surface RMSE 2.92 nm for both. E5 reconstruction does not read p_deg.

**Fusion engineering audits, all passed.**
- Official `audit_causality`.
- Online equals offline to ≤ 1e-13.
- Blind input (no sample_source / sample_category) gives bit-identical outputs.
- Runs without torch (numpy + scipy).
- Median 8.6–17.3 ms/line.

**Pre-registered A11 on synthC.**
- Fusion passed superiority: −19.4 [−27.3, −12.3].
- It FAILED our internal zero-FAR non-inferiority endpoint: +43.5 [37.3, 49.4]. Zero-FAR is not an official requirement; the official spec is FAR ≤ 5 %.
- Choosing Fusion for the competition would be a documented post-hoc decision. Both detectors stay frozen.

**Calibration.** At the official n = 40 calibration, the expected population FAR is 3/41 = 7.32 % (`reports/NOTE_calibration_FAR.md`). Latency SD across random 40-clean draws is 6–15 lines.

## A12 optimisation phase (beat Fusion, not bagD) — negative findings
The rules are in `reports/preregistration_A1-A12.2.md` (A12, A12.1, A12.2).
- **Development pre-gate:** pooled synthB + D + E mean at 5 % ≤ Fusion − 5, with the same sign on at least 2 of 3 sets.
- **Confirmation:** a sealed fresh set (synthF 2,000 + obsF 280). Its seeds are withheld here. Δ ≤ −5 with CI upper bound < 0, plus non-inferiority gates.

| Idea | Result vs Fusion (development data) | Status |
|---|---|---|
| Per-scan oracle over bagD / GRU / Fusion | 111 / 144 / 130 vs 135 / 163 / 145. bagD best on debris, GRU on double tips | headroom exists, but per scan |
| Pitch-dependent weights (5×5 grid) | best −2.1 pooled | no-go |
| Long-run-covariance (Fisher) weights | scan-mean noise shared (corr 0.87–0.95); implied weights unstable or negative | analysis only |
| Reference-block recentring (B, G, fused) | best −0.4 pooled; more healthy alarms; bagD alone +14 | no-go |
| Fusion-chart drift k | inconsistent across sets | no-go |
| **maxqq** = max(p_bagD, quantile-mapped p_Fusion) | cross-fitted −4.7 [−8.3, −1.0] (B −3.4, D −11.0, E −2.1); CV −8.9 [−21.9, −0.4], misses 17 → 12; strict mixed | **watch-list; misses the pre-gate** |
| CFAR-inspired adaptive fusion (A12.1, 16 cells) | best +1.6; offset correction +12 to +81; bounding +2 to +15 | no-go |
| Slow/fast drift decomposition (4 cells) | +8 to +10 | no-go |
| Logistic adaptation layer on official degraded scans (fold-isolated) | [B, G]: CV −2.6 [−15.5, +7.3], synth +13.6; [B, G, D − m]: worse | no-go |
| Large-positive-residual amplification (A12.2 gate) | separation passes on synth (AUC 0.72–0.77) but fails on obsDev/obsE (0.64/0.66; double tips 0.38–0.39) | abandoned before any pilot |
| Simulator-supervised likelihood | ~70 lines of Fusion's mean come from observable-but-missed scans, but 55–58 % of them carry no evidence (double tips at 1 nm/px; single-image ambiguity); near misses ≤ ~15 lines | headroom not established; not launched |
| Hybrid official + synthetic GRU (fold-isolated, official degraded scans only, ×4) | **running**; {NHYB}/18 nets finished at build time | PARTIAL (`hybrid_partial/`) |

**Mechanism notes (D = G − B).**
- On clean scans, D is persistent (lag-1 0.92–0.98).
- Extreme clean outliers and Fusion-recovered double tips are equally persistent. They differ in level (median +0.1 vs +2.0).
- The guaranteed-healthy prefix does not predict clean inflation through D (AUC 0.39–0.71), and D rises by about 2 from the prefix to later lines (GRU warm-up).

Earlier closed workstreams (R2, R4, R6/R7, R9, R10, R11, R13, R14) are in `reports/REPORT_*.md` and `reports/AUDIT_*.md`.
