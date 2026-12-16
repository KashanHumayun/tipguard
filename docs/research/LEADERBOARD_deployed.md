# TipGuard: deployed-path leaderboard (2026-12-17)

All figures are on development data only. The official-train figures are 5-fold CV with frozen folds; they are not independent validation. synthF, obsF and official validation have not been opened.

## Why this replaces the earlier train numbers

The cached official-train feature matrices (`data/processed/exp09/feats/train`) were extracted on 2026-12-15 at 12:48, before the core-library commit. On 30 of the 150 scans (7 clean, 23 degraded), the flank-derived columns differ from the deployed code by up to 1.28.

Every earlier official-train CV figure was computed from that cache. Those figures are **SUPERSEDED**.

The synthetic and observability caches equal the live code exactly (max difference 0.0), so their results stand.

The deployed figures below come from the evidence recorded while streaming each scan through the deployed detector, row by row:
- `stream_evidence.py`;
- `stream_train_pdeg_{Fusion,A,C,CN1}.npz`.

Parity of the rebuilt detectors with the true streaming detectors is exactly 0.0 for Fusion, A, C and C+N1.

A fresh batch `feature_matrix()` agrees with the streamed features to ≤ 7e-12. Values that sit exactly on a tree split can still flip it, which moves p_deg on 22 scans. For that reason the batch path is reported as explanatory only.

## Official-train CV150

`results/metrics/exp22_stale_impact.json`, `exp22_a19_n1e1.json`.

| Detector | 5 % cache (SUPERSEDED) | **5 % deployed** | FA / valid / premature / missed (deployed) | Strict cache → **deployed** |
|---|---|---|---|---|
| bagD | 161.97 | **161.98** | 2 / 90 / 13 / 17 | 166.10 → **165.90** |
| Fusion | 148.47 | **147.64** | 3 / 93 / 10 / 17 | 147.55 → **147.47** |
| Prime05 | 142.28 | **141.42** | 3 / 97 / 10 / 13 | 146.49 → **146.43** |
| PS40 | 106.08 | **105.28** | 3 / 100 / 11 / 9 | 105.92 → **105.91** |
| A = PS40 + DT1 (audited fallback) | 90.70 | **89.90** | 3 / 102 / 11 / 7 | 90.27 → **90.25** |
| C = A + Azza geometric | 89.33 | **88.53** | 3 / 102 / 11 / 7 | 88.87 → **88.85** |
| **C + N1** (A19 passing arm) | – | **84.35** | 3 / 105 / 11 / 4 | – → **84.33** |

The deployed internal τ for A, C and C+N1 is 0.66302. The bundle stores 0.66771, computed from the stale cache. It is used only for classifier timing; see "Fitted parameters" below.

**Paired differences (deployed, 5 %; bootstrap 4000, seed 2026121722):**
- C vs A: −1.37 [−2.95, −0.49], 37 better / 83 tied / 0 worse.
- C+N1 vs C: −4.18 [−9.43, −0.28], 4 better / 116 tied / 0 worse.
- A vs Fusion: −57.7 [−87.7, −31.6].
- Prime05 vs Fusion: −6.2 [−11.4, −1.9].
- PS40 vs Prime05: −36.1 [−59.5, −16.6].
- Fusion vs bagD: −14.3 [−34.0, +4.6].

### Cache → deployed decomposition (5 %, mean latency)

"Direct" is the effect of the degraded scans' p_deg, scored at the cache thresholds. "Recalibration" is the extra effect of clean-scan peaks moving the thresholds.

| Detector | Δ | Direct (degraded) | Recalibration (clean) | 95 % CI | Clean peaks changed | Clean alarms changed | Degraded triggers changed |
|---|---|---|---|---|---|---|---|
| bagD | +0.01 | +0.01 | 0.00 | [0.00, 0.04] | 1 | 0 | 2 |
| Fusion | −0.83 | −0.74 | −0.09 | [−2.31, −0.07] | 10 | 0 | 15 |
| Prime05 | −0.86 | −0.75 | −0.11 | [−2.36, −0.08] | 5 | 0 | 16 |
| PS40 / A / C | −0.80 | −0.75 | −0.05 | [−2.28, −0.04] | 5 | 0 | 11–12 |

The direct part is dominated by `scan_train_073`. There, a premature alarm at row 823 (onset 895) becomes a valid alarm at row 937 (−87 lines). The recalibration part is a τ change from 0.6677 to 0.6630 in 3 folds, which moves several triggers 1 line earlier. No clean scan changes its alarm status, for any detector at either operating point.

## Fitted parameters exposed to the stale train cache

| Parameter | Fitted on | Exposed? | Effect |
|---|---|---|---|
| bagD members, k | synthetic only | no | – |
| GRU weights, input μ/σ | synthetic + obsTrain | no | – |
| E5 radius model | exp03 train cert/flank bounds | no: identical to live (max diff 0.0) | – |
| SO-HGB training rows (official) | exp05 descriptors | 219/480 rows differ ≤ 2 % rel. (12/19 dims) | deployed SO-HGB: 0/480 class changes, max prob diff 0.05; a refit agrees on 98.3 % of rows → kept unchanged |
| τ_internal | train clean peaks | yes: 0.66771 vs 0.66302 deployed | only sets when the classifier types the event; detection p_deg is unaffected (the competition τ comes from official calibration) |
| A13 triggers | train p_deg | yes | recomputed at deployed triggers: SO-HGB macro-F1 A 0.685, C 0.698 (identical to before), C+N1 **0.719** [0.644, 0.788] |
| Prime05 readout (GPT) | dev export incl. stale train evidence | design input only | constants frozen; nothing refit |

## Development sets (unaffected by the stale cache)

| Detector | synth pooled 5 % | synth strict (weighted) | obs healthy alarms (S1–S3) |
|---|---|---|---|
| A | 90.60 | 176.5 | 32 |
| C | 81.79 | 126.1 | 32 |
| C + N1 | **74.58** | 122.8 | 32 |
| C + E1 (fails A19) | 76.05 | 131.6 | 39 |
| C + N1 + E1 (fails A19) | 68.64 | 131.6 | 39 |
