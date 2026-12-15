# R7: DNA domain-gap diagnosis (frozen bagD; no training)

Pre-registration A5. Code: `r7_gap.py` (generator, descriptors), `r7_eval.py`. Output: `results/metrics/exp22_r7_gap.json`. Data: 40 base surfaces × 4 matched tip states (clean, blunting, double tip, debris) × 9 levels = 1440 scans, master seed 2026121650. Pitch alternates 1/5 nm/px by surface. Parameters are in physical units with a lateral magnification M (the challenge resizes base images).
- **Verified from the literature** (`docs/lit_search/r6_r7_literature.md`): persistence ≈ 50 nm; minicircles 339/251 bp; DNA diameter 2 nm; tip radii.
- **Unverified, labelled as such:** DNA height, substrate roughness, base-image texture.
- Morphology was calibrated against the 10 official afMLevel train scans only (healthy lines 0–102), **never against detection outcomes**.

## Results (frozen bagD)

Separation = mean evidence after first-observable minus before onset, per degraded scan. Official afMLevel: median 0.69 (range −0.76 to 1.90); official analytic fibres: 3.49.

| Level | separation median [IQR] | pitch 1 / 5 | observable (1 / 5 nm/px) | deployed τ: mean (valid/prem/miss), clean alarm rate | reproduces gap |
|---|---|---|---|---|---|
| A official fibres | 3.77 [1.19, 6.29] | 2.92 / 6.29 | 55/60, 56/60 | 197.7 (79/4/37), 12.5 % | no (consistent with official fibres 3.49) |
| A_acq (afMLevel line noise 0.2975) | identical to A | | | | no |
| B thin curved WLC | 1.53 [0.37, 3.71] | 3.67 / 0.33 | 47, 40 | 340.8 (45/4/71), 2.5 % | no (component length outside envelope) |
| C + roughness | 1.30 [0.43, 3.86] | 3.78 / 0.43 | 48, 40 | 348.4 (43/4/73), 2.5 % | **yes** |
| D + original-tip broadening | 0.46 [0.01, 1.07] | 0.74 / 0.02 | 45, **15** | 432.2 (24/9/87), 15 % | **yes** |
| E + base-image texture | 0.39 [0.01, 1.48] | 1.00 / −0.01 | 49, 29 | 423.4 (28/4/88), 10 % | **yes** |
| E_acq | identical to E | | | | yes |
| E_noR (leave out roughness) | 0.39 | 0.99 / 0.01 | | 423.7 | yes |
| E_noD (leave out broadening) | 0.87 [0.20, 2.91] | 2.87 / 0.25 | 50, 46 | 342.4 | yes |

The official afMLevel train scans: mean 448.5 with 3/1/4 (valid/premature/missed) on 8 scans, so **mostly misses**. Levels D and E reproduce this failure pattern (24–28 valid against 87–88 missed of 120).

## Attribution (cumulative ladder + leave-one-out)

1. **Acquisition (line noise 0.2975): no effect.** bagD's features median-level every line, so a larger per-line offset is invisible to them. The A_acq/E_acq scans differ from A/E only by per-line constants (within-line difference about 1e-7 nm).
2. **Roughness: negligible** (C vs B; E_noR = E).
3. **At 5 nm/px, thin molecules alone collapse separation** (B: 6.29 → 0.33). A 2-nm DNA strand magnified 1.5–4× is only a few pixels wide.
4. **At 1 nm/px, original-tip broadening is the dominant factor** (C 3.78 → D 0.74; removing it from E restores 2.87).
5. **Part of the gap is physical, not a detector failure.**
   - With broadening at 5 nm/px, only 15/60 degraded scans are even *observable* (max |ideal − nominal| > 0.3 nm; median 0.00 nm).
   - The challenge tip change does not alter an image that is already broadened by a much larger original tip and sampled at 5 nm/px.
   - This is M1 in practice: (S₀ ⊕ B_orig) ⊕ T_R ≈ (S₀ ⊕ B_orig) ⊕ T₀ when R ≲ R_orig.

## Decision (pre-registered go/no-go)

Levels C–E reproduce the gap (separation inside the afMLevel range, morphology inside the envelope), so **R7 training is permitted**.

Expected value is limited and concentrated:
- **5 nm/px:** half or more of the events are physically unobservable. No training can recover them.
- **1 nm/px:** observable (49/60), yet separation is only 1.0, so there is room for a detector trained on such surfaces.
- **Scale:** real-derived scans were 15 of 120 in official train. Even a large gain on the 1 nm/px DNA subset moves the overall mean by a few lines.

**Statement for the write-up (binding):**
- On simulated degradation applied to emulated DNA base images, the evidence collapse is reproduced mainly by pre-existing tip broadening in the base image (at 1 nm/px), and by under-sampling of thin molecules (at 5 nm/px).
- A large part of it is physical unobservability.
- This is not validation on a real instrument.
