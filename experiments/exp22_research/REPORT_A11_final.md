# A11: final §2 evaluation of tipguard_fusion_v1 vs bagD. Fusion FAILS one criterion; bagD ships

synthC opened once (`r2_cache.py synthC --final`, then `a11_final_eval.py`).
- The frozen artefacts were hash-verified first.
- The frozen pipeline was dry-run on synthE beforehand and reproduced A10 exactly (163.79 / 144.85).
- Results: `results/metrics/exp22_a11_final.json`, `results/logs/exp22_a11_final.log`.

| endpoint (§2) | bagD | fusion | Δ [95 % CI] | margin | pass |
|---|---|---|---|---|---|
| synthC 5 % τ mean (superiority) | 158.7 (618/15/167) | **139.3** (669/9/122) | **−19.4 [−27.3, −12.3]** | ≤ −10, CI < 0 | ✓ |
| **synthC strict τ mean (non-inferiority)** | 223.6 (555/1/244) | 267.1 (560/0/240) | **+43.5 [37.3, 49.4]** | CI < +10 | **✗** |
| official CV mean (5-fold) | 162.0 (90/13/17), FA 2 | 148.5 (92/11/17), FA 3 | −13.5 [−34.2, 6.4] | CI < +20 | ✓ |
| official CV FA / premature | 2 / 13 | 3 / 11 | | ≤ +1 / ≤ +2 | ✓ |
| official CV strict | 166.1 | 147.6 | −18.6 [−40.4, 3.0] | CI < +25 | ✓ |
| real-derived CV (15) | 343.7 | 289.7 | | not worse by > 50 | ✓ |
| obsTest healthy S1–S3 | 16 | 16 | McNemar p = 1.0 | ≤ +3, no sig. increase | ✓ |
| obsTest valid S4–S6 | 62 | 73 | fusion-only 13 vs bagD-only 2, p = 0.007 | no sig. decrease | ✓ |

**synthC by class (5 % τ):**
- blunting 112.1 → 108.6;
- fracture 142.2 → 134.2;
- double tip 302.5 → 253.0;
- debris 78.0 → 61.2.

**Decision (A11, binding): any failure → bagD ships.**
- The fusion fails synthC strict-τ non-inferiority (+43.5 lines vs a +10 margin), so **bagD remains the submitted detector**. Nothing is changed in response to synthC.

**Interpretation, for the write-up only:**
- The strict τ is set by the single highest clean peak among 200 clean synthC scans: τ_strict 0.979 for the fusion vs 0.948 for bagD.
- At that threshold, valid detections are slower. On synthE the same criterion favoured the fusion (−25.5).
- **The strict endpoint is governed by one extreme clean scan, so it is high-variance.** It was pre-registered as a robustness requirement, and the fusion did not meet it on the final test.
- **At the official 5 % operating point, the fusion improved independently on synthC** (−19.4), official CV (−13.5, CI includes 0), real-derived scans (−54) and obsTest valid detections (+11, p = 0.007).
- **It is reported as a validated secondary result with a documented robustness limitation, not as the submitted detector.**
