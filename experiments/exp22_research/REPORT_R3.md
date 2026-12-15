# R3: Real-AFM-derived surfaces (feasibility). Stopped before training.

Pre-registration §3 R3 and amendments A2–A4. Scripts: `r3_fetch.py` (seeded samples), `r3_screen.py` (morphology and duplicate screen). Data: `data/raw/external/afmlevel_subset/`, git-ignored and never committed. Output: `results/metrics/exp22_r3_screen.json` and `.../screen.csv`.

## 1. Why R3 was worth checking: diagnosis on official train (bagD, cached evidence)

| Source (official train) | n degraded | mean latency | valid/prem/miss | healthy-tip evidence mean (p95) | post-onset evidence | separation |
|---|---|---|---|---|---|---|
| analytic | 105 | 136.0 | 83/9/13 | −2.02 (−0.88) | +2.69 | ≈ 4.7 |
| SimuScan | 7 | 224.0 | 4/3/0 | −0.63 (+1.30) | +1.67 | ≈ 2.3 |
| afMLevel (real DNA) | 8 | 448.5 | 3/1/4 | −0.06 (+1.11) | +0.65 | ≈ 0.7 |

Evidence = bagD mean-member LLR per line, clipped ±5, lines ≥ 103. Healthy = lines before onset in degraded scans.

On real-DNA-derived surfaces:
- The healthy-tip evidence moves up toward 0, which explains the clean-tail scan 038.
- The response to degradation is about 6× weaker. All 4 afMLevel misses are physically observable events (first_observable within 0–45 lines of onset), including a debris event at line 139.

SimuScan, itself a simulator, shows the same shift at about half the size. So the shift is at least partly about **morphology** (sparse biological objects on a flat background), not only real-instrument noise. bagD was trained on analytic scenes only.

## 2. Data checks

| Check | Result |
|---|---|
| Licence | afMLevel-data is CC-BY-4.0 (DOI 10.57967/hf/11026) ✓ |
| Provenance / exclusions | Excluded Pyne Lab/Sheffield (both challenge studies), Paderborn (DNA origami), D. E. Rollins (co-author of the challenge's kinetoplast study). Upstream train split only ✓ |
| Source separation | training groups Leeds Facility + Scheuring; held-out group Gupta ✓ |
| Duplicates vs official afMLevel train scans | phase correlation median 0.024, max 0.076 (a duplicate gives ≈ 1): none ✓ |
| Units | levelled heights already in nm (p99 ≈ 1–2 nm; official DNA scans 1.1–4.4 nm) ✓ |
| **DNA-like morphology** | **✗.** The pre-declared envelope (p99, foreground fraction, elongation) passed 148 training-group images. The A4 thinness criterion still passed 137. **Visual inspection: these are mostly protein lattices, particle fields, vesicles and membrane patches. Among the 32 most elongated, only about 4 are genuine fibres** (Leeds 1433/1438/1442/1445). The envelope is calibrated on the official scans, whose confounders (line noise, drift) make their masks noisy, so it cannot separate thin fibres from blobs. |

## 3. Decision

Following A4, R3 stops. The eligible non-challenge sources do not contain enough DNA-like fibre surfaces, and the automatic screen is not a valid selector. Visual counts are on the order of tens of fibre images in the 630 sampled. A "diverse real texture" variant would be a different hypothesis. It is not substituted post hoc.

A structural limit was also found: under the pre-registered replacement rule (superiority on the analytic synthC), a real-surface candidate could at best be non-inferior. Its benefit could only be confirmed on the 15 real-derived official train scans, which is far too few. **Any future real-surface study needs its own pre-registered real-surface endpoint** (e.g. a held-out lab with DNA-like surfaces) and a curated DNA image source.

**For the write-up:** "Detection evidence separates about 6× less on real-DNA-derived surfaces than on analytic surfaces (simulated degradation applied to experimentally acquired surfaces), the main robustness limitation we identified. Closing it needs training surfaces with matching morphology, which the eligible non-challenge data does not provide in quantity." This is a statement about simulated degradation on real surfaces, **not** about real instrument degradation.
