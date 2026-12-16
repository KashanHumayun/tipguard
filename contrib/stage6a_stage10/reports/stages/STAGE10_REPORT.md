# Stage 10 — Physics-informed end-of-scan classification

**Result: the frozen adoption rule passes.** On the synthetic audit set, five-class macro-F1
rises from 0.438 to 0.600 (+0.161, 95 % CI +0.126 to +0.197; required: ≥ 0.03 with CI > 0).
`p_deg` is bit-identical, so latency and FAR are unchanged.

**The gain comes from the descriptors and the classifier, not from the retrospective change
point.** The change point alone adds +0.006 (CI −0.017 to +0.029).

The adopted implementation is a wrapper, `spm.classify:RetrospectiveClassifierDetector`.
No frozen implementation was modified.

## 1. The two existing classifiers

| | Ours (Stage 6A) | TipGuard (exp05 / exp11, Kashan) |
|---|---|---|
| Output used | detector's class mix on the last row | 19 descriptors + pitch, LR/HGB, applied at the trigger line |
| Reported macro-F1 | 0.402 on official fit, 0.344 on dev (this stage) | 0.459 [0.385, 0.527], train cross-validation, exp09 detector |
| Status in integrated detector | used | TipGuard's class probabilities are placeholders |

Limitations documented in `tipguard`: macro-F1 is bounded by detection; fracture was hardest
(6/30 in exp05), confused with debris and double tip; double tip was often undetected;
`dz_*` descriptors saturate at ±20 because the pre-window spread is tiny on some scenes; the
ghost descriptor is scene-confounded; blunting typing degrades with detection lag.

The two macro-F1 figures come from different detectors and splits, so they are **not** a
like-for-like comparison. Stage 10 did not rerun TipGuard's classifier. Its ideas reused
here are the rise fraction and the ghost autocorrelation; a floor on the pre-window spread
addresses the saturation.

## 2. Scoring contract

`SPEC_challenge_3_10.md` §4 (line 55): the class is `clean` if never triggered, else argmax
of classes 1–4 **on the last line**. `evaluation/metrics.py` and the harness note say the
same. `step` is called in row order, so the output at row 1023 may use rows 0–1023: this is
causal and passes the official causality audit. Earlier rows' class probabilities are not
scored. The note lists the harness conventions as awaiting PI confirmation.

## 3. Method

See `reports/stage10_formulation.md`. In short: estimate the change row from the completed
`p_deg` stream and geometric statistic G, compute 34 descriptors around it (gradual vs abrupt
rise, late and early shifts, radius trend, geometric alarm occurrence and size, ghost
autocorrelation), and replace `class_probs[1:]` on the last row of alarmed scans.

Protocol (`configs/stage10_spec.json`, written before any simulation):

* Official simulator, 6 families × 2 pitches, disjoint surfaces per split:
  train 1440 scans, selection 480, audit 600.
* Selected on SELECTION: change point `geo_shift_bounded`, mix window 1024, classifier
  `hgb_desc_mix`. Frozen with SHA-256 (`configs/stage10_frozen.json`) before the audit set
  was generated.
* Official fit and dev evaluated once, secondary only. Calibration split, validation and
  hidden test were not read. Ground-truth onsets were used only to score.

Selection-set macro-F1: existing 0.423; change point only 0.423; `lr_desc` 0.510,
`lr_desc_mix` 0.523, `hgb_desc` 0.601, `hgb_desc_mix` 0.609.

One change after the freeze: `stage10_evaluate.py` (not a frozen file) could not import
`predict` from the training script in the official environment (no scikit-learn), so the
function was copied into it verbatim. It failed before producing any result.

## 4. Results

### Macro-F1 (95 % bootstrap interval)

| arm | synthetic audit (n=600) | official fit (n=100) | official dev (n=25) |
|---|---|---|---|
| existing | 0.438 [0.398, 0.476] | 0.402 [0.318, 0.480] | 0.344 [0.172, 0.490] |
| retrospective change point | 0.444 [0.404, 0.482] | 0.406 [0.319, 0.485] | 0.287 [0.143, 0.401] |
| **change point + descriptors (adopted)** | **0.600** [0.551, 0.646] | 0.641 [0.543, 0.726] | 0.585 [0.367, 0.756] |
| portable: descriptors only | 0.604 [0.557, 0.649] | 0.690 [0.595, 0.773] | 0.584 [0.365, 0.755] |
| diagnostic: descriptors at first alarm | 0.604 [0.557, 0.649] | 0.590 [0.493, 0.676] | 0.621 [0.406, 0.792] |

Official fit + dev together (n=125): existing 0.400, adopted 0.628
(+0.228, CI +0.135 to +0.320).

### Per-class F1 (existing → adopted)

| class | audit | official fit | official dev |
|---|---|---|---|
| clean (cannot change) | 0.64 | 0.88 | 0.57 |
| blunting | 0.40 → 0.65 | 0.35 → 0.67 | 0.00 → 0.80 |
| fracture | 0.30 → 0.52 | 0.31 → 0.43 | 0.25 → 0.29 |
| double tip | 0.36 → 0.46 | 0.13 → 0.59 | 0.50 → 0.60 |
| debris | 0.49 → 0.72 | 0.34 → 0.63 | 0.40 → 0.67 |

### Correct class among detected degraded scans

| | audit | official fit + dev |
|---|---|---|
| existing | 0.454 (of 377) | 0.319 (of 91) |
| adopted | 0.687 | 0.626 |
| blunting | 52 → 79 of 92 | 8 → 20 of 23 |
| fracture | 27 → 52 of 106 | 7 → 9 of 24 |
| double tip | 37 → 47 of 68 | 5 → 14 of 20 |
| debris | 55 → 81 of 111 | 9 → 14 of 24 |

On the audit set the adopted arm fixes 115 scans and breaks 27.

### Change-point error on detected scans, |estimate − onset| in rows

| | median | mean | within 8 | within 64 |
|---|---|---|---|---|
| audit, first alarm | 55 | 92 | 42 % | 54 % |
| audit, retrospective | 44 | 72 | 44 % | 62 % |
| official fit+dev, first alarm | 57 | 127 | 34 % | 53 % |
| official fit+dev, retrospective | 47 | 98 | 40 % | 59 % |

The estimate is modestly better than the first alarm. That improvement does not measurably
change macro-F1 on the audit set (adopted vs. same model at first alarm: −0.004, CI −0.028
to +0.021). On official fit it is +0.052 (CI −0.021 to +0.127), inconclusive. On synthetic
selection the median error for blunting stayed above 100 rows.

### Where the gain is weaker

| subset | existing | adopted |
|---|---|---|
| audit, 1 nm/px | 0.33 | 0.49 |
| audit, 5 nm/px | 0.54 | 0.71 |
| audit, circular fibres | 0.42 | 0.46 |
| audit, bacteria | 0.35 | 0.48 |
| audit, gratings | 0.53 | 0.81 |
| official analytic scenes (107; 77 detected) | 0.40 | 0.65 |
| official SimuScan (8; 7 detected) | 0.41 | 0.47 |
| official afMLevel (10; 7 detected) | 0.32 | 0.42 |

**The real-derived scenes show a much smaller gain** (correct among 14 detected:
0.29 → 0.43). The samples are too small to measure it, and the synthetic training cannot
reproduce these scenes. Scene-type labels were used here only to describe results.

## 5. p_deg, latency and FAR

`reports/stage10_verify.json`:

* audit: 600/600 scans re-simulated through the wrapper with bit-identical `p_deg`, identical
  alarm rows, identical class probabilities before the last row, and the same class as the
  offline evaluation;
* official fit 100/100 and dev 25/25 through the gated official runner: `p_deg`
  bit-identical to the stored Stage 6A runs (last row of `class_probs` changed on 78 and 16);
* official causality audit passed on 3 dev scans.

Alarms, latency and FAR depend only on `p_deg` and τ, so they are unchanged.
Cost: about 1 ms per row for the evidence statistics and 40 ms once for the descriptors.

## 6. Limitations

* **The official numbers are not independent evidence.** The design draws on earlier work
  done on the official training data, including TipGuard's descriptor choices. Treat the
  synthetic audit as the primary result.
* The audit set comes from the same simulator and design as the training set. It tests
  generalisation to new surfaces, not to a different simulator or real instruments.
* **Detection still limits the score.** Missed scans stay `clean`: 52 of 120 audit
  double-tip scans. With the current detector, perfect typing would give roughly 0.8.
* Fracture remains the weakest type (26 of 106 detected audit fractures correct before,
  52 after; most errors go to blunting, double tip or debris).
* Descriptor groups were not ablated individually, so the gain cannot be attributed to
  rise, radius, geometric or ghost features.
* No debris-only descriptor was designed. The simulator has 10 fixed debris shapes, so the
  debris result may partly reflect learning those shapes.
* Dev has 25 scans; its intervals are very wide.

## 7. TipGuard integration

The portable model (`hgb_desc` in `configs/stage10_models.json`) needs only raw rows and a
change row, not our detector's class probabilities:

```python
ev = RowEvidence(pixel_size_nm)                 # one per scan
ev.step(row_trace, row_retrace)                 # every row
k = change_point(p_deg, ev.G, tau, "geo_shift_bounded")        # at the last row
probs4 = TypeModel(spec).predict(descriptors(ev, k))
class_probs = [1 - p, *(p * probs4)]            # last row only, if alarmed
```

`k` depends on the detector's `p_deg` and τ, and this model was trained with Stage 6A's.
**It must be re-validated, and preferably retrained, on TipGuard's streams** before use.

The portable model scored higher than the adopted one on official fit (0.690 vs 0.641). It
was not switched to: the choice was frozen on selection data, and the two are equal on the
audit set (0.604 vs 0.600).

## 8. Files and reproduction

```
. ./env.sh      # ml = $P/ml-env/bin/python, off = official runtime python
off scripts/stage10_generate.py train
off scripts/stage10_generate.py selection
ml  scripts/stage10_train.py            # selects and freezes; refuses to run twice
off scripts/stage10_generate.py audit
off scripts/stage10_evaluate.py
off scripts/stage10_verify.py
off -m unittest tests/test_stage10.py   # 6 tests pass
off scripts/stage10_figures.py
```

Results: `reports/stage10_{selection_results,results,official_predictions,verify}.json`.
Figures: `reports/figures/stage10_{per_class_f1,confusion,change_point_error,macro_f1}.png`.
SHA-256 check against the pre-stage snapshot: every pre-existing file in this project's
snapshot and in `tipguard` is unchanged.
