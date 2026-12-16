# Stage 4 report: Bayesian sequential degradation detection

Date: 2026-12-14. CPU only, at most 4 workers, 1 BLAS thread per process. No final calibration.
**The calibration split and the official validation set were not used.** No earlier model was changed.

## 0. Summary

**The hypothesis is not supported.** The Bayesian filter does not improve the latency/false-alarm
tradeoff over CUSUM.

- **Selected: B, the tempered filter**, chosen on out-of-fold (OOF) fitting evidence before development
  was evaluated.
- **Slower than CUSUM** on both splits: +46 rows on fitting scans (95 % interval +8 to +84), +79 on
  development (+11 to +157). No detectable difference from the baseline or GBDT B.
- **What improved:** scores on clean development scans are low (highest 0.14), including the three scans
  that fooled earlier detectors. This did not hold on fitting scans: 2 of 20 clean scans reach 0.9996 or
  more, and they force a very high threshold.
- **Double tip is not detected better** (OOF 3/20, dev 0/5). At 5 nm/px, a typical double-tip observation
  is *more* likely under the fitted clean state.
- **Tempering repaired the numbers, not the detection.** Compared on log odds, A and B perform the same.
- 29/29 tests pass. Official streaming equals cached inference bit for bit on all 125 fit and dev scans.

| Deliverable | Path |
|---|---|
| Detector / parameter estimation | `spm/bayes.py` (`spm.bayes:BayesDetector`) / `spm/bayes_fit.py` |
| Frozen candidates and rules | `configs/stage4_candidates.json` |
| Selected / both configurations with emissions, transitions, threshold | `configs/bayes.json` / `configs/stage4_{A,B}.json` |
| Parameters, full and per fold | `models/stage4_{A,B}.json`, `models/stage4_{A,B}_fold{0-4}.json` |
| Predictions: OOF, in-sample fit, dev / official runner | `runs/stage4/{A,B}/{oof,fit,dev}/` / `runs/stage4/official_{fit,dev}/` |
| All result tables | `reports/stage4_comparison.md`, `reports/stage4_results.json` |
| Fit and selection, diagnostics, streaming | `reports/stage4_{fit,diagnostics,stream}.json` |
| Figures | `reports/figures/stage4_{trajectories,diagnostics}.png` |
| Tests and log | `tests/test_stage4.py`, `logs/stage4_tests.log` |

## 1. Observations

Rows 0-95 are the reference. After that, each non-overlapping 8-row block gives one vector `z` (116 per
scan):

    R_j = median, S_j = max(1.4826 MAD, sigma_j(pitch))       over rows 0-95, as in Stage 2
    z_j = asinh( (median of the 8 rows - R_j) / S_j )         at least 2 finite values needed
    z_ghost = asinh( (ghost_excess32 - c(pitch)) / s(pitch) )

| Channel | Meaning |
|---|---|
| `app_log_radius` | apparent radius |
| `rough`, `curv10_peak` | roughness, 10 nm peak curvature |
| `band_high` | 10-40 nm spectral energy |
| `acf_len` | correlation length |
| `tr_decorr` | trace-retrace decorrelation |
| `ghost_excess32` | newly appeared 2-D autocorrelation |

`sigma`, `c` and `s` are fitted per pitch on clean rows. All channels are signed changes, so a constant
offset over the whole scan has no effect (tested). No absolute level, classifier output, row number or
metadata is used.

**Dependence between observations**
- **Radius:** computed from one row pair. Its 96-row window belongs to the baseline's tracker, not used here.
- **Ghost:** uses a 32- or 96-row window. I use the 32-row version and read it once per 32 rows, so windows
  do not overlap. Each row is still paired with up to 45 earlier rows (1 nm/px), so some overlap remains.
- **Surface:** neighbouring blocks see nearly the same sample. Lag-one correlation of clean observations is
  0.84-0.97 at 1 nm/px and 0.61-0.86 at 5 nm/px. **Blocks are far from independent.**
- **Channels** are correlated with each other. The diagonal model ignores this.

## 2. Model

**States:** clean C, blunting D1, fracture D2, double tip D3, debris D4. Start in C after row 95.

    T(C,C) = 1 - h    T(C,Dk) = h/4    T(Dk,Dk) = 1         h = 0.001 per block (assumed, not estimated)

    log prior_n(j) = logsumexp_i [ log alpha_{n-1}(i) + log T(i,j) ]
    log alpha_n(j) = log prior_n(j) + beta * sum_{observed channels} log t4( z_c ; m_jc, s_jc )  - normaliser
    p_deg = 1 - alpha_n(C)

Beliefs change only on the last row of a block, so block delay is part of the reported latency.

**Emissions:** Student-t with 4 degrees of freedom, diagonal, per state and pitch, fitted by weighted EM.
- Each scan's clean part and damaged part has total weight 1 (less below 8 blocks), however long it is.
- Each pitch-specific estimate is shrunk towards the two-pitch estimate, worth 5 scans of evidence (there
  are 10 damaged scans per class and pitch).
- The scale floor is 0.2, so the covariance is always positive definite.
- The block containing the onset is left out, unless onset is its first row. All later blocks count as
  damaged, including the first three whose ghost window still contains undamaged rows.

**Missing channels** are left out of the sum. If all are missing, the update is the prior step alone.
Missingness itself is never evidence.

**Approximation:** blunting ramps over about 100 rows, but its emission is constant in time.

**Candidates**

| | beta | Inference |
|---|---|---|
| A | 1 | standard Bayesian filtering under the model |
| B | (1-r)/(1+r) = 0.094 (folds 0.090-0.101) | **generalised (power-likelihood) Bayes, not exact** |

`r` is the mean lag-one correlation of clean observations, estimated inside each fold. `beta` is the
fraction of independent observations in an AR(1) series: about one per 85 rows. **Neither candidate's
belief is a calibrated physical probability.**

## 3. Protocol and selection
- Folds are exactly those of Stage 3. Normalisation, emissions and `beta` are refitted in every fold.
- I looked at emission centres, scales and correlations on fitting scans, then froze the candidates and
  rules, then computed the first belief. Other constants were set once and never tuned.
- **Threshold:** official 5 % rule on the OOF peaks of the 20 clean fitting scans.
- **Selection rule (OOF only):** (1) threshold must be attainable (at most 1); (2) fewer cross-fitted false
  alarms if the counts differ by more than 1; (3) lower OOF latency.

| OOF, 100 fitting scans | A | B |
|---|---|---|
| Threshold | above 1: **unattainable** | 0.99962 |
| Clean scans with `p_deg` exactly 1.0 | 4 of 20 | 0 |
| Cross-fitted false alarms | not applicable | 2 of 20 |
| Latency at that threshold | 485 (never alarms) | 353 |
| **Latency if log odds were thresholded instead** | **349** (39 valid) | **353** (39 valid) |

**B was selected by clause 1.** The last row matters: A fails only because `p_deg` saturates in double
precision. Tempering gives usable, less extreme beliefs but ranks scans no better.

The OOF threshold is a development diagnostic. It is not calibrated for the full model, and OOF
false-alarm counts are not an independent validation.

## 4. Results

**Threshold protocols differ:**

| Method | Constants or model fitted on | Threshold from |
|---|---|---|
| Official baseline | all 150 training scans (including dev) | 20 fit-clean scans, in-sample |
| CUSUM | 100 fitting scans | 20 fit-clean scans, in-sample |
| GBDT A, B; Bayes A, B | fitting scans | 20 fit-clean scans, **out of fold** |

So baseline and CUSUM figures on fitting scans are flattered relative to OOF figures.

### Development (25 scans)
| Method | False alarms | Latency mean | median | valid / premature / missed | macro-F1 |
|---|---|---|---|---|---|
| NullDetector | 0/5 | 564 | 605 | 0 / 0 / 20 | 0.07 |
| Official baseline | 0/5 | 366 | 276 | 7 / 1 / 12 | 0.26 |
| **CUSUM** | 1/5 | **298** | 278 | 10 / 0 / 10 | **0.35** |
| GBDT B | 0/5 | 358 | 276 | 7 / 0 / 13 | 0.19 |
| GBDT A (supplementary) | 1/5 | 308 | 276 | 10 / 0 / 10 | 0.18 |
| **Bayes B (selected)** | 0/5 | 377 | 285 | 8 / 1 / 11 | 0.26 |
| Bayes A (supplementary) | 0/5 | 564 | 605 | 0 / 0 / 20 | 0.07 |

With its Stage 3 in-sample threshold, GBDT B had 2/5 false alarms and 245 rows.

### Fitting (100 scans)
| Method | Predictions | False alarms | Latency mean | median | valid / premature / missed | macro-F1 |
|---|---|---|---|---|---|---|
| NullDetector | | 0/20 | 485 | 487 | 0 / 0 / 80 | 0.07 |
| Official baseline | in-sample | 1/20 | 314 | 212 | 35 / 6 / 39 | 0.31 |
| CUSUM | in-sample | 1/20 | 307 | 274 | 38 / 5 / 37 | 0.39 |
| GBDT B | OOF | 1/20 | 325 | 255 | 33 / 3 / 44 | 0.27 |
| GBDT A | OOF | 1/20 | **262** | 158 | 42 / 8 / 30 | 0.33 |
| **Bayes B** | OOF | 1/20 | 353 | 290 | 39 / 6 / 35 | 0.29 |
| Bayes B | in-sample | 0/20 | 355 | 294 | 36 / 5 / 39 | 0.41 |

In-sample and OOF latency agree (355, 353): **the compact model does not overfit**, unlike the trees
(133 against 262 for GBDT A). Class labels do overfit (macro-F1 0.41 against 0.29).

### Paired latency, Bayes B minus other (rows; positive = Bayes slower)
Bootstrap over source groups: 70 groups on fitting scans, 20 on dev.

| Against | Fitting scans | Development |
|---|---|---|
| NullDetector | -132 (-184 to -86) | -187 (-302 to -84) |
| Official baseline | +39 (0 to +75) | +11 (-66 to +74) |
| **CUSUM** | **+46 (+8 to +84)** | **+79 (+11 to +157)** |
| GBDT B | +28 (-8 to +59) | +20 (-59 to +84) |
| GBDT A | +91 (+50 to +128) | +70 (+14 to +125) |

Dev macro-F1 differences: CUSUM -0.09 (-0.21 to +0.03), baseline 0.00 (-0.15 to +0.15), GBDT B +0.07
(-0.10 to +0.22).

### By class: mean latency (valid / premature / missed)
| Split | Method | Gradual blunting | Abrupt fracture | Double tip | Debris |
|---|---|---|---|---|---|
| Fitting | Baseline | 224 (14/0/6) | 299 (10/4/6) | 460 (0/1/19) | 271 (11/1/8) |
| Fitting | CUSUM | 325 (10/1/9) | 265 (11/1/8) | 358 (4/2/14) | 278 (13/1/6) |
| Fitting, OOF | GBDT B | 263 (13/2/5) | 342 (8/1/11) | 433 (1/0/19) | 262 (11/0/9) |
| Fitting, OOF | **Bayes B** | 342 (12/1/7) | 352 (10/2/8) | 422 (3/2/15) | 296 (14/1/5) |
| Dev | Baseline | 210 (3/0/2) | 291 (1/1/3) | 682 (0/0/5) | 283 (3/0/2) |
| Dev | CUSUM | 203 (3/0/2) | 152 (3/0/2) | 574 (1/0/4) | 262 (3/0/2) |
| Dev | GBDT B | 187 (3/0/2) | 260 (1/0/4) | 682 (0/0/5) | 301 (3/0/2) |
| Dev | **Bayes B** | 237 (4/0/1) | 313 (1/1/3) | 682 (0/0/5) | 276 (3/0/2) |

F1 of Bayes B (clean / blunting / fracture / double / debris): dev 0.48 / 0.33 / 0.22 / 0.00 / 0.25;
OOF 0.51 / 0.29 / 0.24 / 0.08 / 0.31. Medians, other F1 values and confusion matrices are in
`stage4_comparison.md`.

### By pixel pitch: false alarms, mean latency (valid / premature / missed)
| Method | Dev 1 nm | Dev 5 nm | Fitting 1 nm | Fitting 5 nm |
|---|---|---|---|---|
| Baseline | 0/3, 306 (3/1/6) | 0/2, 427 (4/0/6) | 1/10, 317 (15/6/19) | 0/10, 310 (20/0/20) |
| CUSUM | 0/3, 331 (3/0/7) | 1/2, 264 (7/0/3) | 0/10, 426 (8/1/31) | 1/10, 187 (30/4/6) |
| GBDT B (OOF) | 0/3, 316 (3/0/7) | 0/2, 399 (4/0/6) | 1/10, 380 (9/3/28) | 0/10, 270 (24/0/16) |
| **Bayes B (OOF)** | 0/3, 345 (3/1/6) | 0/2, 410 (5/0/5) | 1/10, 398 (15/5/20) | 0/10, 307 (24/1/15) |

### When the apparent radius is missing
| | Latency | Valid |
|---|---|---|
| Bayes B, OOF, with radius | 353 | 39 of 80 |
| Radius hidden in every scan, same threshold | 391 | 31 |
| Radius hidden, threshold reset by the same rule | 385 | 32 |
| Dev, with radius / hidden | 377 / 427 | 8 / 8 of 20 |

Fitting scans where radius is missing in most rows (21 scans, 17 damaged): Bayes B 466 rows, 5 valid;
CUSUM 462, 6; GBDT B 512, 2; GBDT A 341, 7; baseline 525, 1. Bayes loses less than GBDT B when radius is
hidden (GBDT B: 33 valid to 11, Stage 3).

### Runtime
Full-model fit 0.15 s on one core, plus 1.1 s to read blocks from the cache. Inference 3.4 / 8.3 ms per
row at 1 / 5 nm/px, of which 0.04 ms is the filter; the rest is feature extraction. This equals CUSUM and
the trees (baseline 1.7 / 7.1). Official runner, 4 workers: fit 162 s, dev 42 s.

## 5. Do observations, not elapsed time, drive detection?

**Yes.** With equal likelihoods in all states, `p_deg` follows `1 - (1-h)^n`:

| Blocks | 1 | 29 | 58 | 87 | 116 (end) | Threshold |
|---|---|---|---|---|---|---|
| Prior-only `p_deg` | 0.001 | 0.029 | 0.056 | 0.083 | **0.110** | 0.9996 |

The prior alone would need about 63,000 rows to alarm. On most real clean scans the belief stays *below*
the prior-only curve.

**Simulated stationary clean scans** (fitted clean distribution, 200 per pitch), share exceeding 0.5:

| | 1 nm A / B | 5 nm A / B |
|---|---|---|
| Independent blocks | 4.5 % / 0 % | 2.5 % / 0 % |
| Blocks with the fitted autocorrelation | **82 % / 2.5 %** | **42 % / 0 %** |

None of the B sequences reaches its threshold. Correlation alone makes A confidently wrong.

**Lock-in is real.** After a wrong run of typical blunting evidence at 5 nm/px, B behaves as follows:

| Wrong blocks | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| Peak `p_deg` | 0.03 | 0.19 | 0.97 | above threshold |
| Later clean blocks to fall below 0.5 | - | - | 4 | 18 |

The filter forgets short transients and can recover in principle. On real fitting scans, 7 crossed the
threshold while undamaged and only 1 came back before damage or the end: the misleading change there is
persistent. Recovery also cannot undo an alarm, because the score uses the first crossing.

## 6. Scientific diagnostics

**Why it is slow.** Evidence for fracture and debris appears in the first blocks after onset (log
likelihood ratio from about -2 or -3 to about +3 per block; figure `stage4_diagnostics.png`). The delay
comes from accumulation: tempering keeps a tenth of it, and the threshold needs log odds of 7.9.

- A typical blunting observation must persist for 30 blocks (240 rows) at 5 nm/px and 71 blocks (568 rows)
  at 1 nm/px to raise the alarm.
- The median delay of valid alarms is 209 rows OOF, against 85 for CUSUM.

**Why the threshold is so high.** Two clean 1 nm/px scans, `train_123` (pores) and `train_069` (beads),
end at 0.99998 and 0.99962; the third highest clean peak is 0.51. Their content drifts steadily away from
the reference (bottom row of `stage4_trajectories.png`), and the model cannot tell that from damage.
With 2 alarms allowed in 20, latency falls from 353 to 279, but the others also improve (CUSUM 289, GBDT B
273, GBDT A 248).

**The questions you asked**

| Question | Finding |
|---|---|
| Fewer appearance-driven false alarms? | **Partly.** Dev clean peaks are at most 0.14, including `train_013`, `091` and `120`. Early score predicts the clean peak less than for GBDT B (rank correlation 0.53 against 0.85, OOF). The problem has moved: clean peaks now follow how much the content *changes* (0.93) |
| Useful evidence near onset? | **Yes** for blunting, fracture and debris per block; **no** for double tip |
| Gradual blunting better? | **No.** 342 OOF against 325 for CUSUM and 224 for the baseline |
| 1 nm/px better? | **Not established.** More valid detections than CUSUM OOF (15 against 8) with more premature alarms; no gain on dev; baseline still better |
| Double tip better? | **No.** OOF 3/20 (CUSUM 4/20), dev 0/5 |
| Overconfident from correlation? | **A severely:** 46 % of OOF row weight has belief above 0.999, of which 71 % is truly damaged. **B less:** 16 %, of which 92 %. B is too cautious at low beliefs: at 0.01-0.1, 45 % of rows are damaged |
| Recovers from transients? | **From short ones** (section 5), not from persistent drift |

**Contribution of temporal filtering.** The same emissions used block by block with a fixed prior
(half clean) and the same threshold rule give:

| | OOF latency | valid / premature / missed | Dev latency |
|---|---|---|---|
| Memoryless | 358 | 24 / 3 / 53 | 373 |
| Filter (B) | 353 | 39 / 6 / 35 | 377 |

Filtering finds 15 more damaged scans but finds them later, so the official latency hardly changes.

**The emissions cannot tell damage types apart.** Most likely state for an observation placed exactly at
each fitted centre:

| Centre of | Clean | Blunting | Fracture | Double tip | Debris |
|---|---|---|---|---|---|
| 1 nm/px | clean | fracture | fracture | double tip (by 0.1) | fracture |
| 5 nm/px | clean | blunting | fracture | **clean (by 1.0)** | blunting |

So class beliefs should not be read as diagnoses, and **no temporal model on these seven channels will
recover double tips**: the information is not in the observations. At 1 nm/px the radius also gives only
about 0.5 nats per block for blunting, against 2.6 at 5 nm/px.

## 7. Verification
29 tests, all pass (90 s), run in the official environment.

| Check | Result |
|---|---|
| Two-block example worked by hand (P(clean) = 18/23, then 18/31) | exact to 1e-14 |
| Transition matrix; tempering as a power of the likelihood; Student-t density against scipy | pass |
| 5,000 updates with extreme likelihoods (-400, +300) | finite, normalised |
| Prior-only against closed form; entirely missing scan equals prior-only | pass |
| Missing channel marginalised; channel without reference ignored | pass |
| Synthetic clean, sustained change, short transient | silent; alarm only after onset; forgotten |
| Blocks use each row once; belief moves only at block ends; whole-scan offset has no effect | pass |
| Official causality audit (decoy future rows) and prefix run | pass |
| Streaming v. cached; official gated runner, 125 scans; official scoring CLI | bit-identical; match |
| Fresh state, interleaved scans; altered metadata | pass |
| Fold parameters reproduced with the held-out fold absent; predictions reproduced from saved files | exact |
| Threshold and selection follow the frozen rules; metrics reproduce | pass |
| Calibration scans refused and absent from all outputs | pass |

One test was corrected after its first run. It expected a sustained blunting observation to be labelled
blunting; the filter was right and the fitted emissions were not separable (section 6). It now checks that
belief settles on the most likely state.

Checksums of 1,338 files from Stages 0-3 and of the official package are unchanged.

## 8. Limitations
1. The threshold rests on the second highest of 20 clean scans; one scan can move latency by 70 rows. Dev
   has 5 clean scans. At 0 dev false alarms Bayes B would rank first (249 rows, 11 valid), which
   contradicts the fitting scans: **small-sample noise, not evidence of success.**
2. Dev has now been viewed in three stages. Nothing was chosen from it here.
3. `beta` corrects for time correlation only, with one value for both pitches although correlation is
   much higher at 1 nm/px. Channel correlation is ignored.
4. The hazard and uniform type weights are assumptions. Hazard sensitivity was not studied.
5. Emissions are constant in time, so blunting's ramp is not modelled.
6. An absorbing filter treats lasting sample change and lasting damage alike.
7. Surfaces are mostly synthetic; dev has no real-AFM surfaces.

## 9. Blockers and decisions for review
**No blocker for the next stage.** Two limits now bind every method, and a further temporal model on the
same inputs is unlikely to remove them:

1. **Clean scans whose content drifts.** They set the threshold for CUSUM, trees and filter alike. Either
   more independent clean scans, or an observation that separates sample change from tip change (for
   example the perpendicular-scan idea you deferred), would address this.
2. **Double tip needs a new observation**, not another classifier on these features.

I recommend **keeping CUSUM as the reference detector** and Bayes B as a documented negative result. Which
limit to address first is your decision; I have started neither.

## 10. Reproduction
Needs the Stage 0 environment and baseline predictions, the Stage 1 splits and cache, and the Stage 2 and
3 predictions. scikit-learn is not needed.

```sh
cd $ROOT
. ./env.sh
export MPLCONFIGDIR=$P/.home/mpl
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python
run() { taskset -c 0-3 nice "$PY" "$@"; }

run scripts/stage4_fit.py         > logs/stage4_fit.log          # fit and OOF only; selects
run scripts/stage4_evaluate.py    > logs/stage4_evaluate.log     # dev and comparison tables
run scripts/stage4_diagnostics.py > logs/stage4_diagnostics.log
run scripts/stage4_stream.py      > logs/stage4_stream.log       # official runner, about 4 min
run scripts/stage4_plots.py       > logs/stage4_plots.log
run -m unittest -v tests.test_stage4 > logs/stage4_tests.log 2>&1
```
