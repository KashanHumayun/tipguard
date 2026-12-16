# Stage 5 report: targeted refinement of degradation evidence

Date: 2026-12-14. CPU only, at most 4 workers, 1 BLAS thread per process. No final calibration, no new
simulator data, no perpendicular scans. **The calibration split and the official validation set were
not used.** No earlier implementation, model or result was changed (checksums in section 7).

## 0. Summary

**Neither candidate meets the frozen rule. I recommend that neither proceeds to final calibration,
and that the existing models are retained.**

| Out of fold, 100 fitting scans, 1 clean alarm in 20 | Latency | Valid / premature / missed |
|---|---|---|
| GBDT A (best existing) | 262 | 42 / 8 / 30 |
| **A: change-only GBDT** | **242** | 50 / **15** / 15 |
| CUSUM, refitted out of fold | 327 | 33 / 4 / 43 |
| **B: local multiscale** | **444** | **8** / 3 / 69 |

- **A, change-only GBDT.** 20 rows faster than GBDT A (95 % interval -62 to +21). That is just short of
  the pre-declared 20-row margin. It also adds 7 premature alarms and is slightly slower with 2 clean
  alarms allowed. **Removing absolute levels did not remove the appearance effect.** The early score
  still predicts a clean scan's peak (rank correlation 0.80, against 0.75). On development scans the same
  clean scans still score high (`train_091` alarms in both). The generalisation gap is unchanged.
- **B, local multiscale.** It **does suppress drift.** The two drifting clean scans that set the Bayes
  threshold are now ordinary, and clean peaks no longer follow content drift or roughness. But **it
  barely detects damage**: 8 of 80 out of fold, none at 1 nm/px, 1 of 20 blunting. Its bounded score
  cannot rise above the largest local fluctuation of a clean scan. Even a noise-free radius jump of 30
  clean spreads stays below its threshold.
- Development scans (already seen in earlier stages, so not independent) agree. A: 269 rows, 1/5 false
  alarms (GBDT A 308, 1/5). B: 482 rows, 0/5.
- The trees still give the fastest detection, the statistical methods the most stable false alarms.
  **The limiting factor is the observations**, not the feature subset or the memory length of the detector.

| Deliverable | Path |
|---|---|
| Candidate A: detector, training | `spm/changeonly.py` (`spm.changeonly:ChangeOnlyDetector`), `scripts/stage5_changeonly.py` |
| Candidate B: detector, fitting | `spm/local.py` (`spm.local:LocalDetector`), `spm/local_fit.py`, `scripts/stage5_local_fit.py` |
| CUSUM refitted out of fold | `scripts/stage5_cusum_oof.py`, `models/stage5_cusum_fold{0-4}.json` |
| Frozen candidates and selection rule | `configs/stage5_candidates.json` |
| Configurations with thresholds | `configs/stage5_{changeonly,local}.json` |
| Models, full and per fold | `models/stage5_changeonly{,_fold0-4}.npz`, `models/stage5_local{,_fold0-4}.json` |
| Feature selection documentation | section 1, `configs/stage5_candidates.json`, `configs/stage5_changeonly.json` |
| Predictions: OOF, in-sample, dev / official runner | `runs/stage5/{changeonly,local,cusum}/{oof,fit,dev}/` / `runs/stage5/official_*` |
| Matched tables | `reports/stage5_comparison.md`, `reports/stage5_oof.json`, `stage5_results.json` |
| Selection, training, fit, diagnostics, streaming | `reports/stage5_{selection,changeonly_training,local_fit,cusum_oof,diagnostics,stream}.json` |
| Figures | `reports/figures/stage5_{trajectories,diagnostics}.png` |
| Tests and log | `tests/test_stage5.py`, `logs/stage5_tests.log` |

## 1. Candidate A: change-only GBDT

**Feature audit** (definitions in `FEATURES.md`). 111 features: 21 per-row base values x 5 temporal
summaries, 4 ghost statistics, 2 indicators.

| Removed (23) | Why |
|---|---|
| `*__lvl32` (21) | Median of the raw value over the last 32 rows. This is the absolute surface level |
| `radius_missing32` | Share of recent rows where no apex radius can be certified. It depends on how sharp the surface's own features are, and is not referenced to the scan start |
| `ghost_peak96` | Height of the strongest peak of the recent 2-D autocorrelation itself, not of its change. This is the surface's own periodicity |

| Retained (88) | Why |
|---|---|
| `*__d8`, `*__d32`, `*__d96` (63) | Signed change of a recent median against rows 0-95 of the same scan, in reference spreads |
| `*__persist96` (21) | Balance of recent rows above or below 2 reference spreads |
| `ghost_excess32`, `ghost_excess96` | Newly appeared autocorrelation, `max(C_W - C_ref)` |
| `ghost_lag96` | Where the new correlation appeared |
| `pitch_is_5nm` | Permitted pitch conditioning |

**Residual appearance paths, not removable by selecting columns:**
1. Changes are divided by the scan's own reference spread.
2. Trees route missing values, and a missing radius change means "no certifiable radius on this surface".
3. `ghost_lag96` sits at a noisy maximum when nothing has changed.

**Training is GBDT A unchanged:** 150 iterations, depth 3, 8 leaves, 500 rows per leaf, L2 1.0, rate
0.05, Stage 3 row weights, the same five grouped folds, no early stopping or tuning. Trees are trained
on the 88 columns and their split indices mapped back to the 111-vector, so inference is the Stage 3
numpy code (agreement with scikit-learn 1e-15). Tests confirm every split uses a retained feature, and
that randomising or blanking the removed columns changes no output.

## 2. Candidate B: local multiscale change detector

For six channels (apparent log radius, roughness, 10 nm peak curvature, 10-40 nm band energy,
correlation length, trace-retrace decorrelation):

    d_W(t) = median(x[t-W+1 .. t]) - median(x[t-2W+1 .. t-W])        W = 16 and 64 rows
    z      = asinh( (d - c_W(pitch)) / s_W(pitch) )                   c, s: median, 1.4826 MAD on clean fitting rows
    e      = max(z, 0) for the radius (it cannot shrink under dilation), |z| otherwise
    s_W(t) = mean of the two largest family means (radius, morphology, spectral, trace-retrace) / its clean 95th percentile
    x(t)   = max(s_16, s_64);   score(t) = mean of x over the last 8 rows;   p_deg = score / (1 + score)

- **Causal:** both windows hold rows already measured.
- **Missing values:** a window with under 25 % finite values (4 or 16) makes that contrast missing, and a
  window score without any family is missing.
- **Bounded memory:** nothing more than 135 rows back can affect the score (tested). There is no
  reference to the scan start and no absorbing state.
- **Warm-up:** unchanged, rows 0-95 return clean.
- **Classes:** fit-only templates, the mean signed 12-vector over rows onset to onset+127 per class
  and pitch, compared by cosine. Because local evidence fades after a change, the vector of the
  highest score so far is kept, so the final row still carries the class signature.
- **Ghost evidence was left out.** `ghost_excess32/96` are maxima of `C_W - C_ref` against the fixed
  rows 0-95, and the difference of two maxima is not a local comparison. Changing the definition was
  not allowed.

All constants were set a priori. Before freezing, I looked only at fit-only null statistics of the
contrasts (scales non-zero; tails heavy, 99th percentile up to 59 robust spreads at 1 nm/px), which led
to the asinh compression already used by the Stage 2 CUSUM.

## 3. Protocol and selection

1. Froze both candidates and the selection rule (`configs/stage5_candidates.json`) before computing any
   candidate score.
2. Refitted the Stage 2 CUSUM statistics, norms and templates in the same five folds with the unchanged
   Stage 2 code. A refit on all 100 scans reproduces `detector_cusum.json` exactly. OOF threshold 0.786
   (in-sample 0.722).
3. Trained and fitted the candidates (full model and five folds; everything refitted per fold).
4. Ran the OOF comparison and selection, then dev once. Nothing changed afterwards.

**Thresholds:** official rule on each method's OOF peaks of the 20 fitting-clean scans. The baseline's
constants were **fitted externally on all 150 training scans**, so its numbers here are in-sample. The
operating points let k = 0, 1 or 2 clean fitting scans alarm. They are **exploratory, not independent
false-alarm rates**.

**Rule:** compared with the best existing method at k = 1 (GBDT A, chosen from CUSUM-OOF, GBDT A,
GBDT B and Bayes B), a candidate proceeds only if:
- it is at least 20 rows faster at k = 1;
- it is not slower at k = 0 or k = 2;
- it has at most 5 more premature alarms at k = 1.

| Check against GBDT A | A: change-only | B: local |
|---|---|---|
| At least 20 rows faster at k = 1 | **no** (19.9; interval -62 to +21) | no (+182) |
| Not slower at k = 0 | yes (328 v 382) | no |
| Not slower at k = 2 | **no** (251 v 248) | no |
| At most 5 more premature at k = 1 | **no** (15 v 8) | yes |
| **Outcome** | does not proceed | does not proceed |

The rule names A as the candidate to stream (it has the lower k = 1 latency). B was streamed too, as a
check of its implementation.

## 4. Results

### Out of fold, operating points (100 fitting scans; latency mean, valid / premature / missed)
| Method | k = 0 | k = 1 (official rule) | k = 2 | macro-F1 at k = 1 |
|---|---|---|---|---|
| Baseline (external fit, in-sample) | 316 (35/4/41) | 314 (35/6/39) | 310 (36/8/36) | 0.31 |
| CUSUM, OOF | 338 (33/3/44) | 327 (33/4/43) | 299 (39/6/35) | 0.32 |
| GBDT A | 382 (22/0/58) | 262 (42/8/30) | 248 (47/17/16) | 0.33 |
| GBDT B | 380 (24/1/55) | 325 (33/3/44) | 273 (42/11/27) | 0.27 |
| Bayes B | 373 (32/5/43) | 353 (39/6/35) | 279 (47/14/19) | 0.29 |
| **A: change-only** | **328** (35/3/42) | **242** (50/15/15) | 251 (49/20/11) | **0.35** |
| **B: local** | 456 (6/3/71) | 444 (8/3/69) | 398 (18/11/51) | 0.12 |

The NullDetector scores 485. Curves for k = 0 to 5 are in `stage5_diagnostics.png` (left panel). The
curves cross, so no method is uniformly best.

**Paired latency, source-group bootstrap (70 groups), candidate minus method, k = 1:**

| | A: change-only | B: local |
|---|---|---|
| GBDT A | -20 (-62 to +21) | +182 (+131 to +234) |
| CUSUM, OOF | **-85 (-130 to -36)** | +117 (+72 to +169) |
| GBDT B | -83 (-127 to -41) | +119 (+76 to +165) |
| Bayes B | -110 (-154 to -63) | +91 (+50 to +139) |
| Baseline | -72 (-122 to -19) | +130 (+85 to +180) |

**A wins by catching more, not by catching sooner.** Its valid alarms come later than GBDT A's (mean
132 rows, against 87). It misses half as many (15, against 30) and has more premature alarms (15,
against 8).

### By class, out of fold (latency mean; valid / premature / missed)
| Method | Blunting | Fracture | Double tip | Debris |
|---|---|---|---|---|
| CUSUM, OOF | 329 (9/0/11) | 301 (11/1/8) | 362 (4/2/14) | 317 (9/1/10) |
| GBDT A | 213 (14/3/3) | 248 (12/3/5) | 431 (1/1/18) | 157 (15/1/4) |
| A: change-only | 216 (17/2/1) | 255 (10/7/3) | **370 (6/3/11)** | 128 (17/3/0) |
| B: local | 496 (1/0/19) | 399 (3/0/17) | 460 (0/2/18) | 420 (4/1/15) |

Per-class F1 (clean / blunting / fracture / double tip / debris): GBDT A 0.55 / 0.39 / 0.32 / 0.00 /
0.39. A 0.70 / 0.42 / 0.26 / 0.00 / 0.37. B 0.35 / 0.00 / 0.17 / 0.08 / 0.00.

### By pitch, out of fold (false alarms, latency, valid / premature / missed)
| Method | 1 nm/px | 5 nm/px |
|---|---|---|
| CUSUM, OOF | 1/10, 440 (6/1/33) | 0/10, 215 (27/3/10) |
| GBDT A | 1/10, 309 (15/6/19) | 0/10, 216 (27/2/11) |
| A: change-only | 1/10, 315 (20/12/8) | 0/10, **170** (30/3/7) |
| B: local | 0/10, 478 (**0**/0/40) | 1/10, 410 (8/3/29) |

### Generalisation gap (trees)
| | GBDT A | A: change-only |
|---|---|---|
| Weighted log loss, in-sample / OOF | 0.22 / 1.39 | 0.28 / 1.49 |
| Damaged peak above clean peak, in-sample / OOF / dev | 1.00 / 0.89 / 0.65 | 1.00 / 0.91 / 0.71 |

The class prior alone scores 1.39 log loss. In-sample, change-only reaches 87 rows (76 valid) at its OOF
threshold, against 242 out of fold. **Removing levels did not reduce memorisation.**

### Development (25 scans, full models, OOF thresholds)
| Method | False alarms | Latency mean | median | valid / premature / missed | macro-F1 |
|---|---|---|---|---|---|
| NullDetector | 0/5 | 564 | 605 | 0 / 0 / 20 | 0.07 |
| Baseline | 0/5 | 366 | 276 | 7 / 1 / 12 | 0.26 |
| CUSUM, OOF threshold | 1/5 | 330 | 282 | 10 / 0 / 10 | 0.35 |
| CUSUM, Stage 2 threshold | 1/5 | 298 | 278 | 10 / 0 / 10 | 0.35 |
| GBDT A | 1/5 | 308 | 276 | 10 / 0 / 10 | 0.18 |
| GBDT B | 0/5 | 358 | 276 | 7 / 0 / 13 | 0.19 |
| Bayes B | 0/5 | 377 | 285 | 8 / 1 / 11 | 0.26 |
| **A: change-only** | 1/5 | **269** | 188 | 12 / 1 / 7 | 0.28 |
| **B: local** | 0/5 | 482 | 459 | 2 / 1 / 17 | 0.26 |

Paired latency on dev (20 groups): A minus GBDT A -39 (-83 to -2), A minus CUSUM -61 (-133 to +14), B
minus CUSUM +151 (+62 to +255). Macro-F1, A minus CUSUM: -0.06 (-0.28 to +0.16). Per-class and per-pitch
dev tables are in `stage5_comparison.md`. Dev had been viewed in Stages 2-4, has 5 clean scans, and
agrees with the OOF ranking. **It is not independent evidence.**

### Runtime
| One core, ms per row | 1 nm/px | 5 nm/px |
|---|---|---|
| A: change-only (trees alone 0.06) | 3.4 | 8.3 |
| B: local (window medians alone 0.8) | 4.3 | 9.2 |

For comparison (Stage 4): CUSUM 3.4 and 8.4, baseline 1.7 and 7.1. Feature extraction dominates.
Official runner, 4 workers: A 163 s (fit) and 43 s (dev); B 185 s and 48 s. Training A, five folds plus
full model on 4 workers: 26 s. Fitting B: 20 s of window contrasts, then 4 s.

## 5. Scientific diagnostics

| Question | Finding |
|---|---|
| Does change-only learning reduce appearance-dependent false alarms? | **No.** Early-versus-peak rank correlation on the 20 OOF clean scans is 0.80 (GBDT A 0.75). Content drift predicts the peak at 0.77 (0.71). The dev clean scans that fooled GBDT A score the same: `train_091` 0.94 (0.93, alarm in both), `train_013` 0.83 (0.81), `train_120` 0.78 (0.87) |
| Do local contrasts suppress persistent clean drift? | **Yes.** Drift predicts the clean peak at 0.40 (CUSUM 0.54, Bayes B 0.91) and reference roughness not at all (-0.02). `train_123` and `train_069` peak at 0.56 and 0.57, mid-range among the 16 clean scans that peak between 0.46 and 0.60 (the other 4 stay near 0.05). For Bayes B they were the two highest |
| Does either help at 1 nm/px? | **No.** A: 315 rows against 309 for GBDT A (more valid, more premature). B: no valid detection at 1 nm/px |
| Are short and long windows complementary? | **No.** Diagnostic, not a candidate: 64-row window alone 354 rows (25 valid), 16 alone 455 (6), both 444 (8). The short window adds clean-scan peaks without adding detections. Clean peaks of the two windows correlate (0.73) |
| Is gradual blunting harder under local comparisons? | **Yes.** B detects 1 of 20 blunting scans. Synthetic, noise-free, 10 clean spreads of radius at 5 nm/px: peak `p_deg` 0.49 (step), 0.46 (100-row ramp), 0.37 (300-row ramp); CUSUM alarms after 18, 54 and 102 rows |
| Does double tip remain difficult? | **Yes.** A detects 6 of 20 (GBDT A 1, CUSUM 4) with 3 premature, and classifies none as double tip (F1 0). Dev: A 1/5. B: 0/20. Not shown to be impossible: only these features were tried |
| Better evidence or more permissive thresholds? | **Mostly the same evidence for A.** Probability that a damaged scan's post-onset peak beats a clean peak: A 0.91, GBDT A 0.89. Before onset, matched rows: 0.62 and 0.59. A gives up premature alarms for fewer misses; the curves cross. **B has less evidence** (0.62, CUSUM 0.81) |

**Why the local detector fails.** It averages two families after asinh and a 95th-percentile norm, so a
single strong channel can raise the score only so far. A noise-free 30-spread radius jump at 5 nm/px
reaches 0.55, below the threshold 0.584. On clean scans, 928 rows of local fluctuations in several
families reach 0.46-0.60. Accumulation, which CUSUM and the Bayes filter use, is what lifts real damage
above that ceiling; it is also what lets drift in. **Local comparison exchanges one failure for the
other.** Mean evidence around onset (`stage5_diagnostics.png`, right) rises for about 80 rows after
onset and then falls back, as designed, without crossing the threshold on average. Four clean scans
(`train_023, 081, 128, 136`) stay near 0.05: these surfaces barely change locally at all.

**Trajectories** (`stage5_trajectories.png`; log odds above each method's own threshold):
- **Top row, clean scans.** The local score stays flat, within about one log-odds unit below its threshold,
  on all four. CUSUM climbs
  steadily on `train_123` and `train_120`. The trees move together on every clean scan.
- **Damaged scans.** Change-only and GBDT A track each other closely.

## 6. Verification

29 tests. 28 pass in the official environment (255 s). The retraining test needs scikit-learn and
passes in `ml-env` (11 s). Log: `logs/stage5_tests.log`.

| Check | Result |
|---|---|
| Official causality audit (decoy future rows, cuts 60-300) and prefix run, both candidates | pass |
| Official gated runner against cached inference, both candidates, all 125 fit and dev scans | bit-identical |
| Official scoring CLI against reported dev metrics, both candidates | match |
| Streaming against cached on sampled scans; metadata altered; fresh state, interleaved scans | pass |
| A: 88 retained / 23 removed as documented; every split uses a retained feature | pass |
| A: randomising or blanking the removed columns changes no output | pass |
| A: configuration equals GBDT A; fold models reproduce OOF predictions; retraining reproduces trees | pass |
| B: window contrasts against a hand computation; under 25 % finite makes a contrast missing | pass |
| B: all-missing scan gives `p_deg = 0`; warm-up rows clean; pitch and row order checked | pass |
| B: whole-scan offset is not evidence; rows over 135 back cannot change `p_deg` | pass |
| B: a step raises evidence only after it and is then forgotten; radius evidence one-sided | pass |
| B and CUSUM: fold statistics refit with the held-out fold absent reproduce saved values and predictions | exact |
| Folds equal Stage 3; thresholds follow the official rule on OOF peaks; selection follows the frozen rule | pass |
| Stored probabilities valid (in [0, 1], sum 1, `P(clean) = 1 - p_deg`); metrics reproduce | pass |
| Calibration scans refused and absent from every output | pass |
| Stage 2-4 OOF and dev metrics reproduced exactly by the Stage 5 scripts | pass (assertions) |

One test had a bug in the test itself (a path joined with `+`); it was fixed and the suite rerun.

**Checksums:** 2,045 files from Stages 0-4 (cache, configs, models, reports, runs, scripts, `spm`, tests,
logs and the reports of Stages 1-4) unchanged; official environment file list, sizes and times unchanged; upstream package
unchanged.

## 7. Limitations
1. **20 clean fitting scans.** At k = 1 the threshold is the second-highest clean peak; one scan moves
   latency by 20-120 rows, and the curves cross between k = 0, 1 and 2.
2. The 20-row margin is a judgement fixed beforehand. A missed it by 0.14 rows and also failed two other
   checks, so the outcome does not hinge on the margin alone.
3. OOF thresholds pool five fold models and are set on the scans they score.
4. Dev has been examined in four stages.
5. B's constants (windows, two families, 8-row persistence) were fixed a priori and not tuned. The window
   diagnostic shows a 64-row-only variant would do better. Testing that would be a new, post hoc
   candidate, so it was not done.
6. Change features still carry some appearance (section 1). The feature definitions may not be changed.
7. Mostly synthetic surfaces; no real-AFM surfaces in dev.

## 8. Recommendation and decisions for review

**Neither candidate should proceed to final calibration.** Retain the existing models: CUSUM as the
statistical reference, GBDT B as the formal supervised reference (GBDT A supplementary), Bayes B as a
negative result.

The two experiments isolate the limit more sharply than before:
- **Absolute levels are not the cause of the trees' false alarms.** Change features against the scan
  start carry the same appearance and drift information. A detector that avoids it must avoid the
  fixed reference.
- **Avoiding the fixed reference** (B) removes drift sensitivity but leaves too little evidence per
  window at these observation qualities, especially at 1 nm/px and for gradual blunting.

So the remaining gains are likely to come from **observations** that separate sample change from tip
change. Examples are the deferred perpendicular-scan idea, or a direct measure of the tip transfer
function, not a further detector on these channels. Which to try, if any, is your decision. I have
started nothing.

**Decisions for you:**
1. Accept the frozen-rule outcome for A, although it is close on the primary measure (-20 rows, -62 to
   +21) and better at k = 0. I did not relax the rule.
2. Whether a 64-row-only local variant is worth testing as a new, separately frozen candidate. It would
   still trail GBDT A by about 90 rows out of fold.

## 9. Reproduction
Needs the Stage 0 environment and baseline predictions, the Stage 1 splits and cache, and the Stage 2-4
predictions. Candidate A training needs `ml-env/` (Stage 3).

```sh
cd $ROOT
. ./env.sh
export MPLCONFIGDIR=$P/.home/mpl
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python     # official environment
ML=$P/ml-env/bin/python                                      # project ML environment
run() { taskset -c 0-3 nice "$@"; }

run $PY scripts/stage5_cusum_oof.py    > logs/stage5_cusum_oof.log     # CUSUM refitted in the 5 folds
run $ML scripts/stage5_changeonly.py   > logs/stage5_changeonly.log    # candidate A, full + folds
run $PY scripts/stage5_local_fit.py    > logs/stage5_local_fit.log     # candidate B, full + folds
run $PY scripts/stage5_select.py       > logs/stage5_select.log        # OOF comparison, frozen rule
run $PY scripts/stage5_evaluate.py     > logs/stage5_evaluate.log      # dev, once, after selection
run $PY scripts/stage5_diagnostics.py  > logs/stage5_diagnostics.log
run $PY scripts/stage5_plots.py        > logs/stage5_plots.log
run $PY scripts/stage5_stream.py       > logs/stage5_stream.log        # official runner, about 8 min
run $PY -m unittest -v tests.test_stage5 > logs/stage5_tests.log 2>&1
```
