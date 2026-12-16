# Geometric onset rule and end-of-scan typing for AFM tip degradation

A standalone detector for Challenge 3.10 ("Stage 6A + Stage 10") and two components proposed for TipGuard. **The
combination with TipGuard has not been evaluated.** To implement it, follow
[INTEGRATION_TASK.md](INTEGRATION_TASK.md).

> This folder reports results on the public validation set, which TipGuard reserves for one locked evaluation.
> Choosing a method after reading them is exposure to that set; state this in any later report.

## Problem

A scan arrives as 1024 lines (trace and retrace, 1024 heights in nm, 1 or 5 nm/px). From an unknown line `y0` the tip
may degrade by gradual blunting (class 1), abrupt fracture (2), double tip (3) or debris pickup (4); class 0 is clean.
`step(y, trace, retrace)` returns `(p_deg, class_probs[5])` and may use lines 0..y only.

Onset is the first line with `p_deg ≥ τ`. Latency is `t − y0`, or `1024 − y0` if premature or missed. The class is 0
without an alarm, else the argmax of `class_probs[1:]` **on the last line**. τ is the smallest threshold with
clean-scan false-alarm rate (FAR) at most 5 %, officially on the pooled 30 train and 10 validation clean scans.

## Method

Our learned detector fuses two gradient-boosted tree models and a CUSUM ([reports/METHODS.md](reports/METHODS.md)).
Only the two parts below are proposed for TipGuard.

### Geometric rule

For the simulator's nominal cone (half-angle 15°) on a static surface, the noise-free image is a maximum of translated
cones and cannot rise by more than `pitch·cot 15°` between adjacent lines.

```
G(t) = max_x min(ΔH_trace(t,x), ΔH_retrace(t,x)) − pitch·cot 15°
p(t) = max(p_base(t), 0.999)  if G(t) > 2 nm,  else p_base(t)
```

It is causal and has no fitted parameter. It cannot detect gradual blunting or undo an earlier premature alarm. A real
sample change or line jump above 2 nm would also fire it.

### End-of-scan typing

At the last line all lines have been seen, so a function of them written there is causal. For an alarmed scan:

1. Change line `k`: the first line with `G > 2 nm`; otherwise, with `e_t = clip(logit p_t, −8, 8)`, `n1` lines in
   `[96, k)` and `n2` in `[k, 1024)`, the maximiser of `sqrt(n1·n2/(n1+n2))·(mean e[k:] − mean e[96:k])` over `k` up
   to the first alarm.
2. 34 descriptors around `k`: clipped robust shifts `(median − b)/σ` of ten line statistics just after `k` and at the
   end of the scan (`b`, `σ` from the 256 lines before `k`), rise fraction (step or ramp), radius trend,
   geometric-alarm size, and new autocorrelation peaks (double tip).
3. `π = softmax(F(descriptors))`, `F` a depth-3 boosted-tree model over classes 1–4; write `class_probs = (1 − p,
   p·π)` on the last line. `p_deg` is unchanged.

Full definitions: [reports/stage10_formulation.md](reports/stage10_formulation.md). The adopted model also takes our
detector's class mix; the **portable** model (`models/stage10_portable.json`) uses descriptors only.

## Results

"Stage 7" rows (baseline, BO fusion, 6A) are validation runs with method and τ fixed beforehand. "6A + Stage 10" is
**post-validation**; its `p_deg`, hence its detection columns, equal 6A's.

<!-- table:validation -->
| Method | τ | Mean latency | Median latency | FAR [Wilson 95 %] | valid / premature / missed | exact onset | macro-F1 [95 %] |
|---|---|---|---|---|---|---|---|
| Official baseline | 0.4865 | 278.3 | 176.5 | 1/10 (10 %) [2, 40] | 17 / 1 / 22 | 0 | 0.250 [0.145, 0.357] |
| BO fusion (5B) | 0.2511 | 233.7 | 162.5 | 1/10 (10 %) [2, 40] | 24 / 3 / 13 | 0 | 0.361 (not computed) |
| Stage 6A | 0.2511 | 157.5 | 106.0 | 1/10 (10 %) [2, 40] | 30 / 3 / 7 | 11 | 0.456 [0.312, 0.581] |
| Stage 6A + Stage 10 | 0.2511 | 157.5 | 106.0 | 1/10 (10 %) [2, 40] | 30 / 3 / 7 | 11 | 0.576 [0.431, 0.699] |
<!-- /table -->

* Latency, paired: 6A − baseline −120.8 lines, 95 % CI [−194.9, −54.9].
* Typing: 6A + Stage 10 − 6A macro-F1 +0.120, CI [−0.054, +0.301]. **Not resolved by 50 scans.** Per-class F1, 6A →
  with typing: blunting 0.381 → 0.667, fracture 0.286 → 0.267, double tip 0.476 → 0.588, debris 0.444 → 0.667.
* Ablation (post-validation): of the 120.8 lines, the geometric rule accounts for 81.8 [32.5, 144.4], fixed-weight
  fusion 33.2 [−9.7, 79.1], Bayesian-optimised weights 5.9 [−2.1, 13.0]. Only the rule's share is clearly non-zero.
* Pooled calibration leaves 6A's τ at 0.251134925586616. **A 5 % pooled empirical rate does not guarantee 5 % on
  unseen scans:** 2 of 20 held-out clean scans alarm, and 13–29 % of fresh simulated clean scans did in earlier
  stages.

**Synthetic audit of typing.** On 600 new scans, evaluated after the model was frozen on a separate 480-scan selection
set, macro-F1 rose from 0.438 to 0.600 (+0.161 [+0.126, +0.197]; the pre-declared rule, gain at least 0.03 with CI
above 0, passed). The gain comes from the descriptors; the estimated change line alone adds +0.006 [−0.017, +0.029].
On real-derived scenes correct typing rose only from 29 % to 43 % of 14 detected scans. Missed scans stay "clean";
with these alarms, perfect typing would reach about 0.82.

More tables, figures and in-sample status: [reports/RESULTS.md](reports/RESULTS.md).

**Do not repeat** (none adopted): Bayesian sequential filtering, local-window detection, risk-aware weight search,
counterfactual augmentation of our models, and blind max-type double-tip testing. Outcomes are in
[reports/RESULTS.md](reports/RESULTS.md).

## Proposed combination with TipGuard

Keep TipGuard's bagD ensemble and CUSUM unchanged, add the geometric rule, and replace the placeholder class
probabilities with a typing model retrained on the combined streams. No Bayesian-optimised fusion: we have no evidence
that it helps.

```
line t ─┬─> TipGuard bagD + CUSUM ──> p_tg ─┐
        ├─> GeometricMonitor ───────> G ────┴─> p_deg = max(p_tg, 0.999·[G > 2])
        └─> RowEvidence ──> (last line, if p_deg ever ≥ τ) change line, descriptors ──> class_probs
```

`p_tg = S/(S+10)` stays below 0.9973 (`S` grows by at most 4 on each of 921 lines), so 0.999 always exceeds it. Check
before calibrating: if a clean calibration scan has `G > 2`, τ rises to about 0.999 and disables TipGuard. `p_tg` can
also return to 0 after an alarm, which would zero `p·π`; the code therefore weights the class vector by `max(p,
0.001)`.

TipGuard's switch scenes stitch surfaces before imaging, so the bound predicts no firing there. This is untested.

## Integration

| Interface | Contract |
|---|---|
| `TipGuardDetector(scan_info, bundle)`, `../../src/models/tipguard.py` | `step(y, trace, retrace) -> (p_deg, probs)` |
| `GeometricMonitor(pitch).step(trace, retrace)`, `spm/geometric.py` | returns `G`; lines in order |
| `apply(p, q, g)`, `spm/geometric.py` | changes output only if `g > 2` |
| `RowEvidence(pitch).step(trace, retrace)`, `spm/classify.py` | per-line evidence; `.G` |
| `change_point(p_deg, G, tau, "geo_shift_bounded")` | change line, or −1 without alarm |
| `descriptors(ev, k)`, `TypeModel(spec).predict(x)` | 34 values; probabilities for classes 1–4 |
| `CombinedDetector`, `FromEnvironment`, `integration/combined.py` | the combination, official interface |

`tipguard_bagD.pkl` is in neither repository; build it with `../../experiments/exp21_freeze/freeze.py`. Run anything
that loads it with TipGuard's `.venv` (the official environment has no scikit-learn). From the TipGuard root:

```python
import json, sys
sys.path[:0] = [".", "contrib/stage6a_stage10"]
from integration.combined import CombinedDetector
from src.models.tipguard import load_bundle

bundle = load_bundle("data/processed/final/tipguard_bagD.pkl")
typing = json.load(open("contrib/stage6a_stage10/models/stage10_portable.json"))
det = CombinedDetector(scan_info, bundle)                # detection only, for calibration
det = CombinedDetector(scan_info, bundle, typing, tau)   # with typing
p_deg, class_probs = det.step(y, trace[y], retrace[y])   # y = 0..1023 in order
```

**Calibration.** For method selection, take `τ = evaluation.metrics.calibrate_threshold(clean_peaks, 0.05)` from the
maximum `p_deg` of each clean synthetic scan (or clean scans of the training folds); never from validation. For
submission only, after everything is frozen and with the owner's approval, pool train and validation clean scans:

```sh
export PYTHONPATH=$PWD:$PWD/contrib/stage6a_stage10
export TIPGUARD_BUNDLE=$PWD/data/processed/final/tipguard_bagD.pkl
OFF=data/raw/tip_degradation_dataset
for S in train val; do .venv/bin/python $OFF/code/evaluation/score.py run \
  --detector integration.combined:FromEnvironment --manifest $OFF/data/gated/$S/manifest.json \
  --scans $OFF/data/gated/$S --out runs/comb_$S --workers 4; done
.venv/bin/python $OFF/code/evaluation/score.py calibrate \
  --pred runs/comb_train --labels $OFF/data/release/train/manifest_train.json \
  --pred runs/comb_val   --labels $OFF/data/release/val/manifest_val.json
```

`TIPGUARD_TAU` unset gives detection only. Set it to the printed τ and rerun for classes. A τ from training scans
alone is a development threshold, not this calibration.

**Retraining the typing model** (its change line depends on `p_deg` and τ):

```sh
export PYTHONPATH=$PWD:$PWD/contrib/stage6a_stage10
export TIPGUARD_BUNDLE=$PWD/data/processed/final/tipguard_bagD.pkl
.venv/bin/python contrib/stage6a_stage10/integration/retrain_typing.py \
  --bundle $TIPGUARD_BUNDLE --tau <development τ> --entropy <new integer> --out typing_combined.json
export TIPGUARD_TYPING=$PWD/typing_combined.json
```

## Remaining experiments

Compare (1) official baseline, (2) our standalone, (3) frozen bagD, (4) bagD + rule, (5) bagD + rule + typing on fresh
synthetic data with separate training, selection, calibration and final audit sets, split by surface. Adopt, judged on
the final audit:

* **rule:** no additional clean alarm (including switch scenes), no additional premature alarm, lower mean latency
  with a 95 % CI below 0;
* **typing:** identical `p_deg`, and macro-F1 at least 0.03 above **TipGuard's exp11 classifier** with CI above 0.

Priorities: false alarms on new negatives, premature alarms, double tip (52 of 120 audit scans missed), fracture
typing (2 of 10 correct on validation).

## Reproducing

From the TipGuard root, with the official dataset unpacked as in its README:

```sh
cd contrib/stage6a_stage10
ln -s ../../data/raw/tip_degradation_dataset upstream
sh upstream/setup_env.sh python -c "print('ok')"
PY=$PWD/upstream/.afm-runtime/afm-challenge-310/bin/python   # numpy 2.5.5 is required
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1
$PY -m unittest tests/test_contrib.py
TIPGUARD_ROOT=$PWD/../.. $PY -m unittest tests/test_integration.py   # stand-in model, mechanics only
$PY upstream/code/evaluation/score.py run --detector spm.classify:RetrospectiveClassifierDetector \
  --manifest upstream/data/gated/train/manifest.json --scans upstream/data/gated/train --out runs/ours --workers 4
```

The last command runs our trained standalone detector; on official train it is partly in-sample.

**Anything that overwrites models, frozen configurations or reports must run in a separate copy** of this folder,
never here. Commands, runtimes and what cannot be rebuilt: [reports/REPRODUCE.md](reports/REPRODUCE.md).

Layout: `spm/` run-time code; `models/`, `configs/` trained artifacts and frozen protocols; `integration/`,
`scripts/`, `tests/`, `tools/`; `reports/` results and [stage reports](reports/stages/). `MANIFEST.json` lists files
whose machine paths were replaced; because of that, `configs/stage7_frozen.json` no longer matches the hash of
`configs/stage6_frozen.json`.

## Status and limitations

Verified: the standalone detector (streaming, causality audit), typing `p_deg` identity, and the integration mechanics
with a stand-in model. Not tested: anything about the combination's accuracy. There are only 10 clean validation
scans; the rule relies on the simulator's imaging model; typing was trained on analytic synthetic surfaces and chosen
after validation had been seen; descriptor groups were not ablated; no radius or surface reconstruction is provided.
Before submission: freeze one method and τ, check runtime and packaging in the official runner, and confirm the
organisers' position on synthetic training data.
