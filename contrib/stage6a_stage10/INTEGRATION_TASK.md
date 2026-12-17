# Task: evaluate TipGuard + geometric rule + end-of-scan typing

You are working at the TipGuard repository root. A collaborator contributed `contrib/stage6a_stage10/` (called `C/`
below). Decide, with evidence, whether to add its geometric onset rule and its typing model to the frozen bagD
detector. Read first:

* `C/README.md`, `C/integration/combined.py`, `C/integration/retrain_typing.py`
* `C/spm/geometric.py`, `C/spm/classify.py`, `C/scripts/stage10_common.py`
* `src/models/tipguard.py`, `src/models/classifier.py`
* `experiments/exp05_classify/run.py`, `experiments/exp11_cls_on_exp09/run.py`
* `experiments/exp14_switch/generate.py`, `experiments/exp21_freeze/freeze.py`

## Rules

1. Do not retrain or modify bagD, its CUSUM, `k`, clip or `s0`. Do not edit `C/spm/`.
2. No fusion with our models and no Bayesian optimisation.
3. Do not retry Bayesian filtering, local-window detection, risk-aware weight search, counterfactual augmentation of
   our models, or blind max-type double-tip testing.
4. Do not read official validation or hidden-test data. `C/README.md` shows validation results for our method; do not
   use them for choices, and state that the combination was proposed after they were seen.
5. Write and hash the protocol before evaluating. Do not relax a failed criterion.
6. Put new work in a new experiment folder. Anything that would overwrite a trained model, frozen file or report runs
   in a separate copy (`C/reports/REPRODUCE.md`).

## Data

Four synthetic sets with disjoint surfaces and seeds:

| Set | Use |
|---|---|
| training | fit typing models |
| selection | choose candidates |
| calibration | τ per detector by the official 5 % rule, at least 100 clean scans |
| final audit | one evaluation of frozen choices, and the only source of adoption intervals; generate after freezing |

`stage10_common.design("train" | "selection" | "audit")` builds surfaces and scan seeds (with `C` and `C/scripts` on
`PYTHONPATH`) once `SPEC["synthetic"]["entropy"]` is set to a new value (`selection` and `audit` include clean scans).
Use a further value for calibration. You need to write the driver for the last three sets.

## Steps

**0. Setup.** Build `data/processed/final/tipguard_bagD.pkl` with exp21 if absent. Run the two tests in `C/README.md`.
Repeat `C/tests/test_integration.py`'s checks with the real bundle in your own test: identical `p_deg` where `G ≤ 2`,
`max(p, 0.999)` where `G > 2`, `p_deg` unchanged by typing, causality audit passes. Use `.venv` for anything that
loads the bundle. Report ms per line.

**1. Gate the rule first.** Compute `spm.geometric.g_series` on official-train clean scans and on clean-tip synthetic
negatives: at least 100 fresh scans, sparse scenes, and switch scenes (category, reseed, height step). Expected: no
line with `G > 2`. If a clean-tip scan fires and it is not a pipeline error, drop the rule. Do not raise the margin.

**2. Detection.** Arms: `evaluation.baseline:BaselineDetector`, `spm.geometric:GeometricFusionDetector` (our
standalone), `TipGuardDetector`, and `integration.combined:FromEnvironment` with `TIPGUARD_TAU` unset (bagD + rule).
Set each τ on the calibration set. Freeze the arms, then evaluate on the final audit. Report clean alarms,
premature/valid/missed, mean and median penalised latency, and double tip separately. Adopt the rule only if it adds
no clean or premature alarm and lowers mean latency with a 95 % interval below 0.

**3. Typing**, on the streams of the detector chosen in step 2, all models at the same τ and `p_deg`.

* **Comparator: TipGuard's actual classifier**, not the placeholder probabilities: `ClassAccumulator(pitch).update(y,
  trace, retrace)` on every line, `.descriptors(trigger_line)`, then `TypeClassifier` (LR) or exp05's HGB variant,
  applied at the trigger line as in exp11. No fitted model is saved, so fit both on your training set with exp05's
  lags. Also report the published fold-trained version on official train (out-of-fold).
* **Candidates:** (a) `C/models/stage10_portable.json`; (b) a model from `retrain_typing.py` with a new `--entropy`;
  (c) model (b) with the change line set to the first alarm.
* Choose one candidate and the comparator variant on the selection set. Freeze both, generate the typing final audit
  set and evaluate once. Adopt only if the candidate beats the comparator by at least 0.03 macro-F1 with a
  surface-grouped 95 % interval above 0. Do not reselect afterwards.

Report per-class F1, confusion matrices, accuracy among detected scans, and fracture and double tip. Use a newly
seeded audit set for this step: step 2's audit decided which detector it runs on.

**4. Report** all arms, negative findings, what remains unverified and a recommendation. Label official-train figures
as in-sample or out-of-fold.

## Calibration scope

τ from the synthetic calibration set, or training folds, is for development. The official submission threshold pools
30 train and 10 validation clean scans (`C/README.md`, "Calibration"). It reads validation: do not run it or submit
without your user's explicit approval.

Effort: steps 0–1 take minutes; full-size typing retraining about an hour of CPU (`--surfaces-per-cell 2` for a smoke
test). Reuse TipGuard's cached sets only where they were not used to train or select bagD.
