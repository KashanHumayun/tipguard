# TipGuard: online, observability-aware detection of AFM/SPM tip degradation

**Team MicroMind** · Machine Learning for Microscopy Hackathon 3 (15–17 Dec 2026) · **Challenge 3.10: SPM Tip Degradation Detection**
(challenge, simulator, scorer and baseline by the organizers; Mohtadin Hashemi, Auburn University)

TipGuard watches an AFM scan **one line at a time** and raises an alarm as soon as the probe tip has degraded: gradual blunting, abrupt fracture, a double tip, or debris pickup. It does this with a strictly causal detector that never looks at future lines, while keeping false alarms on healthy scans within the challenge's 5 % budget.

<p align="center"><i>line y → causal physics features + one-sided tip-radius bounds → averaged evidence of 9 models → one CUSUM → p_deg(y)</i></p>

## Results so far (official train, 5-fold CV, official metric code)

| | Official baseline | **TipGuard (final, "bagD")** |
|---|---|---|
| Mean / median detection latency (lines) | 321.2 / 232 | **162.0 / 50.5** |
| Δ mean latency vs baseline [95 % CI] | – | **−159 [−202, −121]** |
| False alarms on clean scans | 2 / 30 | 2 / 30 |
| Degraded scans: valid / premature / missed | 50 / 13 / 57 | 90 / 13 / 17 |
| Type classification, macro-F1 (bagD detections + LR classifier, EXP22) | 0.289 | 0.519 [0.442, 0.588] |
| Radius RMSE, classes 1-2 (nm, E5, EXP22) | 11.17 | 8.40 |
| Surface RMSE, degraded analytic scans (nm, E5, EXP22) | 3.22 | 2.92 |

Latency follows the official definition. Premature and missed detections cost `1024 − onset` lines. The official validation split has **not** been used yet; it is reserved for one locked evaluation of the frozen model. Numbers are from training-set cross-validation with a per-fold threshold. Differences below ~65 lines are within noise on 150 scans. All experiments, including negative ones, are in [docs/experiment_log.md](docs/experiment_log.md).

## What we found (simulation evidence unless stated)

1. **The detector responds to the tip, not the sample.** On matched twins (the same surface scanned with a healthy and a degraded tip), detection rises monotonically with physical severity. Some double tips are **physically invisible**; whether a double tip is visible is set by the height difference between its apexes relative to the surface relief (EXP12).
2. **Most remaining false alarms come from a specific, explainable confusion.** When the scene stops containing sharp features, the one-sided upper bound on the apex radius loosens, and "cannot certify a sharp tip" gets read as "blunt tip". Fresh controlled scenarios confirm it: a healthy tip scanning into a sparser region alarms in ~60 % of cases in all earlier models (EXP17, EXP18).
3. **That evidence is genuinely ambiguous.** Real blunting also erases certifiable sharpness (informative fraction 0.98 → 0.75 after onset), so hand-coded gates that ignore it hurt detection (EXP18a). Training on scenes whose informativeness changes for reasons *other than* the tip removes much of the confusion. The final detector has 27 fewer healthy-tip false alarms (p = 1.5·10⁻⁸) and 16 fewer premature alarms (p = 3·10⁻⁴) on fresh scenarios, at no cost on the official data (EXP18c, EXP20).

Details and the reasoning behind every design choice: **[docs/methodology.md](docs/methodology.md)**.

## Quick start

### 1. Get the official dataset (1.68 GB; not redistributed here)

```bash
cd data/raw
curl -L -o tip_degradation_dataset.zip \
  "https://auburn.box.com/shared/static/zx0ykai4grtyyp7w9atx21nwoxdhcuyn.zip"
shasum -a 256 tip_degradation_dataset.zip
# expect 962f873abf9696b8af63c8aa5ceef7ff21cec3f2430fc8281c564f350a977fd8
mkdir tip_degradation_dataset && unzip -q tip_degradation_dataset.zip -d tip_degradation_dataset
```

### 2. Environments

**Project environment** (all our code). Requires [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt   # exact versions; requirements.txt = loose
PYTHONPATH=. .venv/bin/python -m pytest -q tests                      # 49 passed, 4 xfailed (documented negatives)
```

**Official environment** (scoring parity; optional). It creates `.afm-runtime/` inside the package and does not touch the system Python:

```bash
cd data/raw/tip_degradation_dataset
sh setup_env.sh
sh setup_env.sh python -m unittest discover -s code/tests   # 94 tests pass
```

Core versions (NumPy 2.5.5, SciPy 1.18.1) match the official environment. We use scikit-learn's `HistGradientBoostingClassifier` rather than XGBoost, because the XGBoost macOS wheel needs a system-wide `libomp`.

### 3. Reproduce

Every experiment, data product and model can be rebuilt from scripts in this repo. The step-by-step guide with commands, dependencies, seeds and runtimes is **[docs/reproducibility.md](docs/reproducibility.md)**. The final detector bundle is rebuilt and verified by `experiments/exp21_freeze/freeze.py`, which runs the official causality audit and an online-vs-offline equality check.

### 4. Use the detector (official contract)

```python
from src.models.tipguard import TipGuardDetector, load_bundle
bundle = load_bundle("data/processed/final/tipguard_bagD.pkl")   # built by experiments/exp21_freeze/freeze.py
det = TipGuardDetector(scan_info, bundle)    # scan_info: public fields (pixel_size_nm, nominal_R0_nm, ...)
for y in range(n_lines):
    p_deg, class_probs = det.step(y, trace[y], retrace[y])   # uses lines 0..y only
```

The full bundle `data/processed/final/tipguard_full.pkl` (built by `experiments/exp22_integrate/build_full.py`) adds the LR type classifier (class vector at the last line) and E5 `finalize()` reconstruction (`tip_radius_per_line`, `surface`); p_deg is unchanged. Official CLIs can use `--detector src.models.tipguard:make_detector`. The single locked validation run (`experiments/exp23_final/val_once.py`) and the blind-test wrapper are prepared but have not been run.

## Repository layout

```
├── src/
│   ├── paths.py                  canonical paths; access to the official code
│   ├── preprocessing/            .afmr decode cache; simulator-based synthetic scans (bit-exact)
│   ├── features/                 causal per-line features, reference stats, tip bounds, ghost trackers
│   ├── models/                   tipguard.py (final), learned_detector.py, D3, classifier, reconstruction
│   └── evaluation/cv_eval.py     shared CV harness, paired bootstrap, leaderboard
├── experiments/exp00…exp23/      one folder per experiment: scripts, config, REPORT.md, run logs
├── configs/cv_folds_train.json   frozen CV folds (stratified by class × pitch)
├── tests/                        causality and unit tests
├── docs/                         documentation (start at docs/README.md)
├── data/{raw,processed}/         official package and derived data (git-ignored)
└── results/{metrics,figures}/    outputs (git-ignored; regenerated by the scripts)
```

## Evaluation protocol and integrity

- **Causality:** `step(y, …)` uses lines `0…y` only. The official `audit_causality` (replays with decoy future lines) passes for our detectors.
- **One protocol for every method:** 5-fold CV on the 150 official train scans, with folds frozen in `configs/cv_folds_train.json`. The threshold τ per fold comes from the training-fold clean scans using the official rule. Trained methods use nested calibration. Paired bootstrap CIs (2000 resamples, seed 20261215).
- **No selection on official data for synthetic-trained models:** hyperparameters (CUSUM k) are chosen on a pre-declared synthetic selection set (synthB, 500 scans).
- **Validation untouched** until one final locked evaluation. The hidden test is never accessed.
- **Simulation ≠ instrument:** robustness results on simulated scenarios are simulation evidence, not real-instrument validation.
- **Prior art:** each ingredient (outer-bound tip estimation, certainty maps, sequential change detection with missing data) has precedent. See [docs/literature_review.md](docs/literature_review.md). We make no novelty claim beyond what that systematic search supports.

## Documentation

See **[docs/README.md](docs/README.md)** for the full index: methodology, reproducibility, experiment log, leaderboard, scoring protocol, dataset analysis, literature review.

## Limitations

- **Double tips** remain the weakest class (≈ 14 of 30 detected). Part of this is physical: some are not observable at all.
- The clean-scan false-alarm tail is set mostly by real-AFM-derived scenes (a sim-to-real gap). Training uses simulated scans only.
- The robustness gains are measured on simulated scenarios from the same generator family used for training.

## Data and code attribution

The challenge package (simulator, scorer, baseline, data) is by the Challenge 3.10 organizers. Some base topographies come from [`Heath-AFM-Lab/afMLevel-data`](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) (CC-BY-4.0); per-image attributions are in the package's `attribution.json` files. The dataset is not redistributed in this repository.
