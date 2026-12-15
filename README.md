# TipGuard — Online SPM Tip-Degradation Detection

**Team MicroMind** · Machine Learning for Microscopy Hackathon 3 (15–17 Dec 2026)
**Challenge 3.10 — SPM Tip Degradation Detection** (organizer: Mohtadin Hashemi, Auburn University)

TipGuard streams an AFM scan one line at a time and aims to:

1. **detect** tip-degradation onset as few lines after it happens as possible, at a false-alarm rate ≤ 5 % on clean scans;
2. **classify** the event: gradual blunting, abrupt fracture, double/multi-tip, or debris pickup;
3. **reconstruct** the post-onset tip (effective apex radius per line) and a deconvolved surface.

> Status: **Phase 1–2 complete** (repository, environments, dataset verified, official harness smoke-tested).
> No detection model has been trained yet. See [docs/team_progress.md](docs/team_progress.md).

## Repository layout

```
├── configs/                 # experiment configs (YAML)
├── data/
│   ├── raw/                 # official package (read-only, git-ignored)
│   └── processed/           # derived data, predictions (git-ignored)
├── docs/                    # challenge spec, dataset analysis, literature, plan, logs
├── experiments/             # experiment scripts / run definitions
├── notebooks/               # exploratory notebooks
├── results/{figures,metrics}/   # outputs (git-ignored except small summaries)
├── src/
│   ├── paths.py             # canonical paths + access to official code
│   ├── preprocessing/       # causal per-line levelling etc.
│   ├── features/            # per-line physics features
│   ├── models/              # detectors (must follow the official step() contract)
│   └── evaluation/          # wrappers around the official scorer
└── tests/                   # pytest suite
```

## Setup (macOS Apple Silicon tested; Linux should work)

### 1. Get the official dataset (1.68 GB)

```bash
cd data/raw
curl -L -o tip_degradation_dataset.zip \
  "https://auburn.box.com/shared/static/zx0ykai4grtyyp7w9atx21nwoxdhcuyn.zip"
shasum -a 256 tip_degradation_dataset.zip
# expect 962f873abf9696b8af63c8aa5ceef7ff21cec3f2430fc8281c564f350a977fd8
mkdir tip_degradation_dataset && unzip -q tip_degradation_dataset.zip -d tip_degradation_dataset
```

### 2. Official environment (used for scoring parity)

```bash
cd data/raw/tip_degradation_dataset
sh setup_env.sh                                            # micromamba + CPython 3.12.16, local only
sh setup_env.sh python -m unittest discover -s code/tests  # 94 tests should pass
```

This creates `.afm-runtime/` inside the package folder. It does not touch the system Python.

### 3. Project environment (analysis and modelling)

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt     # or requirements-lock.txt for exact versions
.venv/bin/python -m pytest -q tests
```

Core versions (NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, cryptography 48.0.1) match the official environment.
XGBoost is deferred: its macOS wheel needs a system `libomp` (Homebrew). We use scikit-learn's `HistGradientBoostingClassifier` instead.

## Running the official baseline

```bash
cd data/raw/tip_degradation_dataset
sh setup_env.sh python code/evaluation/score.py run \
  --detector evaluation.baseline:BaselineDetector \
  --manifest data/gated/val/manifest.json --scans data/gated/val \
  --out ../../processed/pred_baseline_val --workers 4
```

Then run `calibrate` (pooled train + val clean scans) and `score`. See the package `README.md` and [docs/challenge.md](docs/challenge.md).

## Ground rules

- **Causality:** `step(y, …)` may use only lines `0…y`. No full-image normalisation. Detectors must be deterministic (the official audit replays scans with decoy future lines).
- **Evaluation honesty:** report latency **with** FAR, premature and missed counts. τ is calibrated only as the official protocol prescribes.
- **No leakage:** splits are by scan. Base surfaces are already disjoint across official splits. The hidden test is never used for anything except the final submission.
- **No data, keys or large outputs in git.** See `.gitignore` and `.env.example`.

## Documentation

| Doc | Contents |
|---|---|
| [docs/challenge.md](docs/challenge.md) | Verified requirements, scoring code semantics, open questions |
| [docs/dataset_analysis.md](docs/dataset_analysis.md) | Data format, composition, labels, emulator, limitations |
| [docs/literature_review.md](docs/literature_review.md) | Related work with verified links |
| [docs/research_plan.md](docs/research_plan.md) | Hypotheses, baselines, experiments, risks |
| [docs/experiment_log.md](docs/experiment_log.md) | Reproducible experiment log |
| [docs/team_progress.md](docs/team_progress.md) | Task status and integration points |

## Data attribution

Some base topographies come from [`Heath-AFM-Lab/afMLevel-data`](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) (CC-BY-4.0). Per-image attributions are in the package's `attribution.json` files. The simulator, scorer and baseline are provided by the challenge organizers.
