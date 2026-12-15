# TipGuard documentation

Start with **methodology** to understand what we built and why, then **reproducibility** to rebuild any result.

| Document | What it contains |
|---|---|
| [methodology.md](methodology.md) | Design and reasoning: problem framing, architecture, simulated training, hyperparameter selection, the observability finding, physical validation, negative results, limitations |
| [reproducibility.md](reproducibility.md) | Step-by-step commands for every data product and experiment (EXP00–EXP21), dependencies, seeds, runtimes, known gaps |
| [experiment_log.md](experiment_log.md) | Chronological log of every experiment: hypothesis, method, metrics with CIs, observations, threats to validity, corrections |
| [leaderboard.md](leaderboard.md) | Auto-generated table of all methods under the shared CV protocol (`src/evaluation/cv_eval.py`) |
| [scoring_protocol.md](scoring_protocol.md) | How the official scorer works, with line references into the official code: latency, FAR, τ calibration, F1, RMSE |
| [challenge.md](challenge.md) | Verified challenge requirements, judging criteria, open questions |
| [dataset_analysis.md](dataset_analysis.md) | Data format, composition, labels, simulator, limitations |
| [literature_review.md](literature_review.md) | Related work with verified references; systematic prior-art searches and safe novelty wording |
| [lit_search/](lit_search/) | Search logs and scripts behind the literature review |
| [research_plan.md](research_plan.md) | The original hypotheses and plan (kept for transparency; superseded by the log) |
| [team_progress.md](team_progress.md) | Track-by-track status table of the research |

## Conventions

- **Experiment IDs:** `EXP-20261215-NN` in the log corresponds to `experiments/expNN_*/`.
- **Numbers:** unless stated otherwise, results are 5-fold CV on the 150 official training scans using the official metric functions, with paired bootstrap 95 % CIs (2000 resamples, seed 20261215). Differences below ~65 lines are within noise.
- **Simulation evidence** (synthetic scenarios, matched twins) is labelled as such and is not a claim about physical instruments.
