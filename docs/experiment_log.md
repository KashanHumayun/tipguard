# Experiment Log — TipGuard (Challenge 3.10)

Rules for every entry:

- One entry per run or coherent group of runs. Never edit past results; add a new entry instead.
- Only report numbers that were actually produced by code in this repo. Link the config and the metrics file.
- Report detection delay **together with** false-alarm rate and missed-event rate. A delay figure alone is meaningless.
- State the split explicitly. Reserved validation and grading images are never used for training or tuning.
- Every detector must be causal: at line *t*, only lines ≤ *t* (plus any requested perpendicular scans taken before *t*) may be used.

---

## Template

```markdown
### EXP-YYYYMMDD-NN — <short title>

- **Date:** YYYY-MM-DD
- **Author:** <name>
- **Git commit:** <hash> (working tree clean? yes/no)
- **Hypothesis:** <what we expect, and why>
- **Method:** <features / detector / classifier; link to code path>
- **Dataset split:** <train/dev source-image IDs or split file; grouping key used to prevent leakage>
- **Configuration:** `configs/<file>.yaml`
- **Random seed(s):** <e.g. 0, 1, 2>
- **Metrics:**
  | Metric | Value | Notes |
  |---|---|---|
  | Detection rate (recall of onsets) | | |
  | Missed-event rate | | |
  | False-alarm rate (per image / per 1000 clean lines) | | |
  | Mean delay (lines) | | detected events only |
  | Median delay (lines) | | detected events only |
  | Official score (if available) | | from official evaluator |
  | Type classification macro-F1 | | |
  | Tip reconstruction error | | metric as defined by evaluator |
  | Latency per line (ms) | | hardware: M5 MacBook Air |
  | Extra acquisition cost (perpendicular lines) | | |
- **Results:** `results/metrics/<file>.json`, figures in `results/figures/`
- **Observations:**
- **Limitations / threats to validity:**
- **Next action:**
```

---

## Entries

_No experiments run yet. Phase 1–2 (setup, dataset and emulator inspection) only._
