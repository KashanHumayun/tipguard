# Team Progress — MicroMind / TipGuard

_Updated 2026-12-15._

## Completed (Phase 1–2)

- [x] Repository scaffold, git initialised (local only, nothing pushed), `.gitignore` covering data, secrets and outputs, `.env.example`
- [x] Official dataset downloaded; SHA-256 verified; ZIP audited (no unsafe paths or symlinks); extracted read-only
- [x] Official environment (`setup_env.sh`, CPython 3.12.16) built on macOS arm64; **94/94 official tests pass**; causality-break negative control fails as designed
- [x] Gated streaming smoke test with the official baseline (2 val scans, ≈ 4 ms/line)
- [x] Digital twin smoke test (5 classes + 90° rescan)
- [x] Project venv (`.venv`, Python 3.12.13) with core versions matching the official env; `tests/test_environment.py` (3 tests pass)
- [x] Docs: challenge, dataset analysis, literature review, research plan, experiment-log template

## Pending

- [ ] **Review Azza's methodology and preliminary results** (blocking architecture decisions)
- [ ] Email the organizer the open questions (docs/challenge.md §9), especially blind-test release, reconstruction grading in the CSV, synthetic-data use and perpendicular scans
- [ ] Reproduce the official baseline numbers on train/val (≈ 15 min with 4 workers)
- [ ] Causal per-line feature extraction + caching for all 200 scans
- [ ] Test H3 (trace/retrace information content) on all scans
- [ ] Grouped-CV evaluation wrapper around the official scorer
- [ ] Local radius-RMSE truth from `tip_params` (validate against `simulator.tips`)
- [ ] Decide whether to install Homebrew + libomp for XGBoost (only if HistGradientBoosting proves insufficient)
- [ ] Sanity-check the Miro card by eye for later edits

## Integration points for Azza's work

To integrate without overwriting anything:

1. **Location:** Azza's code goes in `src/models/azza/` (or her own branch). We don't modify it in place; adapters live in `src/models/`.
2. **Contract:** to be scored, any method must be wrapped as `Detector(scan_info)` with `.step(y, trace_row, retrace_row) -> (p_deg, class_probs[5])` and an optional `.finalize()`. It must be deterministic and causal.
3. **Questions for Azza:**
   - What data were the preliminary results on (this challenge's package, the twin, or other AFM data)?
   - Which features or models? Are they causal line by line, or whole-image?
   - Which split and metric produced the results? Is τ calibrated per the official protocol (FAR ≤ 5 % on clean scans)?
   - Does it use `sample_category` / `sample_source`? These are stripped in the blind test.
   - Any domain knowledge on realistic degradation signatures (e.g. which debris types are hard to tell from sample features)?
4. **Evaluation:** we run her detector through the same `score.py run/calibrate/score` pipeline and log it in `docs/experiment_log.md` alongside the baseline.

## Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-15 | Two environments: official (`.afm-runtime`) for parity, `.venv` for development | Don't modify the organizer's pinned env |
| 2026-12-15 | XGBoost deferred; use sklearn HistGradientBoosting | macOS wheel needs system libomp (Homebrew), a system-wide change |
| 2026-12-15 | Val used only for sparse, logged checks; dev uses grouped CV on train | Keep val as an honest estimate, even though the official τ pools train + val |
