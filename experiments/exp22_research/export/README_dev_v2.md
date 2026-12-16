# tipguard_dev_v2: development export (cache-only)

**Built from:** research branch, commit `{COMMIT}`. **Build script:** `code/build_dev_v2.py`.

**No model inference was run and nothing was retrained.** Evidence arrays are copied from existing caches. `fusion_p_deg` is the frozen CUSUM recomputed from the cached evidence; that is arithmetic only, and no model is evaluated.

**Excluded:** synthC (opened once in A11), the sealed A12 confirmation sets synthF and obsF, official validation, hidden test, raw images and scans, credentials, and organizer source code.

## Contents
| Path | What |
|---|---|
| `data/<set>.npz` | `scan_id` (n,), `bagD_llr` (n, 1024), `gru_llr` (n, 1024), `fusion_p_deg` (n, 1024), float64. Rows align with `scan_id`. Sets: `train` (official train, 150), `synthB` (500), `synthD` (500), `synthE` (1000), `obsDev` (280), `obsE` (280). |
| `data/train_fusion_p_deg_deployed_float64.npz` | Official train Fusion p_deg from the audited online numpy float64 detector path, keyed by scan_id. |
| `meta/<set>_scans.csv` | Columns: scan_id, set, degradation_class (0 clean; 1 blunting; 2 fracture; 3 double; 4 debris), onset_line, first_observable_line, pixel_size_nm, sample_source, sample_category, scenario (obs sets), cv_fold (train only; the frozen 5 folds). |
| `code/score_reference.py` | Standalone numpy scoring: CUSUM, the official calibration rule, latency, set and CV scoring. It is our re-implementation of the spec. The build checked it against the official functions (identical means and false-alarm counts on every set). |
| `code/tipguard_fusion.py` | Frozen online Fusion detector, for reference. It imports the project's `src` package. |
| `config/FUSION_FREEZE.json` | Frozen Fusion rule, architecture, prior and SHA-256 of the artefacts. |
| `config/preregistration_A1-A12.2.md` | All pre-registered rules, including the A12, A12.1 and A12.2 gates. |
| `config/NOTE_calibration_FAR.md` | Official (empirical) FAR vs population FAR: (k+1)/(n+1) = 3/41 at n = 40. |
| `config/REPORT_A11_final.md`, `config/REPORT_post_A11_selection.md` | Protocol verdict and post-hoc selection evidence. |
| `reference_metrics.json` | bagD and Fusion scored from this export with `score_reference.py`. |

## Definitions
- **bagD_llr:** frozen bagD evidence, the mean over its 9 HGB members of logit(p) − logit(prior). This is pre-CUSUM and unclipped.
- **gru_llr:** frozen R13 "standard" GRU evidence, the mean over 3 nets of logit(σ(z)) − logit(0.396), pre-CUSUM.
  - Cached path: the A10/A11 torch float32 path on the exp09 feature cache.
  - The deployed numpy float64 detector differs by at most 6.1e-6 in evidence and 7.4e-6 in p_deg, with 0 trigger changes on official CV.
- **Frozen Fusion:** x = 0.5·bagD_llr + 0.5·gru_llr; CUSUM S = max(0, S + clip(x, ±5) − 1) from line 103 (S = 0 before); p = S/(S + 10).
- **Calibration (official rule):**
  - n clean peaks sorted in descending order; k = floor(0.05·n); τ = nextafter(peak[k], +∞);
  - strict: τ just above the maximum clean peak;
  - synth sets: τ from that set's clean scans;
  - official-train CV: fold f is scored with τ from the clean scans of the other 4 folds;
  - obs sets: healthy alarms are counted at the synthE τ (A10 convention). Healthy means degradation_class 0, scenarios S1–S3 (S0 excluded).
- **Latency:** N = 1024. Valid: trigger − onset. Premature or missed: N − onset.
- **Labels for training-style use:** the visible-degradation line label is +1 for lines ≥ max(first_observable_line, 103) on degraded scans, and 0 otherwise. Lines between onset and first_observable_line, and lines before 103, are excluded.
- `sample_category` and `sample_source` are metadata. The blind test strips them, and no deployed model uses them.

## Reference metrics (reproduced by `reference_metrics.json`)
| | bagD | Fusion |
|---|---|---|
| Official train CV, 5 %: mean latency (FA / valid / premature / missed) | 162.0 (2 / 90 / 13 / 17) | 148.5 (3 / 92 / 11 / 17) |
| Official train CV, strict | 166.1 | 147.6 |
| synthB / synthD / synthE, 5 % | 150.0 / 166.7 / 163.8 | 135.1 / 162.8 / 144.8 |
| synthB / synthD / synthE, strict | 191.7 / 207.8 / 258.9 | 156.5 / 225.2 / 233.4 |

These are development and CV numbers, not independent validation. Expected population FAR at the official n = 40 calibration is 7.32 % (see the note).

## PARTIAL: hybrid GRU (A12 workstream 5)
- Fold-isolated hybrid GRU training (official degraded scans of the training folds ×4 plus the synthetic pool) was **still running** when this was built.
- At build time, 2 of 18 networks were finished (fold 0, seeds 0–1) and **0 of 5 folds were complete**.
- Producing out-of-fold hybrid evidence needs model inference, which this export forbids. **No hybrid evidence is included.** It will be added in a later export once all folds are complete.

## A12 status at build time
- Fusion is the current competition candidate; bagD is the fallback; both are frozen and unchanged. Official validation is sealed.
- No new candidate has passed the A12 development pre-gate: pooled synth ≤ Fusion − 5, with the same sign on at least 2 of 3 sets.
  - Closed: pitch weights; reference recentring; the CFAR grid (A12.1); slow/fast decomposition; the logistic adaptation layer; residual amplification (A12.2, failed on the obs sets).
  - Watch-list: maxqq, the cross-fitted max of the bagD and Fusion CUSUMs, at −4.7 [−8.3, −1.0].
