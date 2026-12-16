# tipguard_research_v2: research package (cache-only)

**Built from:** research branch, commit `{COMMIT}`. **Build script:** `code/experiments/exp22_research/export/build_research_v2.py`. Read `STATUS.md` first.

**No inference or training was run to build this package.** Everything is copied or repacked from existing caches. The p_deg arrays are the frozen CUSUM recomputed from the cached evidence.

**Excluded:**
- synthC data (opened once in A11; only its aggregate results appear in the reports);
- the sealed A12 confirmation sets synthF and obsF. Their generator scripts are omitted and their seeds are replaced by `WITHHELD_SEALED_SEED`. Please do not try to recreate them; they are reserved for one-time confirmation;
- official validation, hidden test, raw images and scans;
- the organizer package (`data/raw/...`), private documents and credentials.

## Layout
| Path | Contents |
|---|---|
| `STATUS.md` | Latest status, reference metrics, every negative finding, and the A12 decision rules in brief. |
| `reports/` | All research reports (REPORT_*, AUDIT_*, NOTE_calibration_FAR), the full pre-registration (A1–A12.2), the experiment log, the methodology, and the challenge requirements as we verified them. |
| `models/tipguard_bagD.pkl` | Frozen bagD bundle: `members` = 9 (sklearn HistGradientBoostingClassifier, prior), plus `k`, `clip`, `s0`. |
| `models/tipguard_full.pkl` | bagD plus the LR type classifier (`classifier`), the E5 radius regressor (`radius_model`) and `tau_internal`. Used by `src.models.tipguard.TipGuardDetector`. |
| `models/tipguard_fusion_full.pkl` | Fusion bundle: the full bundle plus `gru` (float64 numpy weights, mu, sd, prior), `fusion_w` = 0.5 and the Fusion `tau_internal`. Used by `src.models.tipguard_fusion.FusionDetector`. |
| `models/gru/` | The 3 frozen R13 "standard" GRU state dicts (torch), `fusion_prep.npz` (input mu/sd) and `gru_numpy_float64.npz` (the same weights as numpy). |
| `models/FUSION_FREEZE.json`, `models/SHA256SUMS` | Freeze record and checksums. |
| `evidence/<set>.npz` | `scan_id`, `bagD_llr`, `gru_llr`, `fusion_p_deg` (n × 1024, float64) for train, synthB, synthD, synthE, obsDev, obsE. `train_fusion_p_deg_deployed_float64.npz` comes from the audited online detector path. |
| `features/<set>.npz` | `scan_id`, `X` (n × 1024 × 41, float32) causal per-line feature rows, and `columns`. Sets: the evaluation sets above plus the GRU training pool (synthTrain, synthTrain2, synthHard, obsTrain). |
| `meta/<set>_scans.csv`, `meta/cv_folds_train.json` | Labels, onset, first observable line, observability threshold, max \|D\|, pixel size, source, category, scenario, and the official-train CV fold. |
| `predictions/` | Cached classification and reconstruction outputs (details below). |
| `metrics/` | Every research metrics JSON (aggregates). |
| `code/` | Our code: `src/`, `experiments/`, `tests/`, `configs/`, requirements. |
| `hybrid_partial/` | **PARTIAL:** the hybrid GRU networks finished at build time, plus the training log. No evaluation result existed yet. |

**`predictions/` in detail:**
- bagD pipeline CV per scan: `exp22_tipguard_full_per_scan.csv` (trigger, predicted class, latency, outcome);
- E5 CV radius per scan: `e5_radius_cv.npz`, with truth in `radius_truth_train.npz`;
- radius and surface RMSE per scan: `exp06_*`, `exp22_surface_per_scan.csv`;
- classifier coefficients.
- **Not cached:** Fusion per-scan class predictions. Only the aggregate is available, in `metrics/exp22_fusion_integrate_cv.json`.

## Definitions
- **Evidence:**
  - bagD_llr = mean over the members of logit(p_m) − logit(prior_m);
  - gru_llr = mean over the 3 nets of logit(σ(z)) − logit(0.396);
  - GRU input = [(X − mu)/sd clipped to ±10 with NaN → 0, 41 NaN indicators, log pixel size] (83 inputs);
  - GRU = Linear(83, 64) → GELU (erf) → GRU(64) → Linear(64, 1), causal (unidirectional).
- **Fusion:** x = 0.5·bagD_llr + 0.5·gru_llr.
- **CUSUM:** S = max(0, S + clip(x, ±5) − 1) from line 103 (S = 0 before); p = S/(S + 10).
- **Calibration (official rule):** k = floor(0.05·n) of the n clean peaks may alarm; τ = nextafter(k-th largest peak (0-based), +∞). Strict: τ just above the maximum clean peak. Expected population FAR = (k+1)/(n+1).
- **Latency (N = 1024):** valid = trigger − onset; premature or missed = N − onset.
- **CV:** fold f is scored with τ from the other folds' clean scans.
- **Line labels for training:** +1 on lines ≥ max(first_observable_line, 103) of degraded scans; 0 on clean lines ≥ 103 and on pre-onset lines; lines before 103 and between onset and first_observable_line are excluded.
- **Blind-test constraint:** the blind test strips `sample_source` and `sample_category`, so a deployable model may use pixel size and scan shape only.
- **Causality:** p_deg at line y may use lines ≤ y only. The lines before 103 are guaranteed clean.

## Reproducing
1. **Scoring from the evidence (no dependencies beyond numpy).**
   - Load `code/experiments/exp22_research/export/score_reference.py` (`cusum_p`, `calibrate`, `score_set`, `score_cv`).
   - Example: `score_cv(cusum_p(0.5*(bagD+gru)), cls, onset, fold)` on `evidence/train.npz` with `meta/train_scans.csv` gives 148.5, FA 3. With bagD alone it gives 162.0, FA 2.
   - Synth sets give the numbers in `STATUS.md`. These matched the official functions exactly when the package was built.
2. **Evidence from the features.**
   - bagD: for each member, `predict_proba(X.astype(float64))[:, 1]`, then the LLR above and the mean.
   - GRU: apply the input transform with `fusion_prep.npz` and run the nets. In torch: `r13_survival.Net(83)` with `load_state_dict`. In numpy: `src/models/tipguard_fusion.NumpyGRU`.
   - The cached GRU evidence used float32 inputs. The numpy float64 path differs by ≤ 6e-6.
3. **Training recipes.**
   - GRU (R13): `code/experiments/exp22_research/r13_survival.py`, pool = synthTrain + synthTrain2 + synthHard + obsTrain, BCE, Adam 1e-3, batch 64, ≤ 60 epochs, patience 8, seeds 0–2.
   - Hybrid: `a12_hybrid.py`.
   - bagD: `code/experiments/exp21_freeze/` and `exp20_selection/`.
4. **Online detectors and audits.**
   - Online detectors: `src/models/tipguard.py` and `src/models/tipguard_fusion.py`.
   - Streaming through the official harness, causality audits and simulation need the official challenge package, which is not included. `src/paths.py` expects it under `data/raw/tip_degradation_dataset`.
5. **Analyses.** Every A12 analysis is under `code/experiments/exp22_research/a12_*.py`; they read `data/processed/exp22/a12_dev_<set>.npz`. The `evidence/` files carry the same arrays (Lb = bagD_llr, Lg = gru_llr).

## Rules any new candidate must follow (A12)
- **Compare against Fusion.** Development data only: synthB, synthD, synthE, obsDev, obsE, obsTrain (GRU-train pool) and official-train CV with fold isolation.
- **Never tune on synthC or official validation.**
- **Development pre-gate:** pooled 5 % mean ≤ Fusion − 5, with the same sign on at least 2 of 3 synth sets.
- **Final confirmation** happens once, on our sealed synthF/obsF:
  - Δ ≤ −5 with the CI upper bound < 0;
  - strict CI upper bound < +10;
  - obs healthy alarms ≤ Fusion + 3;
  - CV: CI upper bound < +15, FA ≤ Fusion + 1, premature ≤ Fusion + 2;
  - macro-F1 ≥ Fusion − 0.03;
  - engineering: causal, online = offline, ≤ 50 ms/line, blind-input compatible.
- **Inputs:** pixel size is allowed; category and source are not.

All numbers here are development or CV results, not independent validation. Simulated degradation, including on real-AFM-derived surfaces, is not evidence of performance on a real instrument.
