# TipGuard portable bundle v3 (for Azza): PS40 + DT1 + your geometric rule

Status: **development candidate, not frozen and not submitted.** The sealed confirmation sets (synthF, obsF) and official
validation have **not** been opened for this choice. Every number below comes from development data: official train CV
and our development synthetic and observability sets. None of it is independent validation.

## What is inside

| Path | Content |
|---|---|
| `weights/tipguard_ps40_dt1_sohgb_full.pkl` | The trained bundle (SHA-256 `836d3422…09d9`): 9 HGB evidence members, 3 numpy GRUs, the SO-HGB type classifier and the E5 radius model. It is the same file as our audited fallback, unchanged. |
| `src/models/tipguard_ps40_dt1_geom.py` | **Arm C, the best verified detector:** PS40 + DT1 + your geometric immediate alarm. Its factory is `make_detector(scan_info)`. |
| `src/models/tipguard_ps40_dt1.py` | **Arm A, the fallback:** PS40 + DT1. Same bundle. |
| `src/models/geometric_guard.py` | Your `slope_bound`, `g_value` and `GeometricMonitor`, copied verbatim from `C/spm/geometric.py` at bc2f51d (SHA-256 `b51aeefa…6ca3`), with credit. Your file itself is not modified. |
| `src/…` | All the inference code the bundle and detectors need: features, Prime05 readout, Seam40, DT1, classifier, reconstruction (`finalize()`). |
| `configs/cv_folds_train.json` | The frozen 5-fold assignment of the 150 official train scans. |
| `reproduce_train_cv.py` | Streams all 150 official train scans row by row through arms C and A and prints the CV metrics. |
| `selftest.py` | Needs no data. It checks SHA-256, imports without torch, and runs both detectors causally on a synthetic surface. |
| `results/` | Our A18 result files: factorial, geometric gate, engineering audit, latency budget, observability split. |
| `requirements.txt` | Exact versions we ran with. |

**Not included:**
- the organisers' code (the detector imports `evaluation.baseline.apparent_log_radius` from your copy of the official package);
- any scans or datasets;
- synthC, synthF and obsF;
- official validation;
- credentials.

## Setup

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export TIPGUARD_OFFICIAL_ROOT=/path/to/tip_degradation_dataset   # the official package root (contains code/ and data/)
python selftest.py                                              # PASS lines; no data needed
python -m src.preprocessing.decode_cache --split train --workers 4   # decodes the official TRAIN split into data/processed/decoded/train
python reproduce_train_cv.py --workers 6                        # about 5-10 min on 6 cores
```

## Interface

The interface is the official contract:
- `d = make_detector({"pixel_size_nm": 1.0 or 5.0, "n_lines": 1024, "n_columns": 1024})`
- then, for each row y in order, `p_deg, class_probs = d.step(y, trace_row, retrace_row)`
- then `d.finalize()`, which returns `tip_radius_per_line` and `surface`.

Other points:
- The detector reads only pixel size and scan shape; `sample_source` and `sample_category` are never used.
- The bundle path can be overridden with `$TIPGUARD_BUNDLE`.

The geometric rule is evaluated on every row from row 1 onwards, using rows t and t−1 only. If G(t) > 2 nm, then p_deg = max(p_deg, 0.999).

## Development results: the A18 2×2 factorial

The factorial and its criteria were pre-registered before evaluation (`preregistration.md`, A18 plus amendment 1).

- **Arm A:** PS40 + DT1.
- **Arm B:** A + DT2 (GPT).
- **Arm C:** A + your geometric rule.
- **Arm D:** A + DT2 + geometric rule.
- **"Synth pooled":** mean latency over synthB, synthD and synthE (1,600 degraded scans), at each set's official 5% τ.

| Metric | A | B | C | D |
|---|---|---|---|---|
| Official train CV150, 5%: mean latency | 90.70 | 83.58 | **89.33** | 82.18 |
| Δ vs A [95% paired CI] | – | −7.1 [−24.1, +6.3] | **−1.37 [−2.95, −0.49]** | −8.5 [−25.9, +4.8] |
| FA / premature / missed | 3 / 12 / 7 | 4 / 12 / 4 | 3 / 12 / 7 | 4 / 12 / 4 |
| CV150 strict: mean latency | 90.27 | 133.1 | **88.87** | 118.1 |
| Synth pooled mean latency | 90.60 | 83.37 | **81.79** | 74.56 |
| Synth pooled strict | 176.5 | 173.2 | **126.1** | 122.8 |
| obs healthy alarms (S1–S3) | 32 | 32 | **32** | 32 |
| Passes all pre-registered criteria | – | no | **yes** | no |

What the factorial shows:
- **Your rule is never worse on any scan.** On CV150 it improves 37 scans, ties 83 and worsens none. It adds no false alarm, no premature alarm and no miss.
- **Your gate held on every development set.** G > 2 nm fired on 0 clean scans across train (30), synthB, synthD and synthE (400), obsDev, obsE and obsTrain (560). The clean max-G p99 is about 0.5 nm.
- **It adds independent evidence.** On degraded synth scans it always fires before Seam40/DT1 when both fire (median 2 rows earlier). On 46 of 1,600 scans it detects events that Seam40/DT1 never flag.
- **DT2 failed.** Its slow path fires on a clean afMLevel train scan (`scan_train_038`, row 191) and prematurely on `scan_train_012`. That raises the CV thresholds and wrecks the strict operating point.

**SO-HGB at arm-C triggers and engineering audit:** see `results/`. The audit covers:
- streaming = offline on all 150 train scans;
- online G identical to your `g_series`;
- causality perturbation tests;
- blind input;
- finalize unchanged;
- no torch;
- timing.

## Calibration note

The bundle's internal τ (0.66771) only sets when the classifier types the event. The competition threshold is set by the official CLI calibration.

- Per your INTEGRATION_TASK note, the official pooled calibration (train + validation clean scans) must not be run or submitted without explicit approval from Kashan.
- We have not opened validation.
