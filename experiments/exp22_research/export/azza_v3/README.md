# TipGuard portable bundle v3 (for Azza)

**Status: development candidate, not frozen and not submitted.** The sealed confirmation sets (synthF, obsF) and official
validation have **not** been opened. Every number here comes from development data: official-train 5-fold CV and our
synthetic and observability development sets. None of it is independent validation.

## Detectors

All three use the same trained bundle, `weights/tipguard_ps40_dt1_sohgb_full.pkl` (SHA-256 `836d3422…09d9`). It holds 9 HGB evidence members, 3 numpy GRUs, the SO-HGB type classifier and the E5 radius model. It is unchanged from our audited fallback.

| Detector | Module, factory `make_detector(scan_info)` | Role |
|---|---|---|
| **C+N1** | `src/models/tipguard_c_n1.py` | **Best verified.** PS40 + DT1 + your geometric rule + N1. It passed pre-registered A19 and the full engineering audit. |
| C | `src/models/tipguard_ps40_dt1_geom.py` | PS40 + DT1 + your geometric rule. It passed A18 and is the reference for A19. |
| A | `src/models/tipguard_ps40_dt1.py` | PS40 + DT1, the audited fallback. |

**Your geometric rule** lives in `src/models/geometric_guard.py`:
- `slope_bound`, `g_value` and `GeometricMonitor` are copied verbatim from `C/spm/geometric.py` at bc2f51d (SHA-256 `b51aeefa…6ca3`), with credit.
- Your file is not modified.
- G(t) uses rows t and t−1 only. If G > 2 nm, then p = max(p, 0.999).

**N1** (`n1_companion.py`, `dt2_companion.py`) comes from GPT:
- DT2's 5 nm double-tip statistic, with the clean-prefix (rows < 103) level subtracted.
- It can only remove DT2 flags, never add one. If it fires, p = max(p, 0.90).

## Setup

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export TIPGUARD_OFFICIAL_ROOT=/path/to/tip_degradation_dataset   # official package root (contains code/ and data/)
python selftest.py                                              # no data needed; PASS lines
python -m src.preprocessing.decode_cache --split train --workers 4   # TRAIN split only
python reproduce_train_cv.py --workers 6                        # streams all 150 train scans through C+N1, C and A (~30-40 min)
```

- No organiser code is included. The detector imports `evaluation.baseline.apparent_log_radius` from your copy of the official package.
- Also excluded: datasets, synthC, synthF, obsF, official validation and credentials.

## Interface

The interface is the official contract:
- `step(y, trace_row, retrace_row) -> (p_deg, class_probs[5])` for each row in order;
- then `finalize()`, which returns `tip_radius_per_line` and `surface`.

The detector reads only pixel size and scan shape.

## Results

The official-train figures below are **deployed-path** figures: CV computed from the streaming detectors themselves. Our older train numbers were computed from a stale feature cache and are superseded; see `LEADERBOARD_deployed.md`.

| Measure | A | C | **C+N1** |
|---|---|---|---|
| Official-train CV150, 5 %: mean latency | 89.90 | 88.53 | **84.35** |
| FA / valid / premature / missed | 3 / 102 / 11 / 7 | 3 / 102 / 11 / 7 | 3 / 105 / 11 / 4 |
| CV150 strict | 90.25 | 88.85 | **84.33** |
| Synth pooled, 5 % (synthB/D/E, 1,600 degraded) | 90.60 | 81.79 | **74.58** |
| Synth strict (weighted) | 176.5 | 126.1 | **122.8** |
| obs healthy alarms (S1–S3, 420 scans) | 32 | 32 | **32** |
| SO-HGB macro-F1 at deployed triggers | 0.685 | 0.698 | **0.719** |

**Paired differences (official-train CV150):**
- C vs A: −1.37 [−2.95, −0.49].
- C+N1 vs C: −4.18 [−9.43, −0.28].

**What your rule contributes (C vs A):**
- It fired on 0 clean scans across all development sets.
- On CV it never makes a scan worse (37 better / 83 tied / 0 worse).
- It adds detections that Seam40 and DT1 miss (46 / 1,600 synth scans).

**What N1 contributes (C+N1 vs C):**
- It fires on 0 clean or healthy scans on any set.
- All 4 CV changes are 5 nm analytic double tips, which were in-sample for the DT2 design. The independent support is synth: −7.2 [−10.5, −4.3].

**E1 (GPT blunting alarm) was rejected:** it raised 7 extra healthy alarms on the obs sets.

## Calibration note

`tau_internal` (0.66771) only sets when the classifier types the event. The competition threshold comes from the official CLI calibration.

- Per your INTEGRATION_TASK note, the pooled train + validation calibration must not be run or submitted without explicit approval from Kashan.
- We have not opened validation.
