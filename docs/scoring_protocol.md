# Official Scoring Protocol — verified from source

_Verified 2026-12-15 against the official package (`data/raw/tip_degradation_dataset/`). Paths are relative to that folder. Line numbers refer to the files as shipped (ZIP SHA-256 `962f873a…`)._

## 1. Predicted onset

`code/evaluation/metrics.py:21-24`
```python
hits = np.flatnonzero(np.asarray(p_deg, dtype=np.float64) >= tau)
return int(hits[0]) if hits.size else -1
```
ŷ₀ is the **first** line with `p_deg ≥ τ` (inclusive). Later lines don't matter: the alarm cannot be withdrawn, and `p_deg` falling again afterwards has no effect.
The blind-test CSV uses the same rule (`code/evaluation/blind_submit.py:66`).

## 2. Detection delay

`code/evaluation/metrics.py:27-39`, for degraded scans only (y₀ ≥ 0):

| Case | Condition | Latency | Outcome label |
|---|---|---|---|
| Missed | ŷ₀ = −1 | `n_lines − y₀` (line 36) | `missed` |
| Premature | 0 ≤ ŷ₀ < y₀ | `n_lines − y₀` (line 38) | `premature` |
| Valid | ŷ₀ ≥ y₀ | `ŷ₀ − y₀` (line 39) | `valid` |

- `n_lines` = 1024. A trigger exactly on y₀ gives latency 0.
- **Premature and missed are penalised identically.** Both cost the remaining scan length, so an early (wrong) alarm is no cheaper than silence.
- The headline `latency_lines` mean/median is over **all** degraded scans, including missed, premature and unobservable ones (`metrics.py:159,170`). `latency_lines_valid_triggers_only` is reported separately (line 151).
- Premature triggers on degraded scans are **not** counted in the FAR. FAR uses clean scans only (§3).

Note on blunting: the spec says row y₀ still has R₀ and the first changed line is y₀+1 (SPEC §2). Latency is still measured from the labelled y₀, so the best achievable blunting latency is ≥ 1 line.

## 3. False-alarm rate and threshold τ

`code/evaluation/metrics.py:42-61`
```python
def false_alarm_rate(peaks, tau):   return float(np.mean(peaks >= tau))           # l.47
def calibrate_threshold(peaks, target_far=0.05):
    peaks = np.sort(peaks)[::-1]
    allowed = int(np.floor(target_far * peaks.size + 1e-12))                      # l.60
    return float(np.nextafter(peaks[allowed], np.inf))                            # l.61
```
- A clean scan's "peak" is `max_y p_deg(y)` over the **whole scan** (`score.py:187`, `metrics.py:145`).
- FAR = fraction of clean scans whose peak ≥ τ.
- τ = the next float above the **(allowed+1)-th highest** clean peak, where allowed = ⌊0.05·n⌋:

| Clean scans used | allowed to trigger | τ set just above |
|---:|---:|---|
| 10 (val only) | 0 | the **highest** clean peak |
| 30 (train only) | 1 | the 2nd-highest |
| **40 (train + val, official)** | **2** | **the 3rd-highest** |

**Which clean scans (`score.py:166-189`):** `calibrate` takes repeated `--pred/--labels` pairs and pools the class-0 scans of every manifest given. Hidden test scans are explicitly rejected (`score.py:176`). The official protocol (D-016) pools **train + val**:
- package `README.md:58`: "Calibrate threshold tau at FAR <= 5% on pooled train + val clean scans (D-016)"
- `SPEC_challenge_3_10.md:53`: "threshold τ calibrated on **train + val clean scans** [40 scans]"
- `NOTE_evaluation_harness.md:3,44`: "Baseline scoring uses all 40 public clean scans to set τ."

### Resolving "40 vs 10 clean scans"
Both numbers are correct and refer to different things:
- **40** = 30 train + 10 val clean scans, **pooled to calibrate τ** (official D-016 protocol).
- **10** = clean scans in the val split, used to **measure FAR when scoring val**. The baseline table (`NOTE_evaluation_harness.md:9-18`) reports "False-alarm rate on 10 clean scans" and shows the consequence: with only 10 scans, FAR is quantised in steps of 10 %, so "≤ 5 %" means **zero** clean val scans may trigger. τ calibrated on train (0.50) gave 10 % FAR on val, which fails the target.

So the validation FAR is a very coarse, all-or-nothing check. With τ from pooled train + val, val scans are part of the calibration and FAR on val is no longer an independent test. FAR on the **hidden test** is presumably computed by the organizer on the test clean scans (composition undisclosed). The grader (`release/grade_blind_csv.py`) is **not** shipped, so this is unverified.

### Who chooses τ for the hidden test?
`blind_submit.py:101` takes `--tau` from the **participant** and writes `onset_line` using it (`blind_submit.py:66`). The CSV contains `p_deg_max`, not the per-line `p_deg` (`blind_submit.py:33-46`), so the grader cannot re-threshold. **Our submitted τ fixes our operating point on the test set.** We should use the official pooled-calibration value and state it.

## 4. Classification

`code/evaluation/metrics.py:64-68`: predicted class = 0 if ŷ₀ = −1, else `1 + argmax(class_probs[last line][1:5])`. `score.py:206` reads `class_probs[-1]`.
- Only the **last line's** class probabilities matter, and `class_probs[0]` is never used for the decision.
- A clean scan that falsely triggers is necessarily mis-classified as a degraded class.
- Macro-F1 = unweighted mean of per-class F1 over all 5 classes (`metrics.py:87`).

## 5. Reconstruction

- Radius RMSE (`metrics.py:92-100`) uses rows y ≥ y₀ (true onset), **classes 1–2 only** (`RADIUS_CLASSES`, `metrics.py:18`; applied in `score.py:212`).
- Surface RMSE (`metrics.py:103-112`) uses rows y ≥ y₀ on degraded scans, after subtracting the mean difference (one constant).
- Both need truth arrays (`--truth`, `score.py:208`). These are **not in our package branch**.
- Defaults if `finalize()` returns nothing: R₀ = 2 nm everywhere and the mean of trace and retrace (`score.py:83-86`).
- **The blind-test CSV has no reconstruction columns** (`blind_submit.py:33-46`). How reconstruction is graded on the hidden test is unknown (question for the organizer).

## 6. Is there one final score?

**No.** `metrics.score_scans` (`metrics.py:123-180`) returns separate metrics: FAR, `meets_far_target`, latency (overall / per class / valid-only), outcome counts, macro-F1, per-class F1, confusion matrix, radius RMSE, surface RMSE. No code combines them. `CHALLENGE.md` lists latency as the first evaluation criterion, and classification and reconstruction as further criteria, without weights.

Hackathon-level judging (organizer Q&A page): "a multi-person panel using a **non-disclosed rubric focused on domain understanding, physical significance, and solution robustness**." The challenge metrics therefore feed into, but don't by themselves determine, the award decision.

## 7. Causality enforcement

- Raw `.npz` inputs: replay audit at seeded cut lines with decoy future rows (`harness.py:154-180`). Any change in earlier outputs raises `CausalityError` (line 177). Detectors must be deterministic.
- Gated `.afmr` inputs (our train/val, and the blind test): row-by-row release after submission (`row_container.py`, `GatedRows.next_line/submit`). No replay audit is run on this path (`score.py:97` `_run_packed`; the audit is called only in `_run_one`, `score.py:73`).
  → We should **also** run our detectors through the raw-input audit on simulated `.npz` scans, to prove causality independently.
- `finalize()` is called only after the last line (`harness.py:130-131`), so reconstruction may use the whole scan.
- Metadata passed to the detector: `harness.py:30` `PUBLIC_FIELDS`. The blind test strips `sample_source` and `sample_category` (package README).

## 8. Practical consequences for us

1. Minimising misses dominates. Every missed scan costs ~100–920 lines.
2. Never alarm before y₀ on degraded scans. A premature alarm is as bad as a miss **and** hurts classification.
3. τ is set by the 3rd-worst of 40 clean scans, so the tail behaviour on clean scenes matters most.
4. The class decision can use all evidence up to line 1023.
5. Expect FAR estimates to be very noisy (10 clean val scans; undisclosed test composition).
