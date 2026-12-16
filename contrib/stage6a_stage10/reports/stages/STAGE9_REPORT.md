# Stage 9: max-type double-tip constraint (feasibility study)

Challenge 3.10. CPU only, 4 workers. This stage is a diagnostic study, **not a detector**: nothing here feeds
Stage 6A, no model or weight was changed, and no validation or hidden-test file was opened.

**Provenance.** The protocol, derivation, scripts and main runs were produced in an earlier session that
stopped before the report. This report was written afterwards from `configs/stage9_protocol.json`, the
scripts and their outputs. The original pasted stage specification was not available, so requests in it that
are not reflected in the protocol may be missing.

Every result below **assumes the change row is known** (the labelled onset, or a pseudo-onset on clean
scans). "Blind grid" means the lag and height offset are unknown, not the onset.

## 0. Summary

- **At the true lag the constraint works.** After onset the violations vanish on 23/26 observable official
  training double tips (criterion 1 passes) and on 62/69 synthetic ones. The healthy-tip twins show no event
  at that lag (0/72 synthetic, 0/23 official replayable).
- **With the lag unknown it is not specific.** 34/120 (28 %) healthy in-distribution synthetic scans show an
  event against a limit of 5 % (criterion 3, blind, **fails**). Official clean training scans: 6/30.
- **It does not separate double tip from other degradations.** Blind events appear on 21/30 double-tip scans
  but also on 18/30 blunting, 14/30 fracture and 20/30 debris scans.
- **Recommendation: do not build this into the detector in its present form.** Stage 6A stays primary.

## 1. Pre-declared criteria

Primary statistic: `sound` (source bound = image dilated by the 6 nm cone). Threshold 0.2 on the post/pre
violation-rate ratio.

| Criterion | Result | Required | Verdict |
|---|---|---|---|
| C1, official observable double tips, true-lag ratio < 0.2 | 23/26 (88 %) | ≥ 70 % | pass |
| C1, synthetic Set A | 62/69 (90 %) | ≥ 70 % | pass |
| C2 original, control-lag ratio within [0.7, 1.3] | 14/26 (54 %) | ≥ 70 % | **fail** |
| C2 revised, control-lag ratio ≥ 0.7 | 20/26 (77 %) | ≥ 70 % | pass |
| C3 matched, healthy twins with an event at the true lag | 0/72 | ≤ 5 % | pass |
| C3 blind, healthy in-distribution scans with any event | 34/120 (28 %) | ≤ 5 % | **fail** |

C2 was revised in the protocol before the experiment, on the argument that a ghost adds features and so
control-lag rates need not stay fixed (`reports/stage9_derivation.md`, section 7). The original form is
reported as failed. The revised prediction was that control rates would *rise*; on the official scans the
median control summary is near 1, and on pores it falls (double/twin control rate 0.48). So the revised
criterion passes, but the reasoning behind it is only partly borne out.

## 2. Math checks

On the 26 replayable training double tips (`reports/stage9_math_check.json`):

- The max decomposition matches the simulator to 3.9e-6 nm.
- The all-pixel form in the original proposal is **not exact**: noise-free post-onset violations in 17/26
  scans, up to 9 nm, because the second apex can be blunter than the first.
- The `sound` form has zero post-onset violations in 26/26. The peaks-only form is also exact from row
  onset + 1.
- A double-tip image with equal apex radii equals a healthy-tip image of a duplicated surface (unit test).
  The evidence is therefore only a **change** relative to earlier rows, never identifiable from one image.

## 3. True lag

| Form | True-lag ratio < 0.2 | No usable pre-onset violations |
|---|---|---|
| `sound` (primary) | 23/26 | 3/26 |
| all pixels, as proposed | 19/26 | 2/26 |
| peaks only, as proposed | 14/26 | 12/26 |
| oracle second-apex radius | 24/26 | 2/26 |

The three `sound` failures are all uninformative lags: gratings 065 and 112 have no pre-onset violations,
and bacteria 103 has 19, below the minimum of 20. Both pitches behave alike (11/12 at 1 nm/px, 12/14 at
5 nm/px).

In synthetic Set B (sample changes), the true-lag ratio stays informative except on the bead lattice (0/8),
which is the periodic case the derivation predicted would defeat it.

**Precision needed.** At 5 nm/px a one-pixel lag error already raises the median ratio to about 0.4. At
1 nm/px, three pixels stays just under 0.2. A height-offset error of ±0.25 nm is harmless; ±1 nm is not.

## 4. Blind grid (lag and height offset unknown)

| Healthy scans | With at least one event |
|---|---|
| Stationary surfaces | 11/72 |
| Density down / up | 1/8, 1/8 |
| Category switch | 3/8 |
| To grating / from grating / grating change | 8/8, 5/8, 5/8 |
| Bead lattice (out of distribution, reported separately) | 8/8 |

Synthetic observable double tips: an event near the true lag in 57/69, any event in 63/69. Official
observable double tips: near the true lag in 19/26, any event in 21/26.

Official clean training scans (3 pseudo-onsets each): 11/90 runs and 6/30 scans have an event; 5/15 scans at
1 nm/px against 1/15 at 5 nm/px.

## 5. Why blind events occur (exploratory, after the criteria were evaluated)

Violating pixels come in connected groups, about one per feature edge. Counting groups instead of pixels
(`scripts/stage9_diagnose.py`, `reports/stage9_diagnose.json`):

- On stationary healthy surfaces, false low pixel ratios are concentrated in hypotheses with few groups:
  9 % with one group, 3 % with two or three, about 0.1 % with eight or more (none at 32 or more).
- A binomial test on group counts is **not calibrated**: p < 0.001 occurs in 3.5 % of healthy hypotheses
  instead of 0.1 %, mostly on circular fibres at 1 nm/px and gratings at 5 nm/px. It cannot be used as is.
- Evidence accumulates slowly. Healthy twins reach 5 groups after onset in a median of 30 rows and as many
  as 237, so "no violations since row r" means little for tens of rows or more.
- At the true lag, 25/26 official observable double tips have no group after onset, but only 14/26 pass a
  Bonferroni-level binomial test over the blind grid (itself optimistic, given the miscalibration).

## 6. Cost

Measured on two training scans (`reports/stage9_causal_cost.json`); streaming counts equal offline counts.

| Pitch | Time per row | Line period | Built-in delay |
|---|---|---|---|
| 1 nm/px (8,652 hypotheses) | 26 ms | 659 ms | 56 rows |
| 5 nm/px (1,372 hypotheses) | 8 ms | 1,000 ms | 11 rows |

Computation is affordable. The delay counts directly against latency.

## 7. Deviations from the protocol

1. **Blind grid on all 150 training scans** (`scripts/stage9_train_blind.py`). The protocol limited official
   data to the 30 double-tip scans. The supplement applies the event rule unchanged and fits nothing.
2. **Group-count diagnosis** (section 5) was written after the criteria were evaluated.
3. The oracle-lag run was executed twice; the two logs differ only in timing.
4. After the report script first ran, two panel titles in one figure were wrapped to stop them overlapping.
   `reports/stage9_results.json` is byte-identical before and after.

## 8. Limitations

- Known change row throughout; with an unknown onset the false-event rate can be expected to be higher.
- Synthetic scenes come from the official generator; Set B has 8 scans per scenario, so those rates are coarse.
- Only 3 of the 30 clean training scans are real-derived (2 of them showed events).
- No threshold, margin or grid was tuned, so this shows the pre-declared rule fails, not that every rule would.

## 9. Deliverables and reproduction

| Item | Path |
|---|---|
| Protocol, derivation | `configs/stage9_protocol.json`, `reports/stage9_derivation.md` |
| Scripts | `scripts/stage9_{common,verify_math,synth,train_oracle,train_blind,causal_cost,diagnose,report}.py` |
| Results | `reports/stage9_results.json`, `reports/stage9_tables.md` |
| Figures | `reports/figures/stage9_*.png` (6) |
| Tests | `tests/test_stage9.py` (8/8 pass), `logs/stage9_tests.log` |

```sh
cd $ROOT && . ./env.sh
PY=$P/upstream/.afm-runtime/afm-challenge-310/bin/python; export MPLCONFIGDIR=$P/.home/mpl
for s in verify_math synth train_oracle train_blind causal_cost diagnose report; do
  taskset -c 0-3 nice $PY scripts/stage9_$s.py > logs/stage9_$s.log
done
taskset -c 0-3 $PY -m unittest -v tests.test_stage9
```

## 10. Decision for review

Stop this line (recommended), or open a new frozen stage that tries to control blind false events, for
example by requiring a minimum number of independent groups. Sections 4 and 5 suggest that would trade a
large part of the sensitivity and delay, and it would not by itself fix periodic samples or the overlap with
other degradation classes.

Stage 9 is complete; stopping for review.
