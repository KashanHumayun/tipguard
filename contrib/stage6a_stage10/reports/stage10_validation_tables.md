# Post-validation evaluation: 50 official validation scans (40 degraded, 10 clean)

Validation was already used in Stage 7. Nothing was trained, tuned, recalibrated or selected here.

| Detector | τ | Mean latency | Median latency | FAR | Macro-F1 [95 %] | Correct type among detected |
|---|---|---|---|---|---|---|
| Official baseline | 0.4865 | 278.3 | 176.5 | 10 % (1/10) | 0.250 [0.145, 0.357] | 8/18 |
| Stage 6A | 0.2511 | 157.5 | 106.0 | 10 % (1/10) | 0.456 [0.312, 0.581] | 15/33 |
| Stage 6A + Stage 10 classifier | 0.2511 | 157.5 | 106.0 | 10 % (1/10) | 0.576 [0.431, 0.699] | 21/33 |

## Per-class F1

| Detector | clean | blunting | fracture | double tip | debris |
|---|---|---|---|---|---|
| Official baseline | 0.439 | 0.462 | 0.182 | 0.000 | 0.167 |
| Stage 6A | 0.692 | 0.381 | 0.286 | 0.476 | 0.444 |
| Stage 6A + Stage 10 classifier | 0.692 | 0.667 | 0.267 | 0.588 | 0.667 |

## Confusion matrices (rows true, columns predicted)

### Official baseline

| true \ predicted | clean | blunting | fracture | double tip | debris |
|---|---|---|---|---|---|
| clean | 9 | 1 | 0 | 0 | 0 |
| blunting | 3 | 6 | 0 | 0 | 1 |
| fracture | 5 | 4 | 1 | 0 | 0 |
| double tip | 10 | 0 | 0 | 0 | 0 |
| debris | 4 | 5 | 0 | 0 | 1 |

### Stage 6A

| true \ predicted | clean | blunting | fracture | double tip | debris |
|---|---|---|---|---|---|
| clean | 9 | 0 | 0 | 1 | 0 |
| blunting | 1 | 4 | 1 | 2 | 2 |
| fracture | 3 | 2 | 2 | 1 | 2 |
| double tip | 3 | 1 | 1 | 5 | 0 |
| debris | 0 | 4 | 0 | 2 | 4 |

### Stage 6A + Stage 10 classifier

| true \ predicted | clean | blunting | fracture | double tip | debris |
|---|---|---|---|---|---|
| clean | 9 | 1 | 0 | 0 | 0 |
| blunting | 1 | 8 | 1 | 0 | 0 |
| fracture | 3 | 2 | 2 | 1 | 2 |
| double tip | 3 | 1 | 1 | 5 | 0 |
| debris | 0 | 2 | 1 | 1 | 6 |

## Paired macro-F1 differences (scan bootstrap, 10,000 resamples)

- stage10 - baseline: +0.326 [+0.162, +0.473]; fixed 16, broke 3
- stage10 - geometric_6A: +0.120 [-0.054, +0.301]; fixed 12, broke 6

## p_deg identity against stored Stage 7 Stage 6A predictions

```json
{
 "n": 50,
 "p_deg_bit_identical": 50,
 "class_probs_rows_before_last_identical": 50,
 "final_row_changed": 34
}
```
