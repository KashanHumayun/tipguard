# exp07 - specialist fusion vs D3 (train 5-fold CV, nested tau, shared harness)

Pre-declared rules F1-F4 (config.json), no tuning. exp09 pdeg files absent, not used. Run: `PYTHONPATH=. .venv/bin/python experiments/exp07_ensemble/run.py`.
Detectors: D3 (k=2), ghost_corr_pos, official baseline. D3 normalisation/calibration use nested calib LLRs.

| Method | FA (/30 clean) | valid/prem/miss | mean | median | dBase [95% CI] | blunt | fract | double | debris | 1nm | 5nm | paired vs D3 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D3 | 0 | 73/10/37 | 222.4 | 106.5 | -98.8 [-140,-60] | 200 | 199 | 379 | 111 | 291 | 154 | ref |
| F1 | 2 | 66/17/37 | 251.1 | 148.0 | -70.2 [-109,-33] | 194 | 281 | 395 | 134 | 287 | 215 | +28.6 [-0.2,+60.2] |
| F2 | 2 | 64/17/39 | 256.3 | 154.0 | -65.0 [-108,-21] | 227 | 281 | 386 | 131 | 311 | 202 | +33.9 [+10.5,+60.8] |
| F3 | 0 | 71/7/42 | 248.8 | 124.0 | -72.5 [-108,-40] | 212 | 228 | 387 | 169 | 294 | 204 | +26.4 [+3.5,+54.0] |
| F4 | 2 | 64/17/39 | 256.9 | 154.0 | -64.4 [-108,-21] | 227 | 281 | 387 | 132 | 311 | 202 | +34.5 [+11.2,+61.3] |

Latency difference positive = fusion worse. FA are held-out-fold false alarms (the 5 % budget is spent on the training-fold calibration, so held-out FA of 2/30 is within sampling noise but D3 and F3 got 0).
Differences under ~65 lines are below detection power, so F1-F4 vs D3 is nominally "worse by 26-35 lines" but not resolvable; the honest reading is "no gain".

Findings: no fusion rule beats D3. Ghost does not help double_tip (D3 379 -> 386-395); max-fusion raises the clean-peak tail, inflating tau and costing fracture (199 -> 228-281) and 5 nm latency. Specialist gating (F4) is equivalent to F2. Failure reason: the ghost score's clean false-alarm tail is heavy, so its normalised contribution lifts the fused calibration threshold more than it speeds true detections. Double_tip remains the weak class (~380, near the 1024-onset ceiling) for all methods.
Recommendation: keep D3 alone; do not ship fusion with the current ghost/baseline detectors. Reconsider only with a specialist whose clean-peak tail is lighter or that is trained jointly (stacking).
