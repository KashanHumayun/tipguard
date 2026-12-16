"""Prime05 audit: calibration stability with the official calibration size (same protocol and seed as
a12_calib_stability.py): 1000 draws of 40 clean scans per synth set, official calibrate_threshold at 5 %, latency on all
degraded scans, false-alarm rate on the held-out clean scans. Detectors: Fusion vs Prime05 (frozen readout)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import a12_common as C  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402
SYN = ("synthB", "synthD", "synthE")
res = {}
rng = np.random.default_rng(2026121730)
for n in SYN:
    es, B, G = C.load(n)
    dets = {"Fusion": C.cusum_P(0.5 * (B + G)), "Prime05": predict(B, G)}
    cl = np.array([i for i, e in enumerate(es) if e["degradation_class"] == 0]); dg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
    draws = [rng.choice(cl, 40, replace=False) for _ in range(1000)]
    per = {}
    for k, P in dets.items():
        pk = P.max(1)
        lats, fars = [], []
        for d in draws:
            tau = C.metrics.calibrate_threshold(sorted(pk[d].tolist(), reverse=True), 0.05)
            rest = np.setdiff1d(cl, d)
            fars.append(float(np.mean(pk[rest] >= tau)))
            hit = P[dg] >= tau; first = np.where(hit.any(1), hit.argmax(1), -1)
            lats.append(np.mean([C.metrics.latency(int(t), es[i]["onset_line"], C.N)[0] for t, i in zip(first, dg)]))
        per[k] = np.array(lats)
        res.setdefault(k, {})[n] = dict(lat_mean=round(float(np.mean(lats)), 1), lat_sd=round(float(np.std(lats)), 1),
                                        lat_p10_p90=np.percentile(lats, [10, 90]).round(1).tolist(),
                                        far_mean=round(float(np.mean(fars)), 3), far_p90=round(float(np.percentile(fars, 90)), 3))
    dd = per["Prime05"] - per["Fusion"]
    res.setdefault("paired_draws_prime05_minus_fusion", {})[n] = dict(mean=round(float(dd.mean()), 2), p10_p90=np.percentile(dd, [10, 90]).round(2).tolist(),
                                                                      frac_draws_better=round(float(np.mean(dd < 0)), 3))
    print(n, {k: res[k][n] for k in res}, flush=True)
(C.paths.RESULTS / "metrics" / "exp22_prime05_calib_stability.json").write_text(json.dumps(res, indent=1))
