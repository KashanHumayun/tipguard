"""A12.1: calibration stability under the official calibration size: 1000 draws of 40 clean scans per synth set
(official calibrate_threshold at 5 %), latency on all degraded scans, false-alarm rate on the held-out clean scans.
Detectors: bagD, Fusion (w .5), w .25 control, maxqq (quantile map cross-fitted on the other two sets)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
SYN = ("synthB", "synthD", "synthE")
D = {n: C.load(n) for n in SYN}
CH = {n: (C.cusum_P(B), C.cusum_P(0.5 * (B + G))) for n, (es, B, G) in D.items()}


def qmap(others):
    pb = np.concatenate([[CH[m][0][i].max() for i, e in enumerate(D[m][0]) if e["degradation_class"] == 0] for m in others])
    pf = np.concatenate([[CH[m][1][i].max() for i, e in enumerate(D[m][0]) if e["degradation_class"] == 0] for m in others])
    q = np.linspace(0.5, 1.0, 101); xf, xb = np.quantile(pf, q), np.quantile(pb, q)
    xf = np.maximum.accumulate(xf + np.arange(xf.size) * 1e-12)
    return np.r_[0.0, xf, 1.0], np.r_[0.0, xb, 1.0]


res = {}
rng = np.random.default_rng(2026121730)
for n in SYN:
    es, B, G = D[n]
    xf, xb = qmap([m for m in SYN if m != n])
    dets = {"bagD": CH[n][0], "Fusion": CH[n][1], "w0.25": C.cusum_P(0.75 * B + 0.25 * G), "maxqq": np.maximum(CH[n][0], np.interp(CH[n][1], xf, xb))}
    cl = np.array([i for i, e in enumerate(es) if e["degradation_class"] == 0]); dg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
    draws = [rng.choice(cl, 40, replace=False) for _ in range(1000)]
    for k, P in dets.items():
        pk = P.max(1); hit_first = {}
        lats, fars = [], []
        for d in draws:
            tau = C.metrics.calibrate_threshold(sorted(pk[d].tolist(), reverse=True), 0.05)
            rest = np.setdiff1d(cl, d)
            fars.append(float(np.mean(pk[rest] >= tau)))
            hit = P[dg] >= tau; first = np.where(hit.any(1), hit.argmax(1), -1)
            lats.append(np.mean([C.metrics.latency(int(t), es[i]["onset_line"], C.N)[0] for t, i in zip(first, dg)]))
        res.setdefault(k, {})[n] = dict(lat_mean=round(float(np.mean(lats)), 1), lat_sd=round(float(np.std(lats)), 1),
                                        lat_p10_p90=np.percentile(lats, [10, 90]).round(1).tolist(),
                                        far_mean=round(float(np.mean(fars)), 3), far_p90=round(float(np.percentile(fars, 90)), 3))
    print(n, {k: res[k][n] for k in dets}, flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_calib_stability.json").write_text(json.dumps(res, indent=1))
