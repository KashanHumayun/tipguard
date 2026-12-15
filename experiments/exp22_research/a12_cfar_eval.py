"""A12.1 Phases 2-3: CFAR-inspired scan-adaptive fusion, fixed 16 + 4 cell grid (development data + official CV).
s0 cross-fitted for the synth sets (two other sets); for obs sets and official CV s0 = all three synth sets."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp18_observability"))
import a12_common as C  # noqa: E402
from a12_common import REF_END  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from gate import strict_cv  # noqa: E402
SYN, OBS = ("synthB", "synthD", "synthE"), ("obsDev", "obsE", "obsTrain")
D = {n: C.load(n) for n in SYN + OBS + ("train",)}


def prefix_scale(B, G):
    Dl = (G - B)[:, :REF_END]; m = np.median(Dl, 1)
    return m, 1.4826 * np.median(np.abs(Dl - m[:, None]), 1)


def s0_from(sets):
    v = []
    for n in sets:
        es, B, G = D[n]; _, mad = prefix_scale(B, G)
        v += [mad[i] for i, e in enumerate(es) if e["degradation_class"] == 0]
    return float(np.median(v))


S0 = {n: s0_from([m for m in SYN if m != n]) for n in SYN}
S0_ALL = s0_from(SYN)
CELLS = {}
for w in (0.25, 0.5):
    for lam in (0, 1):
        for sig in ("fixed", "adapt"):
            for c in (np.inf, 2.0):
                CELLS[f"P2 w{w} lam{lam} {sig} c{c}"] = ("p2", w, lam, sig, c)
    for cs in (0.5, 1.0):
        CELLS[f"P3 w{w} cs{cs}"] = ("p3", w, cs)


def evidence(B, G, cell, s0):
    m, mad = prefix_scale(B, G); s = np.maximum(mad, 0.5 * s0); Dt = G - B
    if cell[0] == "p2":
        _, w, lam, sig, c = cell
        sg = s0 if sig == "fixed" else s[:, None]
        return B + w * s0 * np.clip((Dt - lam * m[:, None]) / sg, -c, c)
    _, w, cs = cell
    slow = np.empty_like(Dt); a = 1 / 32; v = m.copy()
    for t in range(Dt.shape[1]):
        v = (1 - a) * v + a * Dt[:, t]; slow[:, t] = v
    fast = Dt - slow
    return B + w * s0 * (np.clip(fast / s[:, None], -2, 2) + np.clip((slow - m[:, None]) / s[:, None], -cs, cs))


FUS = "P2 w0.5 lam0 fixed cinf"
res = {"s0": S0, "s0_all": S0_ALL, "cells": {}}
lat_store, taus = {}, {}
for name, cell in CELLS.items():
    r = {}; allf = []
    for n in SYN:
        es, B, G = D[n]
        P = C.cusum_P(evidence(B, G, cell, S0[n]))
        m5, lat = C.score(es, P); s0_ = C.score(es, P, 0)[0]
        oc = [v[1] for v in lat.values()]
        cls = {c: round(float(np.mean([lat[i][0] for i in lat if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)}
        r[n] = dict(m5=round(m5, 1), strict=round(s0_, 1), valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"), by_class=cls)
        lat_store[(name, n)] = lat
        if n == "synthE":
            taus[name] = C.tau_of(es, C.cusum_P(evidence(B, G, cell, S0_ALL)))
    r["pooled"] = dict(m5=round(np.mean([r[n]["m5"] for n in SYN]), 1), strict=round(np.mean([r[n]["strict"] for n in SYN]), 1))
    res["cells"][name] = r
for name in CELLS:
    d = np.concatenate([[lat_store[(name, n)][i][0] - lat_store[(FUS, n)][i][0] for i in sorted(lat_store[(FUS, n)])] for n in SYN])
    res["cells"][name]["paired_vs_Fusion"] = C.boot(d)
    res["cells"][name]["sets_better"] = int(sum(res["cells"][name][n]["m5"] < res["cells"][FUS][n]["m5"] for n in SYN))
    h = 0
    for n in OBS:
        es, B, G = D[n]; P = C.cusum_P(evidence(B, G, CELLS[name], S0_ALL))
        h += int(sum(P[i].max() >= taus[name] for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"))
    res["cells"][name]["obs_healthy"] = h
    es, B, G = D["train"]; ents = {e["scan_id"]: e for e in es}
    P = C.cusum_P(evidence(B, G, CELLS[name], S0_ALL)); Pd = {e["scan_id"]: P[i] for i, e in enumerate(es)}
    dd = cv_eval._rows(Pd, None); deg = dd[dd.cls > 0]
    res["cells"][name]["cv"] = dict(m5=round(float(deg.latency.mean()), 1), fa=int(dd[dd.cls == 0].false_alarm.sum()),
                                    premature=int((deg.outcome == "premature").sum()), missed=int((deg.outcome == "missed").sum()),
                                    strict=round(strict_cv(Pd, ents)[1]["mean"], 1))
    c = res["cells"][name]
    print(f"{name:28s} pooled {c['pooled']} dB/D/E {c['synthB']['m5']}/{c['synthD']['m5']}/{c['synthE']['m5']} paired {c['paired_vs_Fusion']} better {c['sets_better']}/3 obsH {h} CV {c['cv']}", flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_cfar_eval.json").write_text(json.dumps(res, indent=1, default=float))
