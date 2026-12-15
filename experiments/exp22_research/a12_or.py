"""A12: deployable two-chart OR of the bagD and Fusion CUSUMs as ONE p_deg (development data only).
  maxraw: p = max(p_bagD, p_Fusion)                                  (no parameters)
  maxqq : p = max(p_bagD, g(p_Fusion)), g = fixed monotone quantile map of clean-scan peaks (Fusion -> bagD scale),
          estimated on the clean scans of synthB + synthD only; synthE, obs sets and official CV are out-of-sample for g.
Single official tau (5 %, set's own clean peaks; per-fold tau for official CV)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp18_observability"))
import a12_common as C  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from gate import strict_cv  # noqa: E402
SYN, OBS = ("synthB", "synthD", "synthE"), ("obsDev", "obsE", "obsTrain")
D = {n: C.load(n) for n in SYN + OBS + ("train",)}
CH = {n: (C.cusum_P(Lb), C.cusum_P(0.5 * (Lb + Lg))) for n, (es, Lb, Lg) in D.items()}


def qq_map():
    pb, pf = [], []
    for n in ("synthB", "synthD"):
        es = D[n][0]; cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
        pb += [CH[n][0][i].max() for i in cl]; pf += [CH[n][1][i].max() for i in cl]
    q = np.linspace(0.5, 1.0, 101)
    xf, xb = np.quantile(pf, q), np.quantile(pb, q)
    xf = np.maximum.accumulate(xf + np.arange(xf.size) * 1e-12)  # strictly increasing knots
    xf, xb = np.r_[0.0, xf, 1.0], np.r_[0.0, xb, 1.0]
    return xf, xb


XF, XB = qq_map()
g = lambda p: np.interp(p, XF, XB)  # noqa: E731
RULES = {"Fusion": lambda b, f: f, "bagD": lambda b, f: b, "maxraw": lambda b, f: np.maximum(b, f), "maxqq": lambda b, f: np.maximum(b, g(f))}
res = {"qq_knots": dict(fusion=XF.round(4).tolist(), bagD=XB.round(4).tolist()), "synth": {}, "obs_healthy": {}, "cv": {}, "paired_vs_Fusion": {}}
taus = {}
lat_all = {r: [] for r in RULES}
for n in SYN:
    es = D[n][0]
    for r, f in RULES.items():
        P = f(*CH[n])
        m5, lat = C.score(es, P); s0 = C.score(es, P, 0)[0]
        res["synth"].setdefault(r, {})[n] = (round(m5, 1), round(s0, 1))
        lat_all[r] += [lat[i][0] for i in sorted(lat)]
        if n == "synthE":
            taus[r] = C.tau_of(es, P)
for r in RULES:
    res["synth"][r]["pooled"] = (round(np.mean([res["synth"][r][n][0] for n in SYN]), 1), round(np.mean([res["synth"][r][n][1] for n in SYN]), 1))
    res["paired_vs_Fusion"][r] = C.boot(np.array(lat_all[r]) - np.array(lat_all["Fusion"]))
for n in OBS:
    es = D[n][0]
    for r, f in RULES.items():
        P = f(*CH[n])
        res["obs_healthy"].setdefault(r, {})[n] = int(sum(P[i].max() >= taus[r] for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"))
for r in RULES:
    res["obs_healthy"][r]["total"] = sum(res["obs_healthy"][r][n] for n in OBS)
es = D["train"][0]; ents = {e["scan_id"]: e for e in es}
cvlat = {}
for r, f in RULES.items():
    P = f(*CH["train"]); Pd = {e["scan_id"]: P[i] for i, e in enumerate(es)}
    d = cv_eval._rows(Pd, None); dd = d[d.cls > 0]
    cvlat[r] = dd.set_index("scan_id").latency
    res["cv"][r] = dict(m5=round(float(dd.latency.mean()), 1), fa=int(d[d.cls == 0].false_alarm.sum()), premature=int((dd.outcome == "premature").sum()),
                        missed=int((dd.outcome == "missed").sum()), strict=round(strict_cv(Pd, ents)[1]["mean"], 1))
for r in RULES:
    res["cv"][r]["paired_vs_Fusion"] = C.boot((cvlat[r] - cvlat["Fusion"].loc[cvlat[r].index]).values)
for r in RULES:
    print(f"{r:7s} synth {res['synth'][r]}  paired(pooled synth, 5%) {res['paired_vs_Fusion'][r]}  obs healthy {res['obs_healthy'][r]}  CV {res['cv'][r]}", flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_or.json").write_text(json.dumps(res, indent=1))
