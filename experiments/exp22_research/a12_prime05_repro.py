"""Independent reproduction of the externally proposed Prime05 readout (GPT study, frozen; files in prime05/).
Own implementation from the FREEZE.json recurrence, on OUR cached evidence (a12_dev_<set>.npz) and OUR scorer
(a12_common: official calibrate/latency). Development data + official-train CV only; synthF/obsF/synthC/val untouched."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "prime05")); sys.path.insert(0, str(HERE.parents[1] / "experiments" / "exp18_observability"))
import a12_common as C  # noqa: E402
from a12_common import REF_END  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from gate import strict_cv  # noqa: E402
FZ = json.loads((HERE / "prime05" / "FREEZE.json").read_text())
assert hashlib.sha256((HERE / "prime05" / "prime05.py").read_bytes()).hexdigest() == FZ["readout_sha256"]


def prime05_mine(B, G):
    A = np.zeros(B.shape[0]); S = np.zeros(B.shape[0]); P = np.zeros_like(B)
    for y in range(REF_END, B.shape[1]):
        x = 0.5 * (B[:, y] + G[:, y])
        A = np.maximum(0.0, A + np.clip(B[:, y], -5, 5) - 1.0)
        S = np.maximum(0.25 * A, S + np.clip(x, -5, 5) + 0.5 * np.maximum(0.0, x - 2.0) ** 2 - 1.0)
        P[:, y] = S / (S + 10.0)
    return P


import prime05 as GPT  # noqa: E402  (their file, read before use: pure numpy)
SYN, OBS = ("synthB", "synthD", "synthE"), ("obsDev", "obsE", "obsTrain")
res = {"impl_equality": {}, "synth": {}, "obs_healthy": {}, "cv": {}}
D = {n: C.load(n) for n in SYN + OBS + ("train",)}
PP = {}
for n, (es, B, G) in D.items():
    Pm, Pg = prime05_mine(B, G), GPT.predict(B, G)
    res["impl_equality"][n] = float(np.max(np.abs(Pm - Pg)))
    PP[n] = {"Fusion": C.cusum_P(0.5 * (B + G)), "Prime05": Pm, "bagD": C.cusum_P(B)}
lat = {}
for n in SYN:
    es = D[n][0]
    for k, P in PP[n].items():
        m5, l5 = C.score(es, P); ms, ls = C.score(es, P, 0)
        oc = [v[1] for v in l5.values()]
        res["synth"].setdefault(k, {})[n] = dict(m5=round(m5, 3), strict=round(ms, 3), valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"),
                                                 by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)})
        lat[(k, n)] = l5
for k in PP["synthB"]:
    r = res["synth"][k]
    r["pooled_mean_of_sets"] = round(np.mean([r[n]["m5"] for n in SYN]), 2)
    r["pooled_weighted"] = round(np.mean(np.concatenate([[lat[(k, n)][i][0] for i in sorted(lat[(k, n)])] for n in SYN])), 2)
    r["strict_weighted"] = round(float(np.average([r[n]["strict"] for n in SYN], weights=[400, 400, 800])), 2)
d = np.concatenate([[lat[("Prime05", n)][i][0] - lat[("Fusion", n)][i][0] for i in sorted(lat[("Fusion", n)])] for n in SYN])
res["paired_vs_Fusion_weighted"] = C.boot(d)
res["sets_better"] = int(sum(res["synth"]["Prime05"][n]["m5"] < res["synth"]["Fusion"][n]["m5"] for n in SYN))
taus = {k: C.tau_of(D["synthE"][0], PP["synthE"][k]) for k in PP["synthE"]}
for n in OBS:
    es = D[n][0]
    for k, P in PP[n].items():
        res["obs_healthy"].setdefault(k, {})[n] = int(sum(P[i].max() >= taus[k] for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"))
for k in PP["synthB"]:
    res["obs_healthy"][k]["total"] = sum(res["obs_healthy"][k][n] for n in OBS)
es = D["train"][0]; ents = {e["scan_id"]: e for e in es}; cvl = {}
for k, P in PP["train"].items():
    Pd = {e["scan_id"]: P[i] for i, e in enumerate(es)}
    dd = cv_eval._rows(Pd, None); g = dd[dd.cls > 0]; cvl[k] = g.set_index("scan_id").latency
    res["cv"][k] = dict(m5=round(float(g.latency.mean()), 3), fa=int(dd[dd.cls == 0].false_alarm.sum()), premature=int((g.outcome == "premature").sum()),
                        missed=int((g.outcome == "missed").sum()), valid=int((g.outcome == "valid").sum()), strict=round(strict_cv(Pd, ents)[1]["mean"], 2))
res["cv"]["Prime05"]["paired_vs_Fusion"] = C.boot((cvl["Prime05"] - cvl["Fusion"]).values)
for k, v in res.items():
    print(k, json.dumps(v, default=float), flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_prime05_repro.json").write_text(json.dumps(res, indent=1, default=float))
