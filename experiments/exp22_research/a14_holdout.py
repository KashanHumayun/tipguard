"""A14 held-out check (prereg): the search pick vs Prime05 vs Fusion on synthE (5 % and strict), official-train 5-fold CV
and obs healthy alarms at the synthE tau. Plus synthB/D for reference. Decision rule exactly as preregistered."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "experiments" / "exp18_observability")); sys.path.insert(0, str(HERE.parents[1]))
import a12_common as C  # noqa: E402
import a14_readout_search as S  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402
from gate import strict_cv  # noqa: E402
pick = {k: v for k, v in json.loads((C.paths.RESULTS / "metrics" / "exp22_a14_search.json").read_text())["pick"].items()
        if k in ("w", "c", "a", "t", "p", "f", "k", "form", "on")}


def P_pick(B, G):
    st = S.stat(B, G, S.floor_A(B), [pick])[0]
    return st / (st + 10.0) if pick["form"] == "cusum" else 1 / (1 + 10 * np.exp(-st))


DET = {"Fusion": lambda B, G: C.cusum_P(0.5 * (B + G)), "Prime05": predict, "A14pick": P_pick}
res = {"pick": pick, "synth": {}, "obs_healthy": {}, "cv": {}}
lat = {}
for n in ("synthB", "synthD", "synthE"):
    es, B, G = C.load(n)
    for k, f in DET.items():
        P = f(B, G); m5, l5 = C.score(es, P); ms, _ = C.score(es, P, 0)
        oc = [v[1] for v in l5.values()]
        res["synth"].setdefault(k, {})[n] = dict(m5=round(m5, 2), strict=round(ms, 2), premature=oc.count("premature"), missed=oc.count("missed"),
                                                 by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)})
        lat[(k, n)] = np.array([l5[i][0] for i in sorted(l5)])
        if n == "synthE":
            res.setdefault("_tauE", {})[k] = C.tau_of(es, P)
for k in ("Fusion", "Prime05"):
    res[f"synthE_paired_pick_minus_{k}"] = C.boot(lat[("A14pick", "synthE")] - lat[(k, "synthE")])
for n in ("obsDev", "obsE", "obsTrain"):
    es, B, G = C.load(n)
    for k, f in DET.items():
        P = f(B, G)
        res["obs_healthy"].setdefault(k, {})[n] = int(sum(P[i].max() >= res["_tauE"][k] for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"))
for k in DET:
    res["obs_healthy"][k]["total"] = sum(res["obs_healthy"][k][n] for n in ("obsDev", "obsE", "obsTrain"))
es, B, G = C.load("train"); ents = {e["scan_id"]: e for e in es}; cvl = {}
for k, f in DET.items():
    P = f(B, G); Pd = {e["scan_id"]: P[i] for i, e in enumerate(es)}
    dd = cv_eval._rows(Pd, None); g = dd[dd.cls > 0]; cvl[k] = g.set_index("scan_id").latency
    res["cv"][k] = dict(m5=round(float(g.latency.mean()), 3), fa=int(dd[dd.cls == 0].false_alarm.sum()), premature=int((g.outcome == "premature").sum()),
                        missed=int((g.outcome == "missed").sum()), strict=round(strict_cv(Pd, ents)[1]["mean"], 2))
res["cv_paired_pick_minus_Prime05"] = C.boot((cvl["A14pick"] - cvl["Prime05"]).values)
sp, sq = res["synth"]["A14pick"]["synthE"]["m5"], res["synth"]["Prime05"]["synthE"]["m5"]
res["decision"] = dict(synthE_le_prime05_minus_2=bool(sp <= sq - 2), cv_le_prime05=bool(res["cv"]["A14pick"]["m5"] <= res["cv"]["Prime05"]["m5"]),
                       obs_healthy_le_prime05_plus_3=bool(res["obs_healthy"]["A14pick"]["total"] <= res["obs_healthy"]["Prime05"]["total"] + 3))
res["decision"]["replaces_prime05"] = all(res["decision"].values())
res.pop("_tauE")
print(json.dumps(res, indent=1, default=float))
(C.paths.RESULTS / "metrics" / "exp22_a14_holdout.json").write_text(json.dumps(res, indent=1, default=float))
