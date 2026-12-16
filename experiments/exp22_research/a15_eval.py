"""A15 evaluation (prereg): Fusion vs Prime05 vs Prime05+Seam40 on official-train 5-fold CV (150 and the 132 analytic
subset), then (if supports exist) obs healthy stress at the synthE tau and the synthB/D/E pre-gate. Decision as preregistered."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "experiments" / "exp18_observability")); sys.path.insert(0, str(HERE.parents[1]))
import a12_common as C  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402
from gate import strict_cv  # noqa: E402
MET = C.paths.RESULTS / "metrics"


def sup(name):
    f = C.paths.DATA_PROCESSED / "exp22" / f"seam40_support_{name}.npz"
    if not f.exists():
        return None
    with np.load(f) as a:
        return [str(v) for v in a["ids"]], a["support"]


def dets(name):
    es, B, G = C.load(name)
    ids, R = sup(name)
    assert ids == [e["scan_id"] for e in es]
    p0 = predict(B, G)
    return es, {"Fusion": C.cusum_P(0.5 * (B + G)), "Prime05": p0, "Seam40": np.maximum(p0, np.where(R >= 40, R / (R + 10), 0.0))}


def cv(es, D, keep):
    ents = {e["scan_id"]: e for e in es}; out = {}; L = {}
    for k, P in D.items():
        Pd = {e["scan_id"]: P[i] for i, e in enumerate(es) if keep(e)}
        dd = cv_eval._rows(Pd, None); g = dd[dd.cls > 0]; L[k] = g.set_index("scan_id").latency
        gi = g.set_index("scan_id")
        out[k] = dict(m5=round(float(g.latency.mean()), 2), median=float(g.latency.median()), fa=int(dd[dd.cls == 0].false_alarm.sum()),
                      valid=int((g.outcome == "valid").sum()), premature=int((g.outcome == "premature").sum()), missed=int((g.outcome == "missed").sum()),
                      strict=round(strict_cv(Pd, ents)[1]["mean"], 2),
                      by_class={c: round(float(gi.latency[[s for s in gi.index if ents[s]["degradation_class"] == c]].mean()), 1) for c in (1, 2, 3, 4)},
                      by_pitch={p: round(float(gi.latency[[s for s in gi.index if ents[s]["pixel_size_nm"] == p]].mean()), 1) for p in (1.0, 5.0)},
                      by_source={src: round(float(gi.latency[[s for s in gi.index if ents[s].get("sample_source") == src]].mean()), 1)
                                 for src in sorted({ents[s].get("sample_source") for s in gi.index})})
    out["paired_Seam40_minus_Prime05"] = C.boot((L["Seam40"] - L["Prime05"]).values, n=4000, seed=2026121722)
    out["paired_Seam40_minus_Fusion"] = C.boot((L["Seam40"] - L["Fusion"]).values, n=4000, seed=2026121722)
    return out


def fold_cv(es, D, keep, far):
    """per-fold official tau from the other folds' clean peaks WITHIN the kept subset (as in the package's check.py)."""
    fo = cv_eval.fold_of(); idx = [i for i, e in enumerate(es) if keep(e)]; out = {}; L = {}
    for k, P in D.items():
        lat = {}
        for f in range(cv_eval.N_FOLDS):
            pk = sorted((float(P[i].max()) for i in idx if fo[es[i]["scan_id"]] != f and es[i]["degradation_class"] == 0), reverse=True)
            tau = float(np.nextafter(pk[0], np.inf)) if far == 0 else C.metrics.calibrate_threshold(pk, far)
            for i in idx:
                if fo[es[i]["scan_id"]] == f:
                    hit = np.flatnonzero(P[i] >= tau); t = int(hit[0]) if hit.size else -1
                    lat[i] = (t, C.metrics.latency(t, es[i]["onset_line"], C.N) if es[i]["degradation_class"] > 0 else None)
        dg = [i for i in idx if es[i]["degradation_class"] > 0]
        oc = [lat[i][1][1] for i in dg]; v = np.array([lat[i][1][0] for i in dg]); L[k] = v
        out[k] = dict(mean=round(float(v.mean()), 2), median=float(np.median(v)), fa=int(sum(lat[i][0] >= 0 for i in idx if es[i]["degradation_class"] == 0)),
                      valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"), n_deg=len(dg),
                      by_class={c: round(float(np.mean([lat[i][1][0] for i in dg if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)})
    out["paired_Seam40_minus_Prime05"] = C.boot(L["Seam40"] - L["Prime05"], n=4000, seed=2026121722)
    return out


res = {}
es, D = dets("train")
res["cv150"] = cv(es, D, lambda e: True)
res["cv150_subsetscorer_check"] = fold_cv(es, D, lambda e: True, 0.05)
res["cv132_analytic"] = {f"far{far}": fold_cv(es, D, lambda e: e.get("sample_source") == "analytic", far) for far in (0.05, 0.0)}
res["train_clean_max_R_by_source"] = {}
ids, R = sup("train")
for i, e in enumerate(es):
    if e["degradation_class"] == 0:
        res["train_clean_max_R_by_source"].setdefault(e.get("sample_source"), []).append(round(float(R[i].max()), 1))
if all(sup(n) is not None for n in ("synthB", "synthD", "synthE", "obsDev", "obsE", "obsTrain")):
    lat = {}; tauE = {}
    for n in ("synthB", "synthD", "synthE"):
        es, D = dets(n)
        for k, P in D.items():
            m5, l5 = C.score(es, P); ms, _ = C.score(es, P, 0); oc = [v[1] for v in l5.values()]
            res.setdefault("synth", {}).setdefault(k, {})[n] = dict(m5=round(m5, 2), strict=round(ms, 2), premature=oc.count("premature"), missed=oc.count("missed"),
                                                                    clean_scans_R_ge_40=None if k != "Seam40" else int(sum(sup(n)[1][i].max() >= 40 for i, e in enumerate(es) if e["degradation_class"] == 0)),
                                                                    by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)})
            lat[(k, n)] = np.array([l5[i][0] for i in sorted(l5)])
            if n == "synthE":
                tauE[k] = C.tau_of(es, P)
    for k in ("Fusion", "Prime05", "Seam40"):
        r = res["synth"][k]
        r["pooled_weighted"] = round(float(np.mean(np.concatenate([lat[(k, n)] for n in ("synthB", "synthD", "synthE")]))), 2)
        r["strict_weighted"] = round(float(np.average([r[n]["strict"] for n in ("synthB", "synthD", "synthE")], weights=[400, 400, 800])), 2)
    for ref in ("Fusion", "Prime05"):
        res["synth"][f"paired_Seam40_minus_{ref}"] = C.boot(np.concatenate([lat[("Seam40", n)] - lat[(ref, n)] for n in ("synthB", "synthD", "synthE")]), n=4000, seed=2026121722)
    for n in ("obsDev", "obsE", "obsTrain"):
        es, D = dets(n)
        for k, P in D.items():
            h = [i for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"]
            d = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
            res.setdefault("obs", {}).setdefault(k, {})[n] = dict(healthy_alarms=int(sum(P[i].max() >= tauE[k] for i in h)), n_healthy=len(h),
                                                                  by_scenario={sc: int(sum(P[i].max() >= tauE[k] for i in h if es[i].get("scenario") == sc)) for sc in sorted({es[i].get("scenario") for i in h})},
                                                                  degraded_detected=int(sum(P[i].max() >= tauE[k] for i in d)), n_degraded=len(d))
    for k in ("Fusion", "Prime05", "Seam40"):
        res["obs"][k]["healthy_total"] = sum(res["obs"][k][n]["healthy_alarms"] for n in ("obsDev", "obsE", "obsTrain"))
    c, s, o = res["cv150"], res["synth"], res["obs"]
    res["decision"] = dict(cv_ci_upper_lt_0=bool(c["paired_Seam40_minus_Prime05"][1][1] < 0),
                           synth_pooled_le_prime05=bool(s["Seam40"]["pooled_weighted"] <= s["Prime05"]["pooled_weighted"]),
                           obs_healthy_le_prime05_plus_3=bool(o["Seam40"]["healthy_total"] <= o["Prime05"]["healthy_total"] + 3),
                           strict_le_prime05_plus_10=bool(s["Seam40"]["strict_weighted"] <= s["Prime05"]["strict_weighted"] + 10))
    res["decision"]["replaces_prime05"] = all(res["decision"].values())
print(json.dumps(res, indent=1, default=float))
(MET / "exp22_a15_seam40.json").write_text(json.dumps(res, indent=1, default=float))
