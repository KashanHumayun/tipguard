"""A18 2x2 factorial (prereg + amendment 1): A = PS40+DT1, B = A+DT2, C = A+Azza geometric rule, D = A+DT2+rule.
Official-train CV 150 (frozen folds, per-arm per-fold tau) at 5 % and strict, 132/18 split, direct vs recalibration effects,
changed events; synthB/D/E; obs healthy at synthE tau; overlap / independence analysis; decision per prereg."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import a12_common as C  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402
SYN, OBS = ("synthB", "synthD", "synthE"), ("obsDev", "obsE", "obsTrain")
ARMS = ("A", "B", "C", "D")


def ld(kind, name, key):
    with np.load(C.paths.DATA_PROCESSED / "exp22" / f"{kind}_{name}.npz") as a:
        return [str(v) for v in a["ids"]], a[key]


def arms(name):
    es, Bv, Gv = C.load(name); ids = [e["scan_id"] for e in es]
    comp = {}
    for kind, key in (("seam40_support", "support"), ("dt1_flags", "flags"), ("dt2_flags", "flags"), ("geomG", "G")):
        i2, v = ld(kind, name, key); assert i2 == ids, kind; comp[kind] = v
    R = comp["seam40_support"]; F1 = comp["dt1_flags"].any(-1); F2 = comp["dt2_flags"].any(-1); GG = comp["geomG"] > 2.0
    ps40 = np.maximum(predict(Bv, Gv), np.where(R >= 40, R / (R + 10), 0.0))
    A = np.maximum(ps40, 0.9 * F1); Bp = np.maximum(A, 0.9 * F2)
    P = {"A": A, "B": Bp, "C": np.maximum(A, 0.999 * GG), "D": np.maximum(Bp, 0.999 * GG)}
    return es, P, dict(seam=R >= 40, dt1=F1, dt2=F2, geom=GG, ps40=ps40)


def first(x):
    h = np.flatnonzero(x); return int(h[0]) if h.size else -1


def cv(es, P, far, keep=lambda e: True):
    fo = cv_eval.fold_of(); idx = [i for i, e in enumerate(es) if keep(e)]
    # per-arm fold taus from the kept subset's clean scans
    taus = {}
    for k in P:
        cl = [i for i in idx if es[i]["degradation_class"] == 0]; taus[k] = {}
        for f in range(cv_eval.N_FOLDS):
            pk = sorted((float(P[k][i].max()) for i in cl if fo[es[i]["scan_id"]] != f), reverse=True)
            taus[k][f] = float(np.nextafter(pk[0], np.inf)) if far == 0 else C.metrics.calibrate_threshold(pk, far)
    dg = [i for i in idx if es[i]["degradation_class"] > 0]
    res = {"taus": {k: [round(v, 6) for v in t.values()] for k, t in taus.items()}}
    L = {}
    for k in P:
        trig = {i: first(P[k][i] >= taus[k][fo[es[i]["scan_id"]]]) for i in idx}
        lat = {i: C.metrics.latency(trig[i], es[i]["onset_line"], C.N) for i in dg}
        oc = [lat[i][1] for i in dg]; v = np.array([lat[i][0] for i in dg]); L[k] = (v, trig)
        res[k] = dict(mean=round(float(v.mean()), 2), median=float(np.median(v)), fa=int(sum(trig[i] >= 0 for i in idx if es[i]["degradation_class"] == 0)),
                      valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"),
                      by_class={c: round(float(np.mean([lat[i][0] for i in dg if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)},
                      by_pitch={p: round(float(np.mean([lat[i][0] for i in dg if es[i]["pixel_size_nm"] == p])), 1) for p in (1.0, 5.0)},
                      by_source={s: round(float(np.mean([lat[i][0] for i in dg if es[i].get("sample_source") == s])), 1) for s in sorted({es[i].get("sample_source") for i in dg})})
    for k in ("B", "C", "D"):
        d = L[k][0] - L["A"][0]
        direct = np.array([C.metrics.latency(first(P[k][i] >= taus["A"][fo[es[i]["scan_id"]]]), es[i]["onset_line"], C.N)[0] for i in dg]) - L["A"][0]
        res[f"{k}_vs_A"] = dict(paired=C.boot(d, n=4000, seed=2026121722), improved_tied_worse=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())],
                                without_top2=round(float(np.sort(d)[2:].mean()), 2), direct_sum=int(direct.sum()), recal_sum=int((d - direct).sum()),
                                changed=[dict(scan=es[i]["scan_id"], cls=es[i]["degradation_class"], pitch=es[i]["pixel_size_nm"], src=es[i].get("sample_source"),
                                              onset=es[i]["onset_line"], trig_A=L["A"][1][i], trig=L[k][1][i], delta=int(d[j])) for j, i in enumerate(dg) if d[j] != 0])
    return res


def main():
    out = {}
    es, P, comp = arms("train")
    out["cv150"] = cv(es, P, 0.05); out["cv150_strict"] = cv(es, P, 0.0)
    out["cv132"] = cv(es, P, 0.05, lambda e: e.get("sample_source") == "analytic")
    lat = {}; tauE = {}; overlap = {}
    for n in SYN:
        es, P, comp = arms(n)
        for k, Pk in P.items():
            m5, l5 = C.score(es, Pk); ms, _ = C.score(es, Pk, 0); oc = [v[1] for v in l5.values()]
            out.setdefault("synth", {}).setdefault(k, {})[n] = dict(m5=round(m5, 2), strict=round(ms, 2), premature=oc.count("premature"), missed=oc.count("missed"),
                                                                    by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)},
                                                                    by_pitch={p: round(float(np.mean([l5[i][0] for i in l5 if es[i]["pixel_size_nm"] == p])), 1) for p in (1.0, 5.0)})
            lat[(k, n)] = np.array([l5[i][0] for i in sorted(l5)])
            if n == "synthE":
                tauE[k] = C.tau_of(es, Pk)
        # independence of the geometric rule and DT2 on degraded scans, relative to the earliest Seam40/DT1 row after onset
        for add in ("geom", "dt2"):
            o = overlap.setdefault(add, {}).setdefault(n, dict(fires_after_onset=0, before_seam_dt1=0, same_row=0, after=0, seam_dt1_never=0, lines_earlier=[]))
            for i, e in enumerate(es):
                if e["degradation_class"] == 0:
                    continue
                on = e["onset_line"]; ga = first(comp[add][i][on:]); 
                if ga < 0:
                    continue
                o["fires_after_onset"] += 1
                sd = first((comp["seam"][i] | comp["dt1"][i])[on:])
                if sd < 0:
                    o["seam_dt1_never"] += 1; o["before_seam_dt1"] += 1
                elif ga < sd:
                    o["before_seam_dt1"] += 1; o["lines_earlier"].append(sd - ga)
                elif ga == sd:
                    o["same_row"] += 1
                else:
                    o["after"] += 1
            o["median_lines_earlier"] = float(np.median(o["lines_earlier"])) if o["lines_earlier"] else None
            o.pop("lines_earlier")
    for k in ARMS:
        r = out["synth"][k]
        r["pooled"] = round(float(np.mean(np.concatenate([lat[(k, n)] for n in SYN]))), 2)
        r["strict_weighted"] = round(float(np.average([r[n]["strict"] for n in SYN], weights=[400, 400, 800])), 2)
    for k in ("B", "C", "D"):
        d = np.concatenate([lat[(k, n)] - lat[("A", n)] for n in SYN])
        out["synth"][f"{k}_vs_A"] = dict(paired=C.boot(d, n=4000, seed=2026121722), per_set={n: round(out["synth"][k][n]["m5"] - out["synth"]["A"][n]["m5"], 2) for n in SYN},
                                         without_top2=round(float(np.sort(d)[2:].mean()), 2))
    out["overlap_on_degraded_synth"] = overlap
    for n in OBS:
        es, P, comp = arms(n)
        h = [i for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"]
        dg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
        out.setdefault("raw_activations_healthy", {})[n] = {a: int(sum(comp[a][i].any() for i in h)) for a in ("dt1", "dt2", "geom")}
        for k, Pk in P.items():
            out.setdefault("obs", {}).setdefault(k, {})[n] = dict(healthy_alarms=int(sum(Pk[i].max() >= tauE[k] for i in h)),
                                                                  by_scenario={sc: int(sum(Pk[i].max() >= tauE[k] for i in h if es[i]["scenario"] == sc)) for sc in ("S1", "S2", "S3")},
                                                                  degraded_detected=int(sum(Pk[i].max() >= tauE[k] for i in dg)))
    for k in ARMS:
        out["obs"][k]["healthy_total"] = sum(out["obs"][k][n]["healthy_alarms"] for n in OBS)
    for k in ("B", "C", "D"):
        c, s = out["cv150"][f"{k}_vs_A"], out["synth"]
        out.setdefault("decision", {})[k] = dict(cv_ci_upper_lt_0=bool(c["paired"][1][1] < 0), synth_pooled_le_A_minus_2=bool(s[k]["pooled"] <= s["A"]["pooled"] - 2),
                                                 obs_healthy_le_A_plus_3=bool(out["obs"][k]["healthy_total"] <= out["obs"]["A"]["healthy_total"] + 3),
                                                 strict_le_A_plus_10=bool(s[k]["strict_weighted"] <= s["A"]["strict_weighted"] + 10),
                                                 cv_without_top2_le_0=bool(c["without_top2"] <= 0))
        out["decision"][k]["passes"] = all(out["decision"][k].values())
    (C.paths.RESULTS / "metrics" / "exp22_a18_factorial.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
