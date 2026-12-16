"""A19 (prereg 5cc8e84): arms C, C+N1, C+E1, C+N1+E1 (N1/E1 = 0.90 alarms from TipGuard_N1_E1.zip, frozen; flags from a19_flags.py).
Train CV150 uses the DEPLOYED streaming p_deg of C (stream_train_pdeg_C.npz; the exp09 train feature cache is stale on 30 scans).
Dev sets (synth/obs; caches equal the live code) use the A18 cached arm C. Criteria as A18, parent = C, plus: no add-on activation on
any clean official-train scan."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from a18_eval import arms as a18_arms, first, C, cv_eval  # noqa: E402
SYN, OBS = ("synthB", "synthD", "synthE"), ("obsDev", "obsE", "obsTrain")
NEW = ("C+N1", "C+E1", "C+N1+E1")


def arms(name):
    es, P18, _ = a18_arms(name); ids = [e["scan_id"] for e in es]
    with np.load(C.paths.DATA_PROCESSED / "exp22" / f"a19_flags_{name}.npz") as a:
        assert [str(v) for v in a["ids"]] == ids; n1, e1, dt2 = a["n1"], a["e1"], a["dt2"]
    c = np.asarray(P18["C"], np.float64)
    if name == "train":
        with np.load(C.paths.DATA_PROCESSED / "exp22" / "stream_train_pdeg_C.npz") as a:
            c = np.stack([a[s] for s in ids])
    P = {"C": c, "C+N1": np.maximum(c, 0.9 * n1), "C+E1": np.maximum(c, 0.9 * e1), "C+N1+E1": np.maximum(c, 0.9 * (n1 | e1))}
    return es, P, dict(n1=n1, e1=e1, dt2=dt2)


def cv(es, P, far):
    fo = cv_eval.fold_of(); idx = range(len(es)); cl = [i for i in idx if es[i]["degradation_class"] == 0]
    dg = [i for i in idx if es[i]["degradation_class"] > 0]; res, L, taus = {}, {}, {}
    for k in P:
        taus[k] = {}
        for f in range(cv_eval.N_FOLDS):
            pk = sorted((float(P[k][i].max()) for i in cl if fo[es[i]["scan_id"]] != f), reverse=True)
            taus[k][f] = float(np.nextafter(pk[0], np.inf)) if far == 0 else C.metrics.calibrate_threshold(pk, far)
        trig = {i: first(P[k][i] >= taus[k][fo[es[i]["scan_id"]]]) for i in idx}
        lat = {i: C.metrics.latency(trig[i], es[i]["onset_line"], C.N) for i in dg}
        oc = [lat[i][1] for i in dg]; v = np.array([lat[i][0] for i in dg]); L[k] = (v, trig)
        res[k] = dict(mean=round(float(v.mean()), 2), median=float(np.median(v)), fa=int(sum(trig[i] >= 0 for i in cl)), valid=oc.count("valid"),
                      premature=oc.count("premature"), missed=oc.count("missed"), taus=[round(t, 6) for t in taus[k].values()],
                      tau_above_0p90=[t > 0.9 for t in taus[k].values()],
                      by_class={c: round(float(np.mean([lat[i][0] for i in dg if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)},
                      by_source={s: round(float(np.mean([lat[i][0] for i in dg if es[i].get("sample_source") == s])), 1) for s in sorted({es[i].get("sample_source") for i in dg})})
    for k in NEW:
        d = L[k][0] - L["C"][0]
        direct = np.array([C.metrics.latency(first(P[k][i] >= taus["C"][fo[es[i]["scan_id"]]]), es[i]["onset_line"], C.N)[0] for i in dg]) - L["C"][0]
        res[f"{k}_vs_C"] = dict(paired=C.boot(d, n=4000, seed=2026121722), better_tied_worse=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())],
                                without_top2=round(float(np.sort(d)[2:].mean()), 2), direct_sum=int(direct.sum()), recal_sum=int((d - direct).sum()),
                                changed=[dict(scan=es[i]["scan_id"], cls=es[i]["degradation_class"], pitch=es[i]["pixel_size_nm"], src=es[i].get("sample_source"),
                                              onset=es[i]["onset_line"], trig_C=L["C"][1][i], trig=L[k][1][i], delta=int(d[j])) for j, i in enumerate(dg) if d[j] != 0])
    return res


def main():
    out = {}
    es, P, F = arms("train")
    out["cv150"], out["cv150_strict"] = cv(es, P, 0.05), cv(es, P, 0.0)
    out["train_clean_activations"] = {}
    for src in sorted({e.get("sample_source") for e in es}):
        cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("sample_source") == src]
        out["train_clean_activations"][src] = dict(n_clean=len(cl), **{a: [es[i]["scan_id"] for i in cl if F[a][i].any()] for a in ("n1", "e1", "dt2")})
    dg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
    out["train_degraded_activations"] = {a: int(sum(F[a][i].any() for i in dg)) for a in ("n1", "e1", "dt2")}
    lat, tauE = {}, {}
    for n in SYN:
        es, P, F = arms(n)
        for k, Pk in P.items():
            m5, l5 = C.score(es, Pk); ms, _ = C.score(es, Pk, 0); oc = [v[1] for v in l5.values()]
            out.setdefault("synth", {}).setdefault(k, {})[n] = dict(m5=round(m5, 2), strict=round(ms, 2), tau=round(C.tau_of(es, Pk), 6),
                                                                    premature=oc.count("premature"), missed=oc.count("missed"),
                                                                    by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)})
            lat[(k, n)] = np.array([l5[i][0] for i in sorted(l5)])
            if n == "synthE":
                tauE[k] = C.tau_of(es, Pk)
        cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
        out.setdefault("synth_clean_activations", {})[n] = {a: int(sum(F[a][i].any() for i in cl)) for a in ("n1", "e1", "dt2")} | {"n_clean": len(cl)}
    for k in P:
        r = out["synth"][k]
        r["pooled"] = round(float(np.mean(np.concatenate([lat[(k, n)] for n in SYN]))), 2)
        r["strict_weighted"] = round(float(np.average([r[n]["strict"] for n in SYN], weights=[400, 400, 800])), 2)
    for k in NEW:
        d = np.concatenate([lat[(k, n)] - lat[("C", n)] for n in SYN])
        out["synth"][f"{k}_vs_C"] = dict(paired=C.boot(d, n=4000, seed=2026121722), without_top2=round(float(np.sort(d)[2:].mean()), 2),
                                         per_set={n: round(out["synth"][k][n]["m5"] - out["synth"]["C"][n]["m5"], 2) for n in SYN})
    for n in OBS:
        es, P, F = arms(n)
        h = [i for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") != "S0"]
        out.setdefault("obs_healthy_activations", {})[n] = dict(n_healthy=len(h), **{a: {sc: int(sum(F[a][i].any() for i in h if es[i]["scenario"] == sc)) for sc in ("S1", "S2", "S3")} for a in ("n1", "e1", "dt2")})
        for k, Pk in P.items():
            out.setdefault("obs", {}).setdefault(k, {})[n] = dict(healthy_alarms=int(sum(Pk[i].max() >= tauE[k] for i in h)),
                                                                  degraded_detected=int(sum(Pk[i].max() >= tauE[k] for i, e in enumerate(es) if e["degradation_class"] > 0)))
    for k in P:
        out["obs"][k]["healthy_total"] = sum(out["obs"][k][n]["healthy_alarms"] for n in OBS)
    noclean = {a: not any(v[a] for v in out["train_clean_activations"].values()) for a in ("n1", "e1")}
    for k in NEW:
        c, s = out["cv150"][f"{k}_vs_C"], out["synth"]
        out.setdefault("decision", {})[k] = dict(cv_ci_upper_lt_0=bool(c["paired"][1][1] < 0), synth_pooled_le_C_minus_2=bool(s[k]["pooled"] <= s["C"]["pooled"] - 2),
                                                 obs_healthy_le_C_plus_3=bool(out["obs"][k]["healthy_total"] <= out["obs"]["C"]["healthy_total"] + 3),
                                                 strict_le_C_plus_10=bool(s[k]["strict_weighted"] <= s["C"]["strict_weighted"] + 10),
                                                 cv_without_top2_le_0=bool(c["without_top2"] <= 0),
                                                 no_clean_train_activation=all(noclean[a] for a in ("n1", "e1") if a in k.lower().replace("c+", "").split("+")))
        out["decision"][k]["passes"] = all(out["decision"][k].values())
    (C.paths.RESULTS / "metrics" / "exp22_a19_n1e1.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
