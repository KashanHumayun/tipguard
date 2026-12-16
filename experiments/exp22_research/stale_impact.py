"""Stale-cache audit, part 2: impact on official-train CV for every leaderboard detector, and the deployed-path leaderboard.
For each detector, train p_deg is computed with identical float64 code from three evidence sources: the stale exp09 feature cache
("cache", SUPERSEDED), a fresh batch feature_matrix(raw rows) ("batch", explanatory only) and the evidence recorded from the deployed
streaming detector (stream_evidence.py; "deployed" = authoritative). Batch and streaming features agree to <= 1e-11, but values at
tree-split boundaries can flip HGB splits, so only the streaming evidence is used for deployed numbers. Raw-row components (Seam40 support, DT1 flags, Azza's G) do not use
the cache and are shared. The deployed versions of Fusion, A and C are checked against the true streaming detectors
(stream_train_pdeg_<arm>.npz). Decomposition at 5 % and strict, frozen folds, per-fold tau:
  direct = (deployed p on degraded scans, cache p on clean scans => cache taus) - cache CV
  recal  = deployed CV - that hybrid (clean-scan peaks move the taus).
Writes results/metrics/exp22_stale_impact.json and data/processed/exp22/deployed_train_pdeg_<det>.npz."""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import a12_common as C  # noqa: E402
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
DP, FIN = paths.DATA_PROCESSED, paths.DATA_PROCESSED / "final"
DETS = ("bagD", "Fusion", "Prime05", "PS40", "PS40+DT1 (A)", "C = A+geometric")


def evidence(sid):
    from src.preprocessing.decode_cache import labels, load_scan
    from src.models.learned_detector import feature_matrix, llr_from_proba
    from src.models.tipguard_fusion import gru_evidence_offline
    e = {x["scan_id"]: x for x in labels("train")}[sid]; p = e["pixel_size_nm"]
    fus = pickle.loads((FIN / "tipguard_fusion_full.pkl").read_bytes())
    tr, re = (np.array(a) for a in load_scan("train", sid))
    out = {}
    for src, X in (("cache", np.load(DP / "exp09" / "feats" / "train" / f"{sid}.npz")["X"].astype(np.float64)),
                   ("batch", feature_matrix(tr, re, p).astype(np.float64))):
        Lb = np.mean([llr_from_proba(m.predict_proba(X)[:, 1], prior) for m, prior in fus["members"]], axis=0)
        out[src] = (Lb, gru_evidence_offline(X, p, fus["gru"]))
    return sid, out


def det_p(Lb, Lg, R, F1, G):
    from src.models.prime05_readout import predict
    p05 = predict(Lb, Lg); ps40 = np.maximum(p05, np.where(R >= 40, R / (R + 10), 0.0)); A = np.maximum(ps40, 0.9 * F1)
    return {"bagD": C.cusum_P(Lb[None])[0], "Fusion": C.cusum_P((0.5 * Lb + 0.5 * Lg)[None])[0], "Prime05": p05, "PS40": ps40,
            "PS40+DT1 (A)": A, "C = A+geometric": np.maximum(A, np.where(G > 2, 0.999, 0.0))}


def cv(P, es, far, ids):
    fo = cv_eval.fold_of(); cl = [s for s in ids if es[s]["degradation_class"] == 0]; dg = [s for s in ids if es[s]["degradation_class"] > 0]; taus = {}
    for f in range(cv_eval.N_FOLDS):
        pk = sorted((float(P[s].max()) for s in cl if fo[s] != f), reverse=True)
        taus[f] = float(np.nextafter(pk[0], np.inf)) if far == 0 else C.metrics.calibrate_threshold(pk, far)
    trig = {s: (int(np.flatnonzero(P[s] >= taus[fo[s]])[0]) if (P[s] >= taus[fo[s]]).any() else -1) for s in ids}
    L = {s: C.metrics.latency(trig[s], es[s]["onset_line"], C.N) for s in dg}; oc = [L[s][1] for s in dg]
    return dict(mean=round(float(np.mean([L[s][0] for s in dg])), 2), fa=sum(trig[s] >= 0 for s in cl), valid=oc.count("valid"),
                premature=oc.count("premature"), missed=oc.count("missed"), taus=[round(t, 6) for t in taus.values()]), {s: L[s][0] for s in dg}, trig


def main():
    from src.preprocessing.decode_cache import labels
    es = {e["scan_id"]: e for e in labels("train")}; ids = list(es)
    with ProcessPoolExecutor(6) as pool:
        EV = dict(pool.map(evidence, ids, chunksize=2))
    with np.load(DP / "exp22" / "seam40_support_train.npz") as a:
        R = dict(zip([str(v) for v in a["ids"]], a["support"]))
    with np.load(DP / "exp22" / "dt1_flags_train.npz") as a:
        F1 = dict(zip([str(v) for v in a["ids"]], a["flags"].any(-1)))
    with np.load(DP / "exp22" / "geomG_train.npz") as a:
        G = dict(zip([str(v) for v in a["ids"]], a["G"]))
    with np.load(DP / "exp22" / "stream_train_evidence.npz") as a:
        for s in ids:
            EV[s]["deployed"] = (a[f"B__{s}"], a[f"G__{s}"])
    P = {src: {d: {} for d in DETS} for src in ("cache", "batch", "deployed")}
    for s in ids:
        for src in P:
            for d, v in det_p(*EV[s][src], R[s], F1[s], G[s]).items():
                P[src][d][s] = v
    for d in DETS:
        np.savez_compressed(DP / "exp22" / f"deployed_train_pdeg_{d.split(' ')[0].replace('+', '_')}.npz", **P["deployed"][d])
    res = {"parity_vs_streaming": {}}
    for d, arm in (("Fusion", "Fusion"), ("PS40+DT1 (A)", "A"), ("C = A+geometric", "C")):
        with np.load(DP / "exp22" / f"stream_train_pdeg_{arm}.npz") as a:
            res["parity_vs_streaming"][d] = max(float(np.max(np.abs(a[s] - P["deployed"][d][s]))) for s in ids)
    clean = [s for s in ids if es[s]["degradation_class"] == 0]; deg = [s for s in ids if es[s]["degradation_class"] > 0]
    ev_diff = lambda a, b, s: max(float(np.max(np.abs(EV[s][a][0][103:] - EV[s][b][0][103:]))), float(np.max(np.abs(EV[s][a][1][103:] - EV[s][b][1][103:]))))  # noqa: E731
    res["evidence_max_abs"] = {f"{a}_vs_{b}": max(ev_diff(a, b, s) for s in ids) for a, b in (("cache", "deployed"), ("batch", "deployed"), ("cache", "batch"))}
    res["scans_pdeg_differs_1e6"] = {f"{a}_vs_{b}": sum(float(np.max(np.abs(P[a]["PS40+DT1 (A)"][s] - P[b]["PS40+DT1 (A)"][s]))) > 1e-6 for s in ids)
                                     for a, b in (("cache", "deployed"), ("batch", "deployed"), ("cache", "batch"))}
    changed_scans = [s for s in ids if ev_diff("cache", "deployed", s) > 1e-6]
    res["scans_with_changed_evidence"] = dict(total=len(changed_scans), clean=sum(s in clean for s in changed_scans), degraded=sum(s in deg for s in changed_scans),
                                              by_source={src: sum(es[s].get("sample_source") == src for s in changed_scans) for src in sorted({es[s].get("sample_source") for s in ids})})
    lat = {}
    for far, key in ((0.05, "5pct"), (0.0, "strict")):
        res[key] = {}
        for d in DETS:
            pc, pd = P["cache"][d], P["deployed"][d]
            hyb = {s: (pd[s] if es[s]["degradation_class"] > 0 else pc[s]) for s in ids}
            r0, l0, t0 = cv(pc, es, far, ids); r1, l1, _ = cv(hyb, es, far, ids); r2, l2, t2 = cv(pd, es, far, ids)
            lat[(key, d)] = l2
            dd = np.array([l2[s] - l0[s] for s in deg])
            rb, _, _ = cv(P["batch"][d], es, far, ids)
            res[key][d] = dict(cache_SUPERSEDED=r0, batch_explanatory=rb, deployed=r2, delta_mean=round(r2["mean"] - r0["mean"], 2),
                               direct_degraded=round(r1["mean"] - r0["mean"], 2), recalibration_clean=round(r2["mean"] - r1["mean"], 2),
                               deployed_vs_cache_paired=C.boot(dd, n=4000, seed=2026121722),
                               clean_peak_changes=sum(abs(float(pd[s].max()) - float(pc[s].max())) > 1e-9 for s in clean),
                               clean_alarm_changes=[s for s in clean if (t0[s] >= 0) != (t2[s] >= 0)],
                               degraded_trigger_changes=sum(t0[s] != t2[s] for s in deg),
                               changed_events=[dict(scan=s, cls=es[s]["degradation_class"], src=es[s].get("sample_source"), onset=es[s]["onset_line"],
                                                    trig_cache=t0[s], trig_deployed=t2[s], delta=int(l2[s] - l0[s])) for s in deg if l2[s] != l0[s]])
        for x, y in (("C = A+geometric", "PS40+DT1 (A)"), ("PS40+DT1 (A)", "Fusion"), ("C = A+geometric", "Fusion"), ("Fusion", "bagD"), ("PS40", "Prime05"), ("Prime05", "Fusion")):
            d = np.array([lat[(key, x)][s] - lat[(key, y)][s] for s in deg])
            res[key][f"{x} vs {y} (deployed)"] = dict(paired=C.boot(d, n=4000, seed=2026121722), better_tied_worse=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())],
                                                      without_top2=round(float(np.sort(d)[2:].mean()), 2))
    res["tau_internal_deployed"] = {d: float(C.metrics.calibrate_threshold(sorted((float(P["deployed"][d][s].max()) for s in clean), reverse=True), 0.05)) for d in DETS}
    (paths.RESULTS / "metrics" / "exp22_stale_impact.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
