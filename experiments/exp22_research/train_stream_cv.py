"""Official-train CV from the DEPLOYED streaming detectors (live features), replacing cache-based train CV.
Finding (2026-12-16 ~23:30): data/processed/exp09/feats/train (extracted 2026-12-15 12:48, before the core-library commit) differs from the
current feature code on 30/150 scans (flank-bound features log_flank/dev_flank); synth/obs caches match the live code exactly (max diff 0).
This script streams every official train scan row by row through Fusion (tipguard_fusion_full.pkl), A = PS40+DT1 and C = A + geometric
(both on tipguard_ps40_dt1_sohgb_full.pkl), saves p_deg (data/processed/exp22/stream_train_pdeg_<arm>.npz), and recomputes the A18 CV
quantities (5 % and strict, frozen folds, per-fold tau; paired bootstrap 4000, seed 2026121722) next to the cache-based values."""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
import a12_common as C  # noqa: E402
FIN = paths.DATA_PROCESSED / "final"; OUT = paths.DATA_PROCESSED / "exp22"


def stream(sid):
    from src.models.tipguard_fusion import FusionDetector
    from src.models.tipguard_ps40_dt1 import PS40DT1Detector
    from src.models.tipguard_ps40_dt1_geom import PS40DT1GeomDetector
    e = {x["scan_id"]: x for x in labels("train")}[sid]
    tr, re = (np.array(a) for a in load_scan("train", sid))
    info = {"pixel_size_nm": e["pixel_size_nm"], "n_lines": tr.shape[0], "n_columns": tr.shape[1]}
    fb, sb = pickle.loads((FIN / "tipguard_fusion_full.pkl").read_bytes()), pickle.loads((FIN / "tipguard_ps40_dt1_sohgb_full.pkl").read_bytes())
    out = {}
    for arm, cls, b in (("Fusion", FusionDetector, fb), ("A", PS40DT1Detector, sb), ("C", PS40DT1GeomDetector, sb)):
        d = cls(dict(info), b); out[arm] = np.array([d.step(y, tr[y], re[y])[0] for y in range(tr.shape[0])])
    return sid, out


def cv(P, es, far):
    fo = cv_eval.fold_of(); cl = [s for s, e in es.items() if e["degradation_class"] == 0]; taus = {}
    for f in range(cv_eval.N_FOLDS):
        pk = sorted((float(P[s].max()) for s in cl if fo[s] != f), reverse=True)
        taus[f] = float(np.nextafter(pk[0], np.inf)) if far == 0 else C.metrics.calibrate_threshold(pk, far)
    trig = {s: (int(np.flatnonzero(P[s] >= taus[fo[s]])[0]) if (P[s] >= taus[fo[s]]).any() else -1) for s in es}
    dg = [s for s, e in es.items() if e["degradation_class"] > 0]
    L = {s: C.metrics.latency(trig[s], es[s]["onset_line"], C.N) for s in dg}
    oc = [L[s][1] for s in dg]
    return dict(mean=round(float(np.mean([L[s][0] for s in dg])), 2), fa=sum(trig[s] >= 0 for s in cl), valid=oc.count("valid"),
                premature=oc.count("premature"), missed=oc.count("missed"), taus=[round(t, 6) for t in taus.values()]), {s: L[s][0] for s in dg}


def main():
    es = {e["scan_id"]: e for e in labels("train")}
    with ProcessPoolExecutor(6) as pool:
        R = dict(pool.map(stream, list(es), chunksize=2))
    S = {arm: {s: R[s][arm] for s in es} for arm in ("Fusion", "A", "C")}
    for arm, P in S.items():
        np.savez_compressed(OUT / f"stream_train_pdeg_{arm}.npz", **P)
    with np.load(OUT / "geom_np64_train_pdeg.npz") as a:
        cacheC = {s: a[s] for s in es}
    with np.load(OUT / "dt1_np64_train_pdeg.npz") as a:
        cacheA = {s: a[s] for s in es}
    res = {"n_scans_pdeg_differs_from_cache": {"A": sum(float(np.max(np.abs(S["A"][s] - cacheA[s]))) > 1e-6 for s in es),
                                               "C": sum(float(np.max(np.abs(S["C"][s] - cacheC[s]))) > 1e-6 for s in es)}}
    lat = {}
    for far, key in ((0.05, "5pct"), (0.0, "strict")):
        for arm, P in list(S.items()) + [("A_cache", cacheA), ("C_cache", cacheC)]:
            res.setdefault(key, {})[arm], lat[(key, arm)] = cv(P, es, far)
        for x, y in (("C", "A"), ("A", "Fusion"), ("C", "Fusion")):
            d = np.array([lat[(key, x)][s] - lat[(key, y)][s] for s in sorted(lat[(key, x)])])
            res[key][f"{x}_vs_{y}"] = dict(paired=C.boot(d, n=4000, seed=2026121722), better_tied_worse=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())],
                                         without_top2=round(float(np.sort(d)[2:].mean()), 2))
    clean = [s for s, e in es.items() if e["degradation_class"] == 0]
    res["tau_internal_live"] = {arm: float(C.metrics.calibrate_threshold(sorted((float(S[arm][s].max()) for s in clean), reverse=True), 0.05)) for arm in ("A", "C")}
    (paths.RESULTS / "metrics" / "exp22_train_stream_cv.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
