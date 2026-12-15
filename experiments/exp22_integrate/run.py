"""EXP22 part 1: CV evaluation of the full frozen TipGuard pipeline on the 150 official-train scans.

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_integrate/run.py

* p_deg: frozen bagD (k=1, clip 5, s0 10), offline-cached feature path (online == offline is verified in build_full.py).
* Trigger: official predicted_onset with the shared per-fold tau (training-fold clean scans, 5 %).
* class: exp05 LR_aug classifier trained per fold on the other 4 folds' degraded scans, applied at the bagD trigger line
  (as exp11, which used the exp09 triggers). Untriggered -> class 0.
* radius / surface: exp06 variant E5 (per-fold model, cached CV radius) scored with the official radius_rmse / surface_rmse.
Official val is not used. Uses at most 2 worker processes.
"""
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
sys.path.insert(0, str(ROOT / "experiments" / "exp20_selection"))
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
import obs_eval as O  # noqa: E402
from select_and_compare import P_of, llr_stream  # noqa: E402
import pickle  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
x5 = importlib.util.module_from_spec(spec)
sys.modules["exp05run"] = x5
spec.loader.exec_module(x5)

MET = paths.RESULTS / "metrics"
STRUTH = paths.DATA_PROCESSED / "synth" / "train_truth"
RTRUTH = np.load(paths.DATA_PROCESSED / "exp06" / "radius_truth_train.npz")
E5CV = np.load(paths.DATA_PROCESSED / "exp06" / "e5_radius_cv.npz")
ENTS = {e["scan_id"]: e for e in labels("train")}
METHOD = "exp22_tipguard_full"


def surf_job(sid):
    paths.use_official_code()
    from evaluation.metrics import surface_rmse
    from src.models.reconstruction import surface_from_radius
    e = ENTS[sid]
    S = np.load(STRUTH / f"{sid}.npz")["true_surface"].astype(np.float64)
    tr, re = load_scan("train", sid)
    tr, re = np.asarray(tr, np.float64), np.asarray(re, np.float64)
    with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz") as a:
        base = a["surface"].astype(np.float64)
    ours = surface_from_radius(tr, re, E5CV[sid].astype(float), e["pixel_size_nm"])
    y0 = e["onset_line"]
    return dict(scan_id=sid, cls=e["degradation_class"], baseline=surface_rmse(base, S, y0), ours=surface_rmse(ours, S, y0))


def summ(v):
    v = np.asarray(v, float)
    return dict(n=int(v.size), mean=float(v.mean()), median=float(np.median(v)))


def paired(a, b, n=2000):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(cv_eval.SEED)
    boots = [rng.choice(d, d.size).mean() for _ in range(n)]
    return dict(mean_diff=float(d.mean()), ci95=[float(x) for x in np.percentile(boots, [2.5, 97.5])], n_better=int((d < 0).sum()), n=int(d.size))


def main():
    folds = cv_eval.fold_of()
    bag = pickle.loads((paths.DATA_PROCESSED / "final" / "tipguard_bagD.pkl").read_bytes())
    es_t, X_t = O.load("train")
    P = P_of(llr_stream(bag["members"], X_t), bag["k"])
    pdeg = {s: np.asarray(P[s], np.float64) for s in ENTS}
    df = cv_eval._rows(pdeg, None).set_index("scan_id")
    trig = df.trig.to_dict()
    ref = pd.read_csv(cv_eval.LB_DIR / "exp20_bagD_k1_per_scan.csv").set_index("scan_id")
    assert (ref.loc[df.index, "trig"] == df.trig).all(), "trigger mismatch vs exp20_bagD_k1"
    d = df[df.cls > 0]
    det = dict(latency_mean=float(d.latency.mean()), latency_median=float(d.latency.median()),
               n_false_alarms=int(df[df.cls == 0].false_alarm.sum()), n_clean=int((df.cls == 0).sum()),
               valid=int((d.outcome == "valid").sum()), premature=int((d.outcome == "premature").sum()), missed=int((d.outcome == "missed").sum()))
    assert round(det["latency_mean"], 1) == 162.0 and det["n_false_alarms"] == 2 and (det["valid"], det["premature"], det["missed"]) == (90, 13, 17), det
    print("detection reproduced:", det, flush=True)

    # --- classifier per fold, applied at bagD triggers
    D = {}
    z = np.load(x5.OUT / "descriptors.npz")
    for k in z.files:
        s, c = k.rsplit("__", 1)
        D.setdefault(s, {})[int(c)] = z[k]
    need = [(ENTS[s], [int(trig[s])]) for s in ENTS if trig[s] >= 0 and int(trig[s]) not in D.get(s, {})]
    with ProcessPoolExecutor(2) as pool:
        for s, dd in pool.map(x5.desc_job, need):
            D.setdefault(s, {}).update(dd)
    deg = [s for s in ENTS if ENTS[s]["degradation_class"] > 0]
    ids = list(ENTS)
    cl = {}
    for f in range(cv_eval.N_FOLDS):
        X, y, pt = [], [], []
        for s in [s for s in deg if folds[s] != f]:
            for l in x5.LAGS_AUG:
                X.append(D[s][min(ENTS[s]["onset_line"] + l, 1000)]); y.append(ENTS[s]["degradation_class"]); pt.append(ENTS[s]["pixel_size_nm"])
        m = x5.fit("LR_aug", np.array(X), np.array(y), pt)
        for s in [s for s in ENTS if folds[s] == f]:
            v = np.zeros(5)
            if trig[s] >= 0:
                v[1:] = x5.predict(m, D[s][int(trig[s])], ENTS[s]["pixel_size_nm"])
            v[1:] = v[1:] / v[1:].sum() if v[1:].sum() > 0 else 0.25
            cl[s] = v
    peaks = {f: [float(pdeg[s].max()) for s, ff in folds.items() if ff != f and ENTS[s]["degradation_class"] == 0] for f in range(cv_eval.N_FOLDS)}
    bd = json.loads((MET / "exp22_build_full.json").read_text()) if (MET / "exp22_build_full.json").exists() else {}
    ms = bd.get("ms_per_line_incl_finalize_mean")
    rep = cv_eval.evaluate(METHOD, pdeg, cl, ms_per_line=ms, trained=True, calib_peaks_by_fold=peaks,
                           config_path="experiments/exp22_integrate/run.py",
                           notes="frozen bagD + exp05 LR_aug type classifier (fold-trained on official train, applied at bagD triggers). "
                                 "trained=True because the classifier uses official-train labels; tau is unaffected (bagD never saw official "
                                 "data, so the supplied calib peaks equal the plain training-fold clean peaks). ms_per_line = full detector incl. finalize.")
    cv_eval.build_leaderboard()
    t5 = np.array([ENTS[s]["degradation_class"] for s in ids])
    p5 = np.array([0 if trig[s] < 0 else 1 + int(np.argmax(cl[s][1:])) for s in ids])
    assert abs(metrics.macro_f1(t5, p5) - rep["macro_f1"]) < 1e-9
    rng = np.random.default_rng(20261215)
    n = len(ids)
    bs = [metrics.macro_f1(t5[i], p5[i]) for i in (rng.integers(0, n, n) for _ in range(2000))]
    cm = metrics.confusion_matrix(t5, p5)
    trg = [s for s in deg if trig[s] >= 0]
    cls_res = dict(macro_f1=rep["macro_f1"], ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   f1_by_class=rep["f1_by_class"], confusion_5x5_true_by_pred=cm.tolist(),
                   acc4_on_triggered_degraded=float(np.mean([1 + int(np.argmax(cl[s][1:])) == ENTS[s]["degradation_class"] for s in trg])),
                   n_triggered_degraded=len(trg))
    print("classification:", json.dumps(cls_res), flush=True)

    # --- radius (official radius_rmse, classes 1-2, 60 scans) E5 CV vs official baseline
    r_ours, r_base, r_cls = [], [], []
    for s in RTRUTH.files:
        e = ENTS[s]
        with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{s}.npz") as a:
            rb = a["tip_radius_per_line"].astype(float)
        r_ours.append(metrics.radius_rmse(E5CV[s], RTRUTH[s], e["onset_line"]))
        r_base.append(metrics.radius_rmse(rb, RTRUTH[s], e["onset_line"]))
        r_cls.append(e["degradation_class"])
    radius = dict(E5_cv=summ(r_ours), official_baseline=summ(r_base), paired_E5_minus_baseline=paired(r_ours, r_base),
                  E5_by_class={str(c): summ([v for v, k in zip(r_ours, r_cls) if k == c]) for c in (1, 2)})
    print("radius:", json.dumps(radius), flush=True)

    # --- surface (official surface_rmse, degraded analytic scans with truth)
    sids = [s for s in deg if ENTS[s]["sample_source"] == "analytic" and "true_surface" in np.load(STRUTH / f"{s}.npz").files]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(surf_job, sids))
    sdf = pd.DataFrame(rows)
    sdf.to_csv(MET / "exp22_surface_per_scan.csv", index=False)
    surface = dict(E5_erosion_cv=summ(sdf.ours), official_baseline=summ(sdf.baseline), paired_ours_minus_baseline=paired(sdf.ours, sdf.baseline),
                   by_class={str(c): dict(ours=summ(g.ours), baseline=summ(g.baseline)) for c, g in sdf.groupby("cls")},
                   coverage=f"{len(sids)} degraded analytic train scans with verified truth (SimuScan/afMLevel excluded)")
    print("surface:", json.dumps(surface), flush=True)

    out = dict(detection=det, leaderboard_delta_vs_baseline=dict(mean=rep.get("delta_mean_latency_vs_baseline"), ci95=rep.get("delta_95ci")),
               classification=cls_res, radius_rmse_nm=radius, surface_rmse_nm=surface, ms_per_line_full_detector=ms,
               notes="CV: shared folds, per-fold tau, per-fold classifier and E5; detector p_deg from the offline cached path (online==offline checked in build_full.py).")
    (MET / "exp22_integrate.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
