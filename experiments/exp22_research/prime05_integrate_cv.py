"""[Prime05 variant of fusion_integrate_cv.py] Integrated classification for the Fusion candidate on official train (5-fold CV), compared with bagD (user item 3).

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_research/fusion_integrate_cv.py

Identical procedure to experiments/exp22_integrate/run.py (exp05 LR_aug trained per fold on the other folds' degraded
scans, applied at the detector's trigger line with the per-fold 5 % tau; untriggered -> class 0), with the trigger taken
from bagD (reproduces macro-F1 0.519) or from Fusion (numpy float64 p_deg saved by fusion_engineering_audit.py).
Radius / surface: E5 reads only the streaming tip bounds, not p_deg; identity of finalize() is verified per scan in
fusion_engineering_audit.py, so the exp22 numbers (radius 8.40 nm, surface 2.92 nm) carry over unchanged.
Official val and synthC are not used.
"""
import importlib.util
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
sys.path.insert(0, str(ROOT / "experiments" / "exp20_selection"))
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.preprocessing.decode_cache import labels  # noqa: E402
import obs_eval as O  # noqa: E402
from select_and_compare import P_of, llr_stream  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
x5 = importlib.util.module_from_spec(spec)
sys.modules["exp05run"] = x5
spec.loader.exec_module(x5)
ENTS = {e["scan_id"]: e for e in labels("train")}
DP, MET = paths.DATA_PROCESSED, paths.RESULTS / "metrics"


def classify(trig, D, folds):
    deg = [s for s in ENTS if ENTS[s]["degradation_class"] > 0]
    cl = {}
    for f in range(cv_eval.N_FOLDS):
        X, y, pt = [], [], []
        for s in [s for s in deg if folds[s] != f]:
            for l in x5.LAGS_AUG:
                X.append(D[s][min(ENTS[s]["onset_line"] + l, 1000)]); y.append(ENTS[s]["degradation_class"]); pt.append(ENTS[s]["pixel_size_nm"])
        m = x5.fit("LR_aug", np.array(X), np.array(y), pt)
        for s in [s for s in ENTS if folds[s] == f]:
            cl[s] = 0 if trig[s] < 0 else 1 + int(np.argmax(x5.predict(m, D[s][int(trig[s])], ENTS[s]["pixel_size_nm"])))
    return cl


def main():
    folds = cv_eval.fold_of()
    bag = pickle.loads((DP / "final" / "tipguard_bagD.pkl").read_bytes())
    es_t, X_t = O.load("train")
    Pb = {s: np.asarray(v, np.float64) for s, v in P_of(llr_stream(bag["members"], X_t), bag["k"]).items()}
    with np.load(DP / "exp22" / "fusion_np64_train_pdeg.npz") as a:
        Pf = {s: a[s] for s in ENTS}
    with np.load(DP / "exp22" / "prime05_np64_train_pdeg.npz") as a:
        Pp = {s: a[s] for s in ENTS}
    trig = {nm: cv_eval._rows(P, None).set_index("scan_id").trig.to_dict() for nm, P in (("bagD", Pb), ("fusion", Pf), ("prime05", Pp))}
    D = {}
    z = np.load(x5.OUT / "descriptors.npz")
    for k in z.files:
        s, c = k.rsplit("__", 1)
        D.setdefault(s, {})[int(c)] = z[k]
    need = {}
    for t in trig.values():
        for s in ENTS:
            if t[s] >= 0 and int(t[s]) not in D.get(s, {}):
                need.setdefault(s, set()).add(int(t[s]))
    with ProcessPoolExecutor(1) as pool:
        for s, dd in pool.map(x5.desc_job, [(ENTS[s], sorted(v)) for s, v in need.items()]):
            D.setdefault(s, {}).update(dd)
    ids = list(ENTS)
    t5 = np.array([ENTS[s]["degradation_class"] for s in ids])
    pred = {nm: np.array([c[s] for s in ids]) for nm, c in ((nm, classify(trig[nm], D, folds)) for nm in trig)}
    out = {}
    rng = np.random.default_rng(20261215)
    idx = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
    for nm, p in pred.items():
        bs = [metrics.macro_f1(t5[i], p[i]) for i in idx]
        deg_tr = [j for j, s in enumerate(ids) if t5[j] > 0 and trig[nm][s] >= 0]
        out[nm] = dict(macro_f1=float(metrics.macro_f1(t5, p)), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                       confusion=metrics.confusion_matrix(t5, p).tolist(), n_triggered_degraded=len(deg_tr),
                       acc4_on_triggered_degraded=float(np.mean([p[j] == t5[j] for j in deg_tr])))
    d = [metrics.macro_f1(t5[i], pred["fusion"][i]) - metrics.macro_f1(t5[i], pred["bagD"][i]) for i in idx]
    d2 = [metrics.macro_f1(t5[i], pred["prime05"][i]) - metrics.macro_f1(t5[i], pred["fusion"][i]) for i in idx]
    out["paired_prime05_minus_fusion"] = dict(diff=out["prime05"]["macro_f1"] - out["fusion"]["macro_f1"],
                                              ci95=[float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))])
    out["gate_F1_ge_fusion_minus_0.03"] = bool(out["prime05"]["macro_f1"] >= out["fusion"]["macro_f1"] - 0.03)
    out["paired_fusion_minus_bagD"] = dict(diff=out["fusion"]["macro_f1"] - out["bagD"]["macro_f1"],
                                           ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    assert abs(out["bagD"]["macro_f1"] - 0.519) < 0.0015, out["bagD"]["macro_f1"]
    out["note"] = "radius/surface unchanged by construction (finalize independent of p_deg; verified in the engineering audit)"
    print(json.dumps(out, indent=1), flush=True)
    (MET / "exp22_prime05_integrate_cv.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
