"""Reproduce the official-train 5-fold CV of the shipped detectors by streaming every official train scan row by row.
  python reproduce_train_cv.py [--workers 6]
Needs the official challenge package at $TIPGUARD_OFFICIAL_ROOT and the decoded train cache
(python -m src.preprocessing.decode_cache --split train --workers 4). Train split only; never decode or score validation.
CV protocol: frozen folds configs/cv_folds_train.json; fold f is scored with tau calibrated by the OFFICIAL rule
(evaluation.metrics.calibrate_threshold, FAR 0.05) on the clean scans of the other four folds; strict = just above their max clean peak."""
import argparse, json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
paths.use_official_code()
from evaluation import metrics  # noqa: E402
BUNDLE = ROOT / "weights" / "tipguard_ps40_dt1_sohgb_full.pkl"


def stream(sid):
    from src.models.tipguard_ps40_dt1 import PS40DT1Detector
    from src.models.tipguard_ps40_dt1_geom import PS40DT1GeomDetector
    b = pickle.loads(BUNDLE.read_bytes()); e = {x["scan_id"]: x for x in labels("train")}[sid]
    tr, re = (np.array(a) for a in load_scan("train", sid))
    info = {"pixel_size_nm": e["pixel_size_nm"], "n_lines": tr.shape[0], "n_columns": tr.shape[1]}   # blind input
    out = {}
    for name, cls in (("C_geom", PS40DT1GeomDetector), ("A_fallback", PS40DT1Detector)):
        d = cls(dict(info), b); out[name] = np.array([d.step(y, tr[y], re[y])[0] for y in range(tr.shape[0])])
    return sid, out


def cv(P, ents, folds, strict):
    taus = {}
    for f in range(5):
        pk = sorted((float(P[s].max()) for s in ents if ents[s]["degradation_class"] == 0 and folds[s] != f), reverse=True)
        taus[f] = float(np.nextafter(pk[0], np.inf)) if strict else metrics.calibrate_threshold(pk, 0.05)
    lat, oc, fa = [], [], 0
    for s, e in ents.items():
        h = np.flatnonzero(P[s] >= taus[folds[s]]); t = int(h[0]) if h.size else -1
        if e["degradation_class"] == 0:
            fa += t >= 0; continue
        l, o = metrics.latency(t, e["onset_line"], 1024)
        lat.append(l); oc.append(o)
    return dict(mean=round(float(np.mean(lat)), 2), false_alarms=fa, valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    ents = {e["scan_id"]: e for e in labels("train")}
    folds = json.loads((ROOT / "configs" / "cv_folds_train.json").read_text())
    folds = {k: int(v) for k, v in folds.items()}
    with ProcessPoolExecutor(a.workers) as pool:
        R = dict(pool.map(stream, list(ents), chunksize=2))
    res = {name: {"5pct": cv({s: R[s][name] for s in ents}, ents, folds, False), "strict": cv({s: R[s][name] for s in ents}, ents, folds, True)}
           for name in ("C_geom", "A_fallback")}
    print(json.dumps(res, indent=1))
    print("expected (development record): C_geom 5% mean 89.33 (FA 3 / valid 101 / premature 12 / missed 7), strict 88.87; "
          "A_fallback 5% mean 90.70 (3 / 101 / 12 / 7), strict 90.27")


if __name__ == "__main__":
    main()
