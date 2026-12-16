"""Stale-cache audit, part 1: does any train-split cache that fed a FITTED parameter differ from the live (deployed) code?
Compares, for all 150 official train scans:
  exp09 feats (learned-detector features; used for train CV/evidence caches)       vs feature_matrix(live)
  exp03 bounds_train cert/flank (E5 radius-model training inputs)                   vs live apparent_log_radius / FlankBoundStream
  features/train F + exp05/cert (inputs to exp05 type descriptors)                  vs live image_features / apparent_log_radius
  exp05 descriptors.npz (SO-HGB / LR official training rows, onset + lags)          vs descriptors_from_arrays(live arrays)
Writes results/metrics/exp22_stale_inputs.json."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
DP = paths.DATA_PROCESSED


def d(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float("inf")
    both = np.isnan(a) & np.isnan(b)
    x = np.abs(np.where(both, 0, a) - np.where(both, 0, b))
    return float(np.nan_to_num(x, nan=1e9).max()) if x.size else 0.0


def job(sid):
    from src.preprocessing.decode_cache import labels, load_scan
    from src.models.learned_detector import feature_matrix, apparent_log_radius
    from src.features.tip_bounds import FlankBoundStream
    from src.features.line_features import image_features
    from src.models.classifier import descriptors_from_arrays, main_rows
    e = {x["scan_id"]: x for x in labels("train")}[sid]; p = e["pixel_size_nm"]
    tr, re = (np.array(a) for a in load_scan("train", sid))
    out = {}
    Xl = feature_matrix(tr, re, p); Xc = np.load(DP / "exp09" / "feats" / "train" / f"{sid}.npz")["X"]
    out["exp09_X"] = d(Xl, Xc)
    st = FlankBoundStream(p); cert = np.empty(tr.shape[0]); flank = np.empty(tr.shape[0])
    for y in range(tr.shape[0]):
        cert[y] = np.exp(apparent_log_radius(tr[y], re[y], p)); flank[y] = st.update(tr[y], re[y])
    with np.load(DP / "exp03" / "bounds_train" / f"{sid}.npz") as b:
        out["exp03_cert"], out["exp03_flank"] = d(cert, b["cert"]), d(flank, b["flank"])
    F = image_features(tr, re, p).astype(np.float64); Fc = np.load(DP / "features" / "train" / f"{sid}.npz")["F"]
    out["exp01_F"] = d(F, Fc)
    certl = np.array([apparent_log_radius(tr[y], re[y], p) for y in range(tr.shape[0])]); certc = np.load(DP / "exp05" / "cert" / f"{sid}.npy")
    out["exp05_cert"] = d(certl, certc)
    if e["degradation_class"] > 0:
        z = np.load(DP / "exp05" / "descriptors.npz"); main = main_rows(np.asarray(tr, np.float64), np.asarray(re, np.float64))
        keys = [k for k in z.files if k.rsplit("__", 1)[0] == sid]
        out["exp05_desc"] = max(d(descriptors_from_arrays(main, F, certl, int(k.rsplit("__", 1)[1]), 1023, p), z[k]) for k in keys) if keys else None
        out["n_desc"] = len(keys)
    return sid, e["degradation_class"], out


def main():
    from src.preprocessing.decode_cache import labels
    ids = [e["scan_id"] for e in labels("train")]
    with ProcessPoolExecutor(3) as pool:
        R = list(pool.map(job, ids, chunksize=2))
    res = {}
    for key in ("exp09_X", "exp03_cert", "exp03_flank", "exp01_F", "exp05_cert", "exp05_desc"):
        vals = [(s, c, o[key]) for s, c, o in R if o.get(key) is not None]
        bad = [(s, c) for s, c, v in vals if v > 1e-6]
        res[key] = dict(n=len(vals), n_differ=len(bad), n_differ_clean=sum(c == 0 for _, c in bad), n_differ_degraded=sum(c > 0 for _, c in bad),
                        max_abs=max(v for _, _, v in vals), scans=[s for s, _ in bad])
    (paths.RESULTS / "metrics" / "exp22_stale_inputs.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {x: v[x] for x in v if x != "scans"} for k, v in res.items()}))


if __name__ == "__main__":
    main()
