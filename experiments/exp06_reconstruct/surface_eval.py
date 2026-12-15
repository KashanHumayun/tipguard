"""EXP06 surface reconstruction on OFFICIAL train scans with verified truth (analytic only).

Truth: data/processed/synth/train_truth/<scan>.npz (true_surface; regenerated bit-exactly from
surface_seed by exp04). SimuScan/afMLevel scans have no truth and are excluded.
Metric: official evaluation.metrics.surface_rmse over rows >= y0 (degraded scans only).
E5 radius per scan comes from the shared 5-fold CV (model fitted on training-fold class 1-2 scans).

Run: OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/surface_eval.py
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src import paths
from src.evaluation.cv_eval import fold_of
from src.models.reconstruction import offline_line_features, radius_from_bounds, surface_from_radius
from src.preprocessing.decode_cache import labels, load_scan

R0 = 2.0
ENTS = {e["scan_id"]: e for e in labels("train")}
FOLDS = fold_of()
RTRUTH = np.load(paths.DATA_PROCESSED / "exp06" / "radius_truth_train.npz")
STRUTH = paths.DATA_PROCESSED / "synth" / "train_truth"
OUT = paths.RESULTS / "metrics"
E5_CACHE = paths.DATA_PROCESSED / "exp06" / "e5_radius_cv.npz"


def bounds(sid):
    with np.load(paths.DATA_PROCESSED / "exp03" / "bounds_train" / f"{sid}.npz") as b:
        return b["cert"].astype(float), b["flank"].astype(float)


def e5_cv_radius():
    if E5_CACHE.exists():
        return dict(np.load(E5_CACHE))
    out = {}
    train12 = [s for s in RTRUTH.files]
    for f in range(5):
        tr = [s for s in train12 if FOLDS[s] != f]
        X = np.concatenate([offline_line_features(*bounds(s), ENTS[s]["pixel_size_nm"])[::2] for s in tr])
        y = np.concatenate([RTRUTH[s][::2] for s in tr])
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, y)
        for s, ff in FOLDS.items():
            if ff == f:
                out[s] = radius_from_bounds(*bounds(s), ENTS[s]["pixel_size_nm"], model).astype(np.float32)
    np.savez_compressed(E5_CACHE, **out)
    return out


def one(job):
    sid, r_e5 = job
    paths.use_official_code()
    from evaluation.metrics import surface_rmse
    e = ENTS[sid]
    y0, pitch = e["onset_line"], e["pixel_size_nm"]
    S = np.load(STRUTH / f"{sid}.npz")["true_surface"].astype(np.float64)
    tr, re = load_scan("train", sid)
    tr, re = np.asarray(tr, np.float64), np.asarray(re, np.float64)
    with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz") as a:
        base_surface = a["surface"].astype(np.float64)
    r_true = RTRUTH[sid] if sid in RTRUTH.files else np.full(tr.shape[0], R0)
    res = {}
    t0 = time.perf_counter()
    res["S0_mean_trace_retrace"] = surface_rmse(0.5 * (tr + re), S, y0)
    res["S1_official_baseline"] = surface_rmse(base_surface, S, y0)
    res["S2_levelled_R0_erosion"] = surface_rmse(surface_from_radius(tr, re, np.full(tr.shape[0], R0), pitch), S, y0)
    t1 = time.perf_counter()
    res["S3_levelled_E5_erosion"] = surface_rmse(surface_from_radius(tr, re, r_e5, pitch), S, y0)
    t_e5 = time.perf_counter() - t1
    if sid in RTRUTH.files:
        res["S4_levelled_true_radius_erosion(oracle)"] = surface_rmse(surface_from_radius(tr, re, r_true, pitch), S, y0)
    return [dict(scan_id=sid, cls=e["degradation_class"], pitch=pitch, category=e["sample_category"],
                 method=k, rmse=v, erosion_seconds=t_e5) for k, v in res.items()]


def main():
    r5 = e5_cv_radius()
    sids = [s for s, e in ENTS.items()
            if e["degradation_class"] > 0 and e["sample_source"] == "analytic"
            and "true_surface" in np.load(STRUTH / f"{s}.npz").files]
    print(f"degraded analytic scans with verified truth: {len(sids)}")
    with ProcessPoolExecutor(2) as pool:
        rows = [r for rs in pool.map(one, [(s, r5[s]) for s in sids]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp06_surface_per_scan.csv", index=False)
    summ = df.groupby("method").rmse.agg(["mean", "median"]).round(3)
    for c in (1, 2, 3, 4):
        summ[f"cls{c}_mean"] = df[df.cls == c].groupby("method").rmse.mean().round(3)
    for p in (1.0, 5.0):
        summ[f"{p:g}nm_mean"] = df[df.pitch == p].groupby("method").rmse.mean().round(3)
    print(summ.sort_values("mean").to_string())
    piv = df.pivot_table(index="scan_id", columns="method", values="rmse")
    d = (piv["S3_levelled_E5_erosion"] - piv["S1_official_baseline"]).to_numpy()
    rng = np.random.default_rng(20261215)
    boots = [rng.choice(d, d.size).mean() for _ in range(2000)]
    paired = {"S3_minus_S1_mean": float(d.mean()), "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
              "n_better": int((d < 0).sum()), "n": int(d.size)}
    print("paired S3 - S1:", paired)
    print("erosion seconds/scan (E5 radius): mean %.2f" % df.erosion_seconds.mean())
    (OUT / "exp06_surface_summary.json").write_text(json.dumps(
        {"coverage": f"{len(sids)} degraded analytic train scans (SimuScan/afMLevel excluded: no truth)",
         "summary": summ.to_dict(orient="index"), "paired_S3_vs_S1": paired}, indent=1))


if __name__ == "__main__":
    main()
