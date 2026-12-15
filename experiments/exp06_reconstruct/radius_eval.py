"""EXP06 radius reconstruction: estimators E0-E5 under scenarios a-d, shared folds, train only.

Run: PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/radius_eval.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src import paths
from src.evaluation.cv_eval import fold_of
from src.models.reconstruction import offline_line_features, isotonic_up
from src.preprocessing.decode_cache import labels

from sklearn.ensemble import HistGradientBoostingRegressor

R0, N = 2.0, 1024
ROOT = paths.PROJECT_ROOT
TRUTH = np.load(paths.DATA_PROCESSED / "exp06" / "radius_truth_train.npz")
ENTS = {e["scan_id"]: e for e in labels("train")}
FOLDS = fold_of()
BASE = pd.read_csv(paths.RESULTS / "metrics/leaderboard/official_baseline_per_scan.csv").set_index("scan_id")
SIDS = sorted(TRUTH.files)
OUT = paths.RESULTS / "metrics"


def bounds(sid):
    with np.load(paths.DATA_PROCESSED / "exp03" / "bounds_train" / f"{sid}.npz") as b:
        return b["cert"].astype(float), b["flank"].astype(float)


def rmse(est, sid):
    y0 = ENTS[sid]["onset_line"]
    return float(np.sqrt(np.mean((est[y0:] - TRUTH[sid][y0:]) ** 2)))


def baseline_radius(sid):
    with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz") as a:
        return a["tip_radius_per_line"].astype(float)


def rolling_q(logv, q, w):
    return pd.Series(logv).rolling(w, center=True, min_periods=max(3, w // 10)).quantile(q).to_numpy()


# --------------------------------------------------------------------------- fitted pieces (per fold)
def prior_curves(train_sids):
    """Class-conditional mean R_eff aligned on onset (offset 0..N-1)."""
    curves = {}
    for c in (1, 2):
        acc, cnt = np.zeros(N), np.zeros(N)
        for s in train_sids:
            if ENTS[s]["degradation_class"] != c:
                continue
            y0 = ENTS[s]["onset_line"]
            seg = TRUTH[s][y0:]
            acc[:seg.size] += seg
            cnt[:seg.size] += 1
        m = acc / np.maximum(cnt, 1)
        last = np.flatnonzero(cnt)[-1]
        m[last + 1:] = m[last]
        curves[c] = m
    curves[0] = 0.5 * (curves[1] + curves[2])  # generic
    return curves


def bound_track(sid):
    cert, _ = bounds(sid)
    return np.exp(rolling_q(np.log(cert), 0.25, 101))


def fit_gain(train_sids):
    r = []
    for s in train_sids:
        y0 = ENTS[s]["onset_line"]
        b = bound_track(s)[y0:]
        t = TRUTH[s][y0:]
        ok = np.isfinite(b)
        r.append(np.log(t[ok]) - np.log(b[ok]))
    return float(np.exp(np.median(np.concatenate(r))))


def e3(sid, t, cls, gain):
    est = np.full(N, R0)
    if t < 0:
        return est
    b = gain * bound_track(sid)[t:]
    b = pd.Series(b).ffill().bfill().fillna(R0).to_numpy()
    b = np.maximum(b, R0)
    if cls == 2:
        est[t:] = np.median(b)
    else:
        est[t:] = isotonic_up(b)
    return est


def e2(t, cls, curves):
    est = np.full(N, R0)
    if t >= 0:
        est[t:] = curves[cls if cls in (1, 2) else 0][: N - t]
    return est


# --------------------------------------------------------------------------- E5 learned offline
def feat(sid):
    cert, flank = bounds(sid)
    return offline_line_features(cert, flank, ENTS[sid]["pixel_size_nm"])


def main():
    t0 = time.perf_counter()
    F = {s: feat(s) for s in SIDS}
    print(f"features {time.perf_counter() - t0:.1f}s; dim {F[SIDS[0]].shape}")
    rows = []
    for f in range(5):
        tr = [s for s in SIDS if FOLDS[s] != f]
        te = [s for s in SIDS if FOLDS[s] == f]
        curves = prior_curves(tr)
        gain = fit_gain(tr)
        # shrink weight on training folds (oracle scenario a)
        best_w, best = 0.0, np.inf
        for w in np.linspace(0, 1, 11):
            m = np.mean([rmse(w * e3(s, ENTS[s]["onset_line"], ENTS[s]["degradation_class"], gain)
                              + (1 - w) * e2(ENTS[s]["onset_line"], ENTS[s]["degradation_class"], curves), s) for s in tr])
            if m < best:
                best_w, best = w, m
        X = np.concatenate([F[s][::2] for s in tr])
        y = np.concatenate([TRUTH[s][::2] for s in tr])
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, y)
        model_log = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, np.log(y))
        for s in te:
            e = ENTS[s]
            y0, c = e["onset_line"], e["degradation_class"]
            trig = int(BASE.loc[s, "trig"])
            pc = int(BASE.loc[s, "pred_cls"])
            pc_shape = pc if pc in (1, 2) else 0
            ests = {
                "E0_do_nothing|-": np.full(N, R0),
                "E1_official_baseline|c": baseline_radius(s),
                "E2_prior_curve|a": e2(y0, c, curves),
                "E2_prior_curve|b": e2(trig, c, curves),
                "E2_prior_curve|c": e2(trig, pc_shape, curves),
                "E3_bound_calibrated|a": e3(s, y0, c, gain),
                "E3_bound_calibrated|b": e3(s, trig, c, gain),
                "E3_bound_calibrated|c": e3(s, trig, pc_shape, gain),
            }
            for sc, (t, cc) in {"a": (y0, c), "b": (trig, c), "c": (trig, pc_shape)}.items():
                ests[f"E4_bound_shrunk|{sc}"] = best_w * e3(s, t, cc, gain) + (1 - best_w) * e2(t, cc, curves)
            pred = model.predict(F[s])
            ests["E5_learned_offline_raw|d"] = np.clip(pred, R0, 45)
            ests["E5_learned_offline|d"] = np.clip(isotonic_up(pred), R0, 45)
            ests["E5b_learned_offline_logtarget|d"] = np.clip(isotonic_up(np.exp(model_log.predict(F[s]))), R0, 45)
            for k, v in ests.items():
                name, sc = k.split("|")
                rows.append(dict(scan_id=s, fold=f, cls=c, pitch=e["pixel_size_nm"], estimator=name, scenario=sc,
                                 rmse=rmse(v, s), shrink_w=best_w, gain=gain))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp06_radius_per_scan.csv", index=False)
    g = df.groupby(["estimator", "scenario"])
    summ = g.rmse.agg(["mean", "median"]).round(2)
    for c in (1, 2):
        summ[f"cls{c}_mean"] = df[df.cls == c].groupby(["estimator", "scenario"]).rmse.mean().round(2)
    for p in (1.0, 5.0):
        summ[f"{p:g}nm_mean"] = df[df.pitch == p].groupby(["estimator", "scenario"]).rmse.mean().round(2)
    summ = summ.sort_values("mean")
    print(summ.to_string())
    print("shrink weights per fold:", df.groupby("fold").shrink_w.first().tolist(),
          "gains:", df.groupby("fold").gain.first().round(3).tolist())
    (OUT / "exp06_radius_summary.json").write_text(json.dumps(
        {f"{a}|{b}": v for (a, b), v in summ.to_dict(orient="index").items()}, indent=1))


if __name__ == "__main__":
    main()
