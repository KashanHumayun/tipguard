"""Shared loading + official-metric CV scoring for exp03 (TRAIN only; folds identical to exp01)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing.decode_cache import labels  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

CFG = json.loads((Path(__file__).parent / "config.json").read_text())
BOUNDS = paths.DATA_PROCESSED / "exp03" / "bounds_train"
CLASS_NAMES = {0: "clean", 1: "blunting", 2: "fracture", 3: "double_tip", 4: "debris"}
ENTRIES = labels("train")


def folds():
    strata = [e["degradation_class"] * 10 + int(e["pixel_size_nm"]) for e in ENTRIES]
    skf = StratifiedKFold(CFG["cv"]["n_folds"], shuffle=True, random_state=CFG["cv"]["random_state"])
    return [(tr, te) for tr, te in skf.split(ENTRIES, strata)]


def load_bounds(sid):
    with np.load(BOUNDS / f"{sid}.npz") as a:
        cert, flank = a["cert"], a["flank"]
    comb = np.where(np.isfinite(cert) & np.isfinite(flank), np.minimum(cert, flank),
                    np.where(np.isfinite(cert), cert, flank))
    return {"cert": cert, "flank": flank, "combined": comb}


def baseline_p(sid):
    with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz") as a:
        return a["p_deg"].astype(np.float64)


def cv_score(pfun, fold_list=None, calib_pfun=None):
    """pfun(entry, fold) -> p_deg array. tau per fold from training-fold clean scans
    (calib_pfun(entry, fold) if given, e.g. nested OOF scores). Returns per-scan DataFrame."""
    rows = []
    for f, (tr_idx, te_idx) in enumerate(fold_list or folds()):
        cal = calib_pfun or pfun
        peaks = [float(cal(ENTRIES[i], f).max()) for i in tr_idx if ENTRIES[i]["degradation_class"] == 0]
        tau = metrics.calibrate_threshold(peaks, CFG["cv"]["target_far"])
        for i in te_idx:
            e = ENTRIES[i]
            p = pfun(e, f)
            trig = metrics.predicted_onset(p, tau)
            row = dict(scan_id=e["scan_id"], cls=e["degradation_class"], pitch=e["pixel_size_nm"],
                       category=e["sample_category"], onset=e["onset_line"], trig=trig, fold=f, tau=tau,
                       peak=float(p.max()))
            if e["degradation_class"] == 0:
                row["false_alarm"] = bool(trig >= 0)
            else:
                lat, out = metrics.latency(trig, e["onset_line"], p.size)
                row.update(latency=lat, outcome=out)
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(df, base=None, seed=None):
    d = df[df.cls > 0]; cl = df[df.cls == 0]
    out = {"FAR_clean": float(cl.false_alarm.mean()), "n_clean": int(len(cl)),
           "valid": int((d.outcome == "valid").sum()), "premature": int((d.outcome == "premature").sum()),
           "missed": int((d.outcome == "missed").sum()),
           "latency_mean": float(d.latency.mean()), "latency_median": float(d.latency.median()),
           "valid_latency_median": float(d[d.outcome == "valid"].latency.median()) if (d.outcome == "valid").any() else None}
    out["by_class"] = {CLASS_NAMES[k]: {"mean": float(g.latency.mean()), "median": float(g.latency.median()),
                       "valid": int((g.outcome == "valid").sum()), "premature": int((g.outcome == "premature").sum()),
                       "missed": int((g.outcome == "missed").sum())} for k, g in d.groupby("cls")}
    out["by_pitch"] = {str(p): {"mean": float(g[g.cls > 0].latency.mean()), "median": float(g[g.cls > 0].latency.median()),
                       "FAR": float(g[g.cls == 0].false_alarm.mean()),
                       "valid": int((g.outcome == "valid").sum()), "premature": int((g.outcome == "premature").sum()),
                       "missed": int((g.outcome == "missed").sum())} for p, g in df.groupby("pitch")}
    if base is not None:
        b = base.set_index("scan_id"); dd = d.set_index("scan_id")
        diff = (dd.latency - b.loc[dd.index, "latency"]).to_numpy()
        rng = np.random.default_rng(seed if seed is not None else CFG["seed"])
        boots = [rng.choice(diff, diff.size).mean() for _ in range(2000)]
        out["mean_latency_diff_vs_baseline"] = float(diff.mean())
        out["diff_95ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def line(name, s):
    ci = s.get("diff_95ci"); dm = s.get("mean_latency_diff_vs_baseline")
    return (f"{name:28s} FAR={s['FAR_clean']:.2f} {s['valid']:3d}/{s['premature']:2d}/{s['missed']:3d} "
            f"mean={s['latency_mean']:6.1f} med={s['latency_median']:6.1f} validmed={s['valid_latency_median']} "
            + (f"d={dm:+.1f} [{ci[0]:+.1f},{ci[1]:+.1f}]" if ci else ""))
