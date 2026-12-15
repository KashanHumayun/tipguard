"""Shared, identical evaluation for every TipGuard method (TRAIN split, 5-fold CV).

Protocol (frozen 2026-12-15, identical to exp01):
  * folds: StratifiedKFold(5, shuffle=True, random_state=20261215) over labels('train')
    in manifest order, strata = class x pitch  -> configs/cv_folds_train.json
  * tau per fold: official metrics.calibrate_threshold on the TRAINING-fold clean scans
    (24 scans -> 1 allowed), target FAR 0.05
  * held-out scans scored with official metrics.predicted_onset / latency / predicted_class
  * pooled over folds; paired bootstrap (2000, seed 20261215) of mean-latency difference
    vs the official baseline on the same folds
Methods trained on data must train ONLY on the training folds of each split.

Usage:
    from src.evaluation.cv_eval import fold_of, evaluate
    report = evaluate("my_method", p_deg_by_scan, class_probs_last_by_scan=None,
                      ms_per_line=..., notes="...", config_path="experiments/...json")
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import paths
from src.preprocessing.decode_cache import labels

paths.use_official_code()
from evaluation import metrics  # noqa: E402

SEED = 20261215
N_FOLDS = 5
TARGET_FAR = 0.05
FOLDS_FILE = paths.PROJECT_ROOT / "configs" / "cv_folds_train.json"
LB_DIR = paths.RESULTS / "metrics" / "leaderboard"
CLASS_NAMES = {0: "clean", 1: "blunting", 2: "fracture", 3: "double_tip", 4: "debris"}


def _make_folds():
    entries = labels("train")
    strata = [e["degradation_class"] * 10 + int(e["pixel_size_nm"]) for e in entries]
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    out = {}
    for f, (_, te) in enumerate(skf.split(entries, strata)):
        for i in te:
            out[entries[i]["scan_id"]] = f
    return out


def fold_of():
    """scan_id -> held-out fold index (0..4). Cached in configs/cv_folds_train.json."""
    if FOLDS_FILE.exists():
        return json.loads(FOLDS_FILE.read_text())
    folds = _make_folds()
    FOLDS_FILE.write_text(json.dumps(folds, indent=0, sort_keys=True))
    return folds


def baseline_p(sid):
    with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz") as a:
        return a["p_deg"].astype(np.float64), a["class_probs"][-1].astype(np.float64)


def _rows(p_deg_by_scan, cls_last_by_scan, calib_peaks_by_fold=None):
    folds, ents = fold_of(), {e["scan_id"]: e for e in labels("train")}
    taus = {}
    for f in range(N_FOLDS):
        if calib_peaks_by_fold is not None:
            # Nested protocol: peaks of the training-fold clean scans, each scored by a model
            # that saw neither held-out fold f nor that clean scan (inner cross-fitting).
            peaks = [float(x) for x in calib_peaks_by_fold[f]]
        else:
            peaks = [float(np.max(p_deg_by_scan[s])) for s, ff in folds.items()
                     if ff != f and ents[s]["degradation_class"] == 0]
        taus[f] = metrics.calibrate_threshold(peaks, TARGET_FAR)
    rows = []
    for sid, f in folds.items():
        e, p = ents[sid], np.asarray(p_deg_by_scan[sid], dtype=np.float64)
        trig = metrics.predicted_onset(p, taus[f])
        cl = cls_last_by_scan.get(sid) if cls_last_by_scan else None
        pred_cls = metrics.predicted_class(trig, cl) if cl is not None else (0 if trig < 0 else -1)
        r = dict(scan_id=sid, fold=f, tau=taus[f], cls=e["degradation_class"], pitch=e["pixel_size_nm"],
                 source=e["sample_source"], category=e["sample_category"], onset=e["onset_line"],
                 first_obs=e["first_observable_line"], trig=trig, pred_cls=pred_cls, peak=float(p.max()))
        if r["cls"] == 0:
            r["false_alarm"] = trig >= 0
        else:
            r["latency"], r["outcome"] = metrics.latency(trig, r["onset"], p.size)
        rows.append(r)
    return pd.DataFrame(rows)


def _summ(df):
    d, cl = df[df.cls > 0], df[df.cls == 0]
    o = d.outcome.value_counts() if len(d) else pd.Series(dtype=int)
    s = {"n_scans": int(len(df)), "FAR": float(cl.false_alarm.mean()) if len(cl) else None,
         "n_false_alarms": int(cl.false_alarm.sum()) if len(cl) else 0, "n_clean": int(len(cl)),
         "valid": int(o.get("valid", 0)), "premature": int(o.get("premature", 0)), "missed": int(o.get("missed", 0)),
         "latency_mean": float(d.latency.mean()) if len(d) else None,
         "latency_median": float(d.latency.median()) if len(d) else None}
    v = d[d.outcome == "valid"]
    s["valid_latency_median"] = float(v.latency.median()) if len(v) else None
    return s


def evaluate(method, p_deg_by_scan, class_probs_last_by_scan=None, *, ms_per_line=None,
             notes="", config_path=None, trained=False, write=True, calib_peaks_by_fold=None):
    """trained=True REQUIRES calib_peaks_by_fold: {fold: [peak p_deg of each training-fold clean
    scan, scored by a model trained without fold `fold` and without that scan]} (nested tau).
    Otherwise tau would come from out-of-fold scores of models that saw the held-out fold."""
    if trained and calib_peaks_by_fold is None:
        raise ValueError(f"{method}: trained methods must pass nested calib_peaks_by_fold "
                         "(see exp08 audit); use trained=False only for untrained detectors")
    df = _rows(p_deg_by_scan, class_probs_last_by_scan, calib_peaks_by_fold)
    tau_protocol = ("nested: tau per fold from inner-cross-fitted training-fold clean scans"
                    if calib_peaks_by_fold is not None else "tau per fold from training-fold clean scans")
    rep = {"method": method, "protocol": f"train 5-fold CV, {tau_protocol}",
           "notes": notes, "config": str(config_path) if config_path else None, "trained_on_folds": trained,
           "ms_per_line": ms_per_line, "all": _summ(df),
           "by_class": {CLASS_NAMES[c]: _summ(g) for c, g in df.groupby("cls") if c > 0},
           "by_pitch": {f"{p:g}nm": _summ(g) for p, g in df.groupby("pitch")},
           "by_source": {k: _summ(g) for k, g in df.groupby("source")},
           "taus": sorted(set(df.tau.round(6)))}
    if (df.pred_cls >= 0).all():
        rep["macro_f1"] = metrics.macro_f1(df.cls, df.pred_cls)
        rep["f1_by_class"] = [float(x) for x in metrics.f1_per_class(metrics.confusion_matrix(df.cls, df.pred_cls))]
    if method != "official_baseline":
        base = {s: baseline_p(s)[0] for s in df.scan_id}
        bdf = _rows(base, None).set_index("scan_id")
        d = df[df.cls > 0].set_index("scan_id")
        diff = (d.latency - bdf.loc[d.index, "latency"]).to_numpy(dtype=float)
        rng = np.random.default_rng(SEED)
        boots = [rng.choice(diff, diff.size).mean() for _ in range(2000)]
        rep["delta_mean_latency_vs_baseline"] = float(diff.mean())
        rep["delta_95ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    if write:
        LB_DIR.mkdir(parents=True, exist_ok=True)
        (LB_DIR / f"{method}.json").write_text(json.dumps(rep, indent=1, default=float))
        df.to_csv(LB_DIR / f"{method}_per_scan.csv", index=False)
    return rep


def build_leaderboard(out=paths.PROJECT_ROOT / "docs" / "leaderboard.md"):
    reps = [json.loads(p.read_text()) for p in sorted(LB_DIR.glob("*.json"))]
    reps.sort(key=lambda r: (r["all"]["latency_mean"] if r["all"]["latency_mean"] is not None else 1e9))
    lines = ["# TipGuard leaderboard — train 5-fold CV (identical protocol)", "",
             "_Auto-generated by `src/evaluation/cv_eval.py:build_leaderboard`. Do not edit by hand._",
             "_Protocol: folds `configs/cv_folds_train.json`; τ per fold from training-fold clean scans (official "
             "`calibrate_threshold`, FAR 5 %, 1 of 24 allowed); official latency / onset / class functions; "
             "Δ = paired mean-latency difference vs official baseline (negative = better), 95 % bootstrap CI. "
             "Baseline constants were fitted on all train by the organizers (in-sample advantage)._", "",
             "| Method | FAR | valid/prem/miss (of 120) | mean lat | median lat | valid-only med | 1 nm mean | 5 nm mean "
             "| blunt | fract | double | debris | Δ mean [95 % CI] | macro-F1 | ms/line | τ protocol |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, d=1: "—" if x is None else f"{x:.{d}f}"
    for r in reps:
        a, bp, bc = r["all"], r["by_pitch"], r["by_class"]
        dl = (f"{r['delta_mean_latency_vs_baseline']:+.1f} [{r['delta_95ci'][0]:+.0f}, {r['delta_95ci'][1]:+.0f}]"
              if "delta_95ci" in r else "ref")
        lines.append(f"| {r['method']} | {a['n_false_alarms']}/{a['n_clean']} | {a['valid']}/{a['premature']}/{a['missed']} "
                     f"| {f(a['latency_mean'])} | {f(a['latency_median'])} | {f(a['valid_latency_median'])} "
                     f"| {f(bp.get('1nm', {}).get('latency_mean'))} | {f(bp.get('5nm', {}).get('latency_mean'))} "
                     + "".join(f"| {f(bc.get(k, {}).get('latency_mean'), 0)} " for k in ("blunting", "fracture", "double_tip", "debris"))
                     + f"| {dl} | {f(r.get('macro_f1'), 3)} | {f(r.get('ms_per_line'), 2)} "
                     + f"| {'nested' if 'nested' in r.get('protocol', '') else ('⚠ OOF' if r.get('trained_on_folds') else 'fold')} |")
    lines += ["", "τ protocol: `fold` = untrained detector, τ from training-fold clean scans; `nested` = trained "
              "detector with inner-cross-fitted calibration scores; `⚠ OOF` = trained detector registered before the "
              "exp08 fix (τ from outer out-of-fold scores, mildly leaky) — re-register.",
              "Minimum detectable mean-latency difference (paired, 80 % power, exp08): ≈ 65 lines in train CV.",
              "", "Per-method details: `results/metrics/leaderboard/<method>.json` and `<method>_per_scan.csv`. "
              "Configs and reports: see each method's `config` field and `docs/experiment_log.md`."]
    out.write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    # Seed the leaderboard with the reference methods.
    ents = labels("train")
    base = {e["scan_id"]: baseline_p(e["scan_id"]) for e in ents}
    run = json.loads((paths.DATA_PROCESSED / "pred_baseline_train" / "run.json").read_text())
    ms = float(np.mean([s["seconds"] for s in run["scans"]])) / 1024 * 1e3
    evaluate("official_baseline", {k: v[0] for k, v in base.items()}, {k: v[1] for k, v in base.items()},
             ms_per_line=ms, notes="Official BaselineDetector (constants fitted on all train by organizers).",
             config_path="experiments/exp00_baseline/config.json")
    null = {e["scan_id"]: np.zeros(1024) for e in ents}
    evaluate("do_nothing", null, {k: np.array([1.0, 0, 0, 0, 0]) for k in null}, ms_per_line=0.0,
             notes="Never triggers (floor).")
    print(build_leaderboard())
