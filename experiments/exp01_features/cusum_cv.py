"""Analysis 4: CUSUM on the best self-referenced features, 5-fold stratified CV on TRAIN,
scored with the OFFICIAL metric functions. The official baseline is scored on the same folds
with tau calibrated the same way (its constants were fitted on all of train -> in-sample)."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import CFG, CLASS_NAMES, auroc, load_all, paths
from src.features.reference import cusum, cusum_drift, to_probability
paths.use_official_code()
from evaluation import metrics

REF, EARLY = CFG["ref_end"], 100
entries, feats, names = load_all()
TR = {"tr_absdiff", "tr_std", "tr_slope_corr"}
zfile = np.load(paths.DATA_PROCESSED / "features" / "exp01_z.npz")
Z = {m: {e["scan_id"]: zfile[f"{m}__{e['scan_id']}"].astype(np.float64) for e in entries} for m in ("static", "rolling")}
c = CFG["cusum"]

VARIANTS = {  # pre-declared
    "static_step": dict(norm="static", kind="step", per_pitch=False),
    "static_drift": dict(norm="static", kind="drift", per_pitch=False),
    "rolling_step": dict(norm="rolling", kind="step", per_pitch=False),
    "rolling_drift": dict(norm="rolling", kind="drift", per_pitch=False),
    "static_step_perpitch": dict(norm="static", kind="step", per_pitch=True),
}


def select(train_entries, norm, pitch=None):
    """Top-n features by pooled line |AUROC-0.5| (early post-onset degraded vs clean>=REF); sign."""
    sel = [e for e in train_entries if pitch is None or e["pixel_size_nm"] == pitch]
    pos = np.vstack([Z[norm][e["scan_id"]][e["onset_line"]:e["onset_line"] + EARLY] for e in sel if e["degradation_class"] > 0])
    neg = np.vstack([Z[norm][e["scan_id"]][REF:] for e in sel if e["degradation_class"] == 0])
    scores = []
    for j, n in enumerate(names):
        if n in TR:
            continue
        a = auroc(pos[:, j], neg[:, j])
        scores.append((abs(a - 0.5), j, 1.0 if a > 0.5 else -1.0))
    scores.sort(reverse=True)
    top = scores[: CFG["selection"]["n_features"]]
    return [j for _, j, _ in top], np.array([s for _, _, s in top])


def statistic(sid, norm, kind, cols, signs):
    z = Z[norm][sid][:, cols]
    S = cusum(z, k=c["k_step"], sign=signs) if kind == "step" else cusum_drift(z, k=c["k_drift"], sign=signs, alpha=c["drift_alpha"])
    return S.max(1)


def baseline_p(sid):
    with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz") as a:
        return a["p_deg"].astype(np.float64)


strata = [e["degradation_class"] * 10 + int(e["pixel_size_nm"]) for e in entries]
skf = StratifiedKFold(CFG["cv"]["n_folds"], shuffle=True, random_state=CFG["seed"])
results, selections, trajectories = {}, {}, {}
for vname, v in list(VARIANTS.items()) + [("official_baseline", None)]:
    recs = []
    for fold, (tr_idx, te_idx) in enumerate(skf.split(entries, strata)):
        tr = [entries[i] for i in tr_idx]; te = [entries[i] for i in te_idx]
        if v is None:
            pfun = lambda e: baseline_p(e["scan_id"])
        else:
            if v["per_pitch"]:
                sel = {p: select(tr, v["norm"], p) for p in (1.0, 5.0)}
            else:
                s = select(tr, v["norm"]); sel = {1.0: s, 5.0: s}
            selections.setdefault(vname, []).append({str(p): [names[j] for j in sel[p][0]] for p in sel})
            pfun = lambda e, sel=sel, v=v: to_probability(statistic(e["scan_id"], v["norm"], v["kind"], *sel[e["pixel_size_nm"]]), c["s0"])
        peaks = [float(pfun(e).max()) for e in tr if e["degradation_class"] == 0]
        tau = metrics.calibrate_threshold(peaks, CFG["cv"]["target_far"])
        for e in te:
            p = pfun(e)
            trajectories.setdefault(vname, {})[e["scan_id"]] = p.astype(np.float32)
            recs.append(dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"],
                             n_lines=p.size, p_deg=p, final_class_probs=np.array([0, .25, .25, .25, .25]),
                             fold=fold, tau=tau, pitch=e["pixel_size_nm"]))
    rep = metrics.score_scans(recs, tau=np.nan)  # placeholder; recomputed per fold below
    # per-fold tau: score each scan with its own fold tau, then pool
    rows = []
    for r in recs:
        trig = metrics.predicted_onset(r["p_deg"], r["tau"])
        row = dict(scan_id=r["scan_id"], cls=r["degradation_class"], pitch=r["pitch"], onset=r["onset_line"], trig=trig, fold=r["fold"])
        if r["degradation_class"] == 0:
            row.update(false_alarm=trig >= 0)
        else:
            lat, out = metrics.latency(trig, r["onset_line"], r["n_lines"]); row.update(latency=lat, outcome=out)
        rows.append(row)
    results[vname] = pd.DataFrame(rows)

np.savez_compressed(paths.DATA_PROCESSED / "features" / "exp01_cv_trajectories.npz",
                    **{f"{v}__{s}": p for v in trajectories for s, p in trajectories[v].items()})


def summarise(df):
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
    return out


# bootstrap CI of mean-latency difference vs baseline (paired over degraded scans)
rng = np.random.default_rng(CFG["seed"])
base = results["official_baseline"].set_index("scan_id")
summary = {}
for v, df in results.items():
    s = summarise(df)
    if v != "official_baseline":
        d = df[df.cls > 0].set_index("scan_id")
        diff = (d.latency - base.loc[d.index, "latency"]).to_numpy()
        boots = [rng.choice(diff, diff.size).mean() for _ in range(2000)]
        s["mean_latency_diff_vs_baseline"] = float(diff.mean())
        s["diff_95ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    summary[v] = s
summary["_selections"] = selections
summary["_notes"] = "5-fold stratified CV on train; tau per fold from training-fold clean scans (allowed=floor(0.05*24)=1); baseline constants fitted on all train by organizers (in-sample)."
(paths.RESULTS / "metrics" / "exp01_cusum_cv.json").write_text(json.dumps(summary, indent=1))
pd.concat({k: v for k, v in results.items()}).to_csv(paths.RESULTS / "metrics" / "exp01_cusum_cv_per_scan.csv")

print(f"{'variant':22s} FAR   val/pre/miss  mean   median  valid-med  dMean[95%CI]")
for v, s in summary.items():
    if v.startswith("_"): continue
    ci = s.get("diff_95ci"); dm = s.get("mean_latency_diff_vs_baseline")
    print(f"{v:22s} {s['FAR_clean']:.2f}  {s['valid']:3d}/{s['premature']:2d}/{s['missed']:3d}  {s['latency_mean']:6.1f} {s['latency_median']:6.1f}  {s['valid_latency_median']}  "
          + (f"{dm:+.1f} [{ci[0]:+.1f},{ci[1]:+.1f}]" if ci else ""))
for v in ("official_baseline", "static_step", "static_step_perpitch"):
    print(v, {k: (x["valid"], x["premature"], x["missed"], round(x["mean"])) for k, x in summary[v]["by_class"].items()},
          {k: (x["valid"], x["premature"], x["missed"], round(x["mean"]), x["FAR"]) for k, x in summary[v]["by_pitch"].items()})
print("selections static_step:", selections["static_step"][0], "| perpitch fold0:", selections["static_step_perpitch"][0])
