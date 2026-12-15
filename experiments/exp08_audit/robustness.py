"""Audits 3-6: tau fragility, leave-one-category-out, label assumptions, statistical power.
Run: PYTHONPATH=. .venv/bin/python experiments/exp08_audit/robustness.py   (single process)
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import paths
from src.preprocessing.decode_cache import labels

paths.use_official_code()
from evaluation import metrics  # noqa: E402
from simulator.tips import tip_schedule, radius_per_line  # noqa: E402

CFG = json.loads((paths.PROJECT_ROOT / "experiments/exp08_audit/config.json").read_text())
SEED = CFG["seed"]
E = labels("train"); EI = {e["scan_id"]: e for e in E}
CLEAN = [e["scan_id"] for e in E if e["degradation_class"] == 0]
DEG = [e["scan_id"] for e in E if e["degradation_class"] > 0]
FOLDS = json.loads((paths.PROJECT_ROOT / "configs/cv_folds_train.json").read_text())


def load(method):
    if method == "official_baseline":
        return {s: np.load(paths.DATA_PROCESSED / f"pred_baseline_train/{s}.npz")["p_deg"].astype(float) for s in EI}
    z = np.load(paths.DATA_PROCESSED / f"exp02/pdeg_{method}.npz")
    return {s: z[s].astype(float) for s in EI}


def lat(p, s, tau):
    trig = metrics.predicted_onset(p, tau)
    return metrics.latency(trig, EI[s]["onset_line"], p.size)


def summary_at_tau(P, tau, scans=None):
    scans = scans or DEG
    L = [lat(P[s], s, tau) for s in scans]
    v = np.array([x[0] for x in L]); o = Counter(x[1] for x in L)
    return float(v.mean()), o


out = {}
METHODS = ("official_baseline", "exp02_ghost_corr_pos")
for m in METHODS:
    P = load(m); peaks = np.array([P[s].max() for s in CLEAN])
    rng = np.random.default_rng(SEED)
    res = {"clean_peaks_sorted_desc": sorted(map(float, peaks), reverse=True)[:6]}
    # (a) bootstrap calibration sets of size n (24 = CV training folds, 40 = official pooled size, drawn from our 30)
    for n in (24, 40):
        taus, lats, fars = [], [], []
        for _ in range(CFG["bootstrap"]["n_boot_tau"]):
            idx = rng.integers(0, peaks.size, n)
            tau = metrics.calibrate_threshold(peaks[idx], 0.05)
            taus.append(tau); fars.append(float(np.mean(peaks >= tau)))
            lats.append(summary_at_tau(P, tau)[0])
        q = lambda a: [float(np.percentile(a, x)) for x in (5, 25, 50, 75, 95)]
        res[f"boot_n{n}"] = {"tau_q05_25_50_75_95": q(taus), "far_on_30_clean_q": q(fars),
                             "mean_latency_q": q(lats), "p_far_gt_0.05": float(np.mean(np.array(fars) > 0.05)),
                             "p_tau_gt_1(no detection possible)": float(np.mean(np.array(taus) > 1.0))}
    # (b) leave-one-clean-scan-out: honest FAR estimate for the 30-scan calibration
    loo = []
    for i, s in enumerate(CLEAN):
        tau = metrics.calibrate_threshold(np.delete(peaks, i), 0.05)
        loo.append(bool(peaks[i] >= tau))
    res["loo_clean_far"] = float(np.mean(loo)); res["loo_clean_n_trigger"] = int(np.sum(loo))
    # (c) fold-assignment noise: re-run the 5-fold CV with 30 different fold seeds
    strata = [e["degradation_class"] * 10 + int(e["pixel_size_nm"]) for e in E]
    cvm, cvfa = [], []
    for k in range(30):
        skf = StratifiedKFold(5, shuffle=True, random_state=1000 + k)
        L, fa = [], 0
        for tr, te in skf.split(E, strata):
            cal = [P[E[i]["scan_id"]].max() for i in tr if E[i]["degradation_class"] == 0]
            tau = metrics.calibrate_threshold(cal, 0.05)
            for i in te:
                s = E[i]["scan_id"]
                if E[i]["degradation_class"] == 0:
                    fa += P[s].max() >= tau
                else:
                    L.append(lat(P[s], s, tau)[0])
        cvm.append(float(np.mean(L))); cvfa.append(int(fa))
    res["cv_fold_seed_noise"] = {"mean_latency_min_max": [min(cvm), max(cvm)], "mean_latency_sd": float(np.std(cvm)),
                                 "false_alarms_of_30_range": [min(cvfa), max(cvfa)]}
    # (d) official-style tau on all 30 train clean (allowed = 1) for reference
    res["tau_all30"] = metrics.calibrate_threshold(peaks, 0.05)
    out[m] = res
    print(m, json.dumps({k: v for k, v in res.items() if k != "clean_peaks_sorted_desc"}, indent=None)[:900])

# ---------- Audit 4: leave-one-category-out (tau only; no training in either method)
loco = {}
cats = sorted({e["sample_category"] for e in E})
for m in METHODS:
    P = load(m); rows = []
    cvdf = pd.read_csv(paths.RESULTS / f"metrics/leaderboard/{m}_per_scan.csv")
    for c in cats:
        held = [e["scan_id"] for e in E if e["sample_category"] == c]
        cal = [P[s].max() for s in CLEAN if EI[s]["sample_category"] != c]
        tau = metrics.calibrate_threshold(cal, 0.05)
        hd = [s for s in held if EI[s]["degradation_class"] > 0]; hc = [s for s in held if EI[s]["degradation_class"] == 0]
        mlat, o = summary_at_tau(P, tau, hd) if hd else (np.nan, Counter())
        cv_sub = cvdf[cvdf.category == c]
        rows.append(dict(category=c, n=len(held), n_clean=len(hc), loco_fa=int(sum(P[s].max() >= tau for s in hc)),
                         loco_mean_lat=mlat, loco_valid=o.get("valid", 0), loco_prem=o.get("premature", 0),
                         loco_miss=o.get("missed", 0), cv_fa=int(cv_sub[cv_sub.cls == 0].false_alarm.sum()),
                         cv_mean_lat=float(cv_sub[cv_sub.cls > 0].latency.mean()) if (cv_sub.cls > 0).any() else np.nan))
    df = pd.DataFrame(rows); loco[m] = df
    print(m, "\n", df.to_string(index=False))
    # pooled LOCO vs CV
    tot = df.loco_mean_lat * (df.n - df.n_clean)
    print("  pooled LOCO mean latency:", float(tot.sum() / (df.n - df.n_clean).sum()),
          "LOCO FA:", int(df.loco_fa.sum()), "/ 30")
    src_break = cvdf.groupby("source").apply(lambda g: pd.Series(dict(
        n=len(g), fa=int(g[g.cls == 0].false_alarm.sum()), n_clean=int((g.cls == 0).sum()),
        mean_lat=float(g[g.cls > 0].latency.mean()), valid=int((g.outcome == "valid").sum()),
        missed=int((g.outcome == "missed").sum()), premature=int((g.outcome == "premature").sum()))))
    print("  by source (standard CV):\n", src_break.to_string())
    out[m]["loco"] = df.to_dict(orient="records"); out[m]["by_source_cv"] = src_break.reset_index().to_dict(orient="records")

# ---------- Audit 5: label assumptions
chk = {}
deg = [e for e in E if e["degradation_class"] > 0]
chk["onset_range_ok"] = all(103 <= e["onset_line"] <= 921 for e in deg)
chk["onset_min_max"] = [min(e["onset_line"] for e in deg), max(e["onset_line"] for e in deg)]
chk["clean_onset_all_-1"] = all(e["onset_line"] == -1 for e in E if e["degradation_class"] == 0)
chk["detach_all_-1"] = all(e["detach_line"] == -1 for e in E)
chk["scan_angle_all_0"] = all(e["scan_angle_deg"] == 0 for e in E)
chk["pitch_values"] = sorted({e["pixel_size_nm"] for e in E})
kinds = {1: "gradual_blunting", 2: "abrupt_fracture", 3: "double_tip", 4: "debris_pickup"}
nondecr, fail, first_change, before_change = 0, [], Counter(), 0
for e in deg:
    try:
        sch = tip_schedule(kinds[e["degradation_class"]], e["onset_line"], **e["tip_params"])
        R = np.asarray(radius_per_line(sch))
        nondecr += bool(np.all(np.diff(R[e["onset_line"]:]) >= -1e-9))
        changed = np.flatnonzero(np.abs(R - R[0]) > 1e-9)
        first_change[(e["degradation_class"], int(changed[0] - e["onset_line"]) if changed.size else None)] += 1
        before_change += int(np.any(np.abs(R[:e["onset_line"]] - 2.0) > 1e-9))
    except Exception as err:  # noqa: BLE001
        fail.append((e["scan_id"], repr(err)[:120]))
chk["radius_nondecreasing_after_onset"] = f"{nondecr}/{len(deg) - len(fail)}"
chk["radius_first_change_offset_by_class"] = {f"{k[0]}:{k[1]}": v for k, v in sorted(first_change.items(), key=str)}
chk["radius_changes_before_onset"] = before_change
chk["schedule_failures"] = fail
fo = [(e["first_observable_line"], e["onset_line"], e["degradation_class"]) for e in deg]
chk["first_observable_before_onset"] = sum(1 for f, y0, _ in fo if 0 <= f < y0)
chk["first_observable_eq_onset_blunting"] = sum(1 for f, y0, c in fo if c == 1 and f == y0)
pen = np.array([1024 - e["onset_line"] for e in deg])
chk["miss_penalty_range"] = [int(pen.min()), int(pen.max())]
chk["share_of_total_penalty_from_onsets_lt_300"] = float(pen[[e["onset_line"] < 300 for e in deg]].sum() / pen.sum())
out["label_checks"] = chk
print(json.dumps(chk, indent=1))

# ---------- Audit 6: power
pw = {}
base = pd.read_csv(paths.RESULTS / "metrics/leaderboard/official_baseline_per_scan.csv").set_index("scan_id")
z = 1.959964 + 0.841621
for m in ("exp02_ghost_corr_pos", "exp02_ghost_corr_max", "exp02_peakdrop_tipbound_pos", "do_nothing"):
    f = paths.RESULTS / f"metrics/leaderboard/{m}_per_scan.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f).set_index("scan_id"); d = d[d.cls > 0]
    diff = (d.latency - base.loc[d.index, "latency"]).to_numpy(float)
    sd = float(diff.std(ddof=1)); n = diff.size
    pw[m] = {"n": n, "mean_diff": float(diff.mean()), "sd_diff": sd, "MDD_80pct_power": float(z * sd / np.sqrt(n)),
             "MDD_val_40_degraded": float(z * sd / np.sqrt(40))}
out["power"] = pw
print(json.dumps(pw, indent=1))

# ---------- figure: tau bootstrap distributions
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, m in zip(axes, METHODS):
    P = load(m); peaks = np.array([P[s].max() for s in CLEAN]); rng = np.random.default_rng(SEED)
    for n, colr in ((24, "#1f77b4"), (40, "#ff7f0e")):
        L = []
        for _ in range(400):
            tau = metrics.calibrate_threshold(peaks[rng.integers(0, peaks.size, n)], 0.05)
            L.append(summary_at_tau(P, tau)[0])
        ax.hist(L, bins=30, alpha=0.6, color=colr, label=f"calibration n={n}")
    ax.set_title(m); ax.set_xlabel("mean latency over 120 degraded train scans (lines)"); ax.set_ylabel("bootstrap count")
    ax.legend(frameon=False)
fig.suptitle("τ calibration noise alone: bootstrap of the clean calibration set (train, no retraining)")
fig.tight_layout(); fig.savefig(paths.RESULTS / "figures/exp08_tau_bootstrap.png", dpi=140)
(paths.RESULTS / "metrics/exp08_robustness.json").write_text(json.dumps(out, indent=1, default=str))
print("written")
