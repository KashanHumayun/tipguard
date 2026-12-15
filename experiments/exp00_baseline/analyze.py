"""Analyse official baseline predictions on train: official metrics + breakdowns + plots.

Run:  .venv/bin/python experiments/exp00_baseline/analyze.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import paths
from src.preprocessing.decode_cache import labels, load_scan

paths.use_official_code()
from evaluation import metrics  # noqa: E402

ROOT = paths.PROJECT_ROOT
CFG = json.loads((ROOT / "experiments/exp00_baseline/config.json").read_text())
PRED = ROOT / CFG["predictions_dir"]
FIG = paths.RESULTS / "figures"
MET = paths.RESULTS / "metrics"
CLASS = {0: "clean", 1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}
COL = {0: "#4c4c4c", 1: "#1f77b4", 2: "#d62728", 3: "#2ca02c", 4: "#9467bd"}


def load_records():
    recs = []
    for e in labels("train"):
        with np.load(PRED / f"{e['scan_id']}.npz") as a:
            recs.append(dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"],
                             onset_line=e["onset_line"], n_lines=int(a["p_deg"].size),
                             p_deg=a["p_deg"], final_class_probs=a["class_probs"][-1],
                             pitch=e["pixel_size_nm"], category=e["sample_category"],
                             source=e["sample_source"], first_obs=e["first_observable_line"]))
    return recs


def strip(report):
    report = dict(report)
    report.pop("per_scan", None)
    return report


def main():
    recs = load_records()
    clean_peaks = [float(r["p_deg"].max()) for r in recs if r["degradation_class"] == 0]
    tau_train = metrics.calibrate_threshold(clean_peaks, 0.05)
    tau_org = CFG["tau_protocols"]["organizer_reported"]
    out = {"tau_train_clean_calibrated": tau_train, "tau_organizer_reported": tau_org,
           "clean_peaks_sorted_desc": sorted(clean_peaks, reverse=True)[:5]}
    for name, tau in (("train_tau", tau_train), ("organizer_tau", tau_org)):
        full = metrics.score_scans(recs, tau)
        out[name] = {"all": strip(full)}
        for pitch in (1.0, 5.0):
            sub = [r for r in recs if r["pitch"] == pitch]
            out[name][f"pitch_{pitch:g}nm"] = strip(metrics.score_scans(sub, tau))
        out[name]["per_scan"] = full["per_scan"]
    run = json.loads((PRED / "run.json").read_text())
    secs = np.array([s["seconds"] for s in run["scans"]])
    out["runtime_s_per_scan"] = {"mean": float(secs.mean()), "median": float(np.median(secs)),
                                 "max": float(secs.max()), "ms_per_line_mean": float(secs.mean() / 1024 * 1e3),
                                 "workers": run.get("n_scans") and CFG["workers"]}
    (MET / "exp00_baseline_train.json").write_text(json.dumps(out, indent=1, default=float))

    # ---- console summary
    rows = {r["scan_id"]: r for r in out["train_tau"]["per_scan"]}
    a = out["train_tau"]["all"]
    print(f"tau(train clean) = {tau_train:.6f}   tau(organizer) = {tau_org:.6f}")
    for name in ("train_tau", "organizer_tau"):
        for k in ("all", "pitch_1nm", "pitch_5nm"):
            s = out[name][k]
            print(f"[{name:13s} {k:9s}] FAR={s['false_alarm_rate_clean']:.3f} outcomes={s['trigger_outcomes_degraded']} "
                  f"lat mean/med={s['latency_lines']['mean']:.1f}/{s['latency_lines']['median']:.1f} "
                  f"valid-only med={s['latency_lines_valid_triggers_only']['median']} macroF1={s['macro_f1']:.3f}")
    print("per-class (train_tau):", {c: (v["mean"], v["median"]) for c, v in a["latency_lines_by_class"].items()})
    print("f1 by class:", [round(x, 3) for x in a["f1_by_class"]])
    print("confusion:", a["confusion_true_by_predicted"])
    print("runtime:", out["runtime_s_per_scan"])
    meta = {r["scan_id"]: r for r in recs}
    worst = sorted((r for r in rows.values() if r["degradation_class"] > 0),
                   key=lambda r: -r["latency_lines"])[:12]
    print("worst cases:")
    for r in worst:
        m = meta[r["scan_id"]]
        print(f"  {r['scan_id']} cls={r['degradation_class']} pitch={m['pitch']:g} {m['category']:16s} y0={r['onset_line']} "
              f"first_obs={m['first_obs']} pred={r['predicted_onset']} {r['outcome']} lat={r['latency_lines']}")
    fa = [r for r in rows.values() if r["degradation_class"] == 0 and r["predicted_onset"] >= 0]
    print("clean scans that trigger:", [(r["scan_id"], meta[r["scan_id"]]["category"], r["predicted_onset"]) for r in fa])
    make_plots(recs, rows, tau_train)


def make_plots(recs, rows, tau):
    FIG.mkdir(parents=True, exist_ok=True)
    # 1. outcome bar chart by class x pitch
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, pitch in zip(axes, (1.0, 5.0)):
        cls = [1, 2, 3, 4]
        cnt = {o: [] for o in ("valid", "premature", "missed")}
        for c in cls:
            sub = [rows[r["scan_id"]] for r in recs if r["degradation_class"] == c and r["pitch"] == pitch]
            for o in cnt:
                cnt[o].append(sum(s["outcome"] == o for s in sub))
        bottom = np.zeros(4)
        for o, colr in zip(cnt, ("#2b8a3e", "#e8590c", "#adb5bd")):
            ax.bar([CLASS[c] for c in cls], cnt[o], bottom=bottom, color=colr, label=o)
            bottom += cnt[o]
        ax.set_title(f"{pitch:g} nm/px (15 scans per class)")
        ax.set_ylabel("scans")
    axes[0].legend(frameon=False)
    fig.suptitle(f"Official baseline on train: trigger outcomes (τ = {tau:.3f}, calibrated on 30 train clean scans)")
    fig.tight_layout(); fig.savefig(FIG / "exp00_baseline_outcomes.png", dpi=150); plt.close(fig)

    # 2. p_deg trajectories, one panel per class, onset-aligned
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.3), sharey=True)
    for ax, c in zip(axes, range(5)):
        for r in [r for r in recs if r["degradation_class"] == c]:
            x = np.arange(r["n_lines"]) - (r["onset_line"] if c > 0 else 0)
            ax.plot(x, r["p_deg"], lw=0.6, alpha=0.5, color=COL[c] if r["pitch"] == 1 else "#ff922b")
        ax.axhline(tau, color="k", ls="--", lw=0.8)
        if c > 0:
            ax.axvline(0, color="r", lw=0.8)
        ax.set_title(CLASS[c]); ax.set_xlabel("line − onset" if c else "line")
    axes[0].set_ylabel("baseline p_deg")
    axes[0].plot([], [], color=COL[0], label="1 nm/px"); axes[0].plot([], [], color="#ff922b", label="5 nm/px")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Official baseline p_deg trajectories on train (dashed: τ; red: true onset)")
    fig.tight_layout(); fig.savefig(FIG / "exp00_baseline_pdeg_trajectories.png", dpi=150); plt.close(fig)

    # 3. example images: one scan per class (1 nm/px), onset & trigger marked, plus a healthy vs degraded line
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.2), gridspec_kw={"height_ratios": [3, 1.2]})
    for j, c in enumerate(range(5)):
        cand = [r for r in recs if r["degradation_class"] == c and r["pitch"] == 1.0 and r["source"] == "analytic"]
        r = cand[0]
        tr, re = load_scan("train", r["scan_id"])
        img = np.minimum(tr, re).astype(np.float64)
        img = img - np.median(img, axis=1, keepdims=True)  # display-only row levelling
        lo, hi = np.percentile(img, [1, 99])
        ax = axes[0, j]
        ax.imshow(img, cmap="afmhot", vmin=lo, vmax=hi, aspect="auto")
        trig = rows[r["scan_id"]]["predicted_onset"]
        if c > 0:
            ax.axhline(r["onset_line"], color="cyan", ls="--", lw=1.2, label="true onset")
        if trig >= 0:
            ax.axhline(trig, color="lime", lw=1.2, label="baseline trigger")
        ax.set_title(f"{CLASS[c]} · {r['scan_id']} · {r['category']}", fontsize=9)
        ax.set_xticks([]); ax.set_ylabel("scan line y")
        if j == 1:
            ax.legend(fontsize=7, loc="lower left")
        ax2 = axes[1, j]
        y_pre = max(0, (r["onset_line"] if c else 512) - 60)
        y_post = min(1023, (r["onset_line"] if c else 512) + 60)
        x = np.arange(img.shape[1])
        ax2.plot(x, tr[y_pre] - np.median(tr[y_pre]), lw=0.7, label=f"line {y_pre} (pre)")
        ax2.plot(x, tr[y_post] - np.median(tr[y_post]), lw=0.7, label=f"line {y_post} (post)")
        ax2.set_xlim(0, 300); ax2.set_xlabel("x (px)"); ax2.set_ylabel("height (nm)")
        ax2.legend(fontsize=7, frameon=False)
    fig.suptitle("Train examples (1 nm/px, analytic surfaces): image with onset and baseline trigger; trace rows 60 lines before/after onset")
    fig.tight_layout(); fig.savefig(FIG / "exp00_examples_onset_trigger.png", dpi=130); plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
