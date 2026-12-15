"""EXP09 figures: learning curve, latency CDF vs baseline, breakdown by class/pitch/source."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402

M, F = paths.RESULTS / "metrics", paths.RESULTS / "figures"
S = json.loads((M / "exp09_summary.json").read_text())
lb = M / "leaderboard"

# 1. learning curve
c = pd.DataFrame(S["learning_curve"])
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for col, lab, mk in (("official_mean", "official train (unseen, 150 scans)", "o"), ("synthA_mean", "synthA (held-out synthetic, 100)", "s")):
    g = c.groupby("n")[col]
    ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, marker=mk, capsize=3, label=lab)
base = json.loads((lb / "official_baseline.json").read_text())["all"]["latency_mean"]
ax.axhline(base, color="k", ls="--", lw=1, label=f"official baseline on official train ({base:.0f})")
ax.set_xscale("log"); ax.set_xlabel("number of synthetic training scans"); ax.set_ylabel("mean detection latency (lines)")
ax.set_title("EXP09 learning curve (FAR ≤ 5 % protocol; mean ± sd over 3 subsets)", fontsize=9)
ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(F / "exp09_learning_curve.png", dpi=150); plt.close(fig)

# 2. latency CDF + breakdown
a = pd.read_csv(lb / "exp09_synth_hgb_per_scan.csv"); b = pd.read_csv(lb / "official_baseline_per_scan.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for df, lab in ((b, "official baseline"), (a, "EXP09 synth-trained HGB + CUSUM")):
    d = df[df.cls > 0]
    lat = np.sort(np.where(d.outcome == "valid", d.latency, np.inf))
    axes[0].step(lat, np.arange(1, lat.size + 1) / lat.size, where="post", label=lab)
axes[0].set_xlim(0, 400); axes[0].set_xlabel("lines after onset"); axes[0].set_ylabel("fraction of 120 degraded scans validly detected")
axes[0].legend(fontsize=8, frameon=False); axes[0].set_title("Valid detections vs latency (train, 5-fold τ)", fontsize=9)
groups = [("cls", {1: "blunt", 2: "fract", 3: "double", 4: "debris"}), ("pitch", {1.0: "1 nm", 5.0: "5 nm"}),
          ("source", {"analytic": "analytic", "SimuScan": "SimuScan", "afMLevel": "afMLevel"})]
labels, va, vb = [], [], []
for col, names in groups:
    for k, n in names.items():
        labels.append(n)
        va.append(a[(a[col] == k) & (a.cls > 0)].latency.mean()); vb.append(b[(b[col] == k) & (b.cls > 0)].latency.mean())
x = np.arange(len(labels))
axes[1].bar(x - 0.2, vb, 0.4, label="baseline"); axes[1].bar(x + 0.2, va, 0.4, label="EXP09")
axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=30, fontsize=8); axes[1].set_ylabel("mean latency (lines)")
axes[1].legend(fontsize=8, frameon=False); axes[1].set_title("Mean latency by class / pitch / surface source", fontsize=9)
fig.tight_layout(); fig.savefig(F / "exp09_vs_baseline.png", dpi=150); plt.close(fig)
print("ok")
