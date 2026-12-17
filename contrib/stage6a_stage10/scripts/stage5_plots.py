"""Figures of Stage 5: reports/figures/stage5_trajectories.png and stage5_diagnostics.png."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stage5_common as C
from spm import ROOT, stage2

COLORS = {"gbdt_A": "#257de0", "changeonly": "#f47230", "cusum_oof": "#00b894", "local": "#f2a600"}
GRAY = "#9aa0a6"
LABEL = {"gbdt_A": "GBDT A", "changeonly": "Change-only GBDT", "cusum_oof": "CUSUM (OOF)",
         "local": "Local multiscale", "gbdt_B": "GBDT B", "bayes_B": "Bayes B", "baseline": "Baseline"}
OOF = {"gbdt_A": "runs/stage3/standard/oof", "changeonly": "runs/stage5/changeonly/oof",
       "cusum_oof": "runs/stage5/cusum/oof", "local": "runs/stage5/local/oof"}
DEV = {"gbdt_A": "runs/stage3/standard/dev", "changeonly": "runs/stage5/changeonly/dev",
       "cusum_oof": "runs/stage2/cusum/dev", "local": "runs/stage5/local/dev"}
CLASSES = ("clean", "blunting", "fracture", "double tip", "debris")
LIMIT = 8.0


def margin(p, tau):
    """Log odds above the method's own threshold (0 = alarm), clipped for display."""
    logit = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(x, 1e-6, 1 - 1e-6))
    return np.clip(logit(p) - logit(tau), -LIMIT, LIMIT)


def read(folder, scan_id):
    with np.load(ROOT / folder / f"{scan_id}.npz") as z:
        return z["p_deg"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, color="#555555")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)


def trajectories(tau):
    fit = {s["id"]: s for s in C.fit_scans()}
    dev = {s["id"]: s for s in stage2.scan_table("dev")}
    panels = [("scan_train_123", "oof"), ("scan_train_069", "oof"), ("scan_train_091", "dev"),
              ("scan_train_120", "dev")]
    for pitch in (1.0, 5.0):
        for c in range(1, 5):
            first = sorted(i for i, s in fit.items() if s["class"] == c and s["pitch"] == pitch)[0]
            panels.append((first, "oof"))
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.2), sharex=True, sharey=True)
    for ax, (sid, split) in zip(axes.ravel(), panels):
        s = (fit if split == "oof" else dev)[sid]
        ax.axvspan(0, 96, color="#f2f2f2", linewidth=0)
        ax.axhline(0, color="#333333", linewidth=0.8)
        for m in COLORS:
            p = read((OOF if split == "oof" else DEV)[m], sid)
            ax.plot(np.arange(96, p.size), margin(p[96:], tau[m]), color=COLORS[m], linewidth=1.4)
        if s["class"]:
            ax.axvline(s["onset"], color="#333333", linewidth=0.8, linestyle="--")
        ax.set_title(f"{sid.replace('scan_', '')} | {s['pitch']:g} nm | {CLASSES[s['class']]} | "
                     f"{'OOF' if split == 'oof' else 'dev'}", fontsize=8.5)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("log odds above own threshold", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("row", fontsize=8)
    handles = [plt.Line2D([], [], color=COLORS[m], linewidth=2) for m in COLORS]
    handles += [plt.Line2D([], [], color="#333333", linewidth=0.8, linestyle="--")]
    fig.legend(handles, [LABEL[m] for m in COLORS] + ["onset"], loc="upper center", ncol=5,
               fontsize=9, frameon=False)
    fig.text(0.5, 0.005, "Top row: clean scans that set or broke earlier thresholds. Rows 2-3: first OOF fitting "
             "scan of each class at 1 and 5 nm/px. Above 0 = alarm. Grey band: warm-up. Values clipped at +-8.",
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(ROOT / "reports/figures/stage5_trajectories.png", dpi=130)
    plt.close(fig)


def diagnostics(oof, tau):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    order = ("baseline", "gbdt_B", "bayes_B", "cusum_oof", "gbdt_A", "changeonly", "local")
    ks = np.arange(6)
    ends = {}
    for m in order:
        curve = oof["operating_curves"][m]
        y = [curve[str(k)]["latency_mean"] for k in ks]
        color = COLORS.get(m, GRAY)
        a.plot(ks, y, color=color, linewidth=2 if m in COLORS else 1.2, marker="o", markersize=4,
               zorder=3 if m in COLORS else 2)
        ends[m] = y[-1]
    placed = []
    for m in sorted(ends, key=ends.get):  # end labels at least 9 rows apart
        y = max(ends[m], placed[-1] + 9) if placed else ends[m]
        placed.append(y)
        a.annotate(LABEL[m], (ks[-1], ends[m]), xytext=(ks[-1] + 0.12, y), textcoords="data", fontsize=8,
                   color="#333333", va="center")
    a.axvline(1, color="#333333", linewidth=0.8, linestyle=":")
    a.set_xlabel("clean fitting scans allowed to alarm (of 20)", fontsize=9)
    a.set_ylabel("OOF mean penalised latency (rows)", fontsize=9)
    a.set_xlim(-0.2, 6.6)
    a.set_title("Operating points, out of fold (k = 1: official 5 % rule)", fontsize=10)
    style(a)

    scans = [s for s in C.fit_scans() if s["class"]]
    edges = np.arange(-128, 385, 32)
    for m in COLORS:
        cells = [[] for _ in edges[:-1]]
        for s in scans:
            p = margin(read(OOF[m], s["id"]), tau[m])
            d = np.arange(p.size) - s["onset"]
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                keep = (d >= lo) & (d < hi) & (np.arange(p.size) >= 96)
                if keep.any():
                    cells[i].append(p[keep].mean())
        b.plot((edges[:-1] + edges[1:]) / 2, [np.mean(c) for c in cells], color=COLORS[m], linewidth=2,
               marker="o", markersize=4, label=LABEL[m])
    b.axhline(0, color="#333333", linewidth=0.8)
    b.axvline(0, color="#333333", linewidth=0.8, linestyle="--")
    b.set_xlabel("rows from onset (32-row bins)", fontsize=9)
    b.set_ylabel("mean log odds above own threshold", fontsize=9)
    b.set_title("80 damaged fitting scans, out of fold", fontsize=10)
    b.legend(fontsize=8, frameon=True, facecolor="white", edgecolor="#dddddd", loc="lower right")
    style(b)
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/stage5_diagnostics.png", dpi=130)
    plt.close(fig)


def main():
    oof = json.loads((ROOT / "reports/stage5_oof.json").read_text())
    tau = oof["tau"]
    trajectories(tau)
    diagnostics(oof, tau)
    print("written")


if __name__ == "__main__":
    main()
