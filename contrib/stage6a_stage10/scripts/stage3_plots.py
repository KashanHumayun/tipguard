"""Stage 3 figures. Trajectory scans are chosen by rule, not by outcome: the
first dev scan id of every (class, pitch), the same scans as in Stage 2."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, stage2

BLUE, ORANGE = "#257de0", "#f47230"  # regularised (selected), standard
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TITLES = ("Clean", "Gradual blunting", "Abrupt fracture", "Double tip", "Debris pickup")
NAMES = {"regularised": "B regularised (selected)", "standard": "A standard"}
COLOURS = {"regularised": BLUE, "standard": ORANGE}
FIGURES = ROOT / "reports/figures"


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=7, length=2)


def legend(fig, axes):
    handles = {}
    for ax in np.ravel(axes):
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="upper right", ncol=5, fontsize=8, frameon=False)


def trajectories(config):
    scans = stage2.scan_table("dev")
    fig, axes = plt.subplots(5, 2, figsize=(11, 10), dpi=140, sharex=True, sharey=True)
    for c in range(5):
        for j, pitch in enumerate((1.0, 5.0)):
            scan = min((s for s in scans if s["class"] == c and s["pitch"] == pitch), key=lambda s: s["id"])
            with np.load(ROOT / f"runs/stage3/{config['name']}/dev/{scan['id']}.npz") as z:
                p = z["p_deg"]
            ax = axes[c, j]
            ax.plot(p, color=BLUE, linewidth=1.0, label="p_deg")
            ax.axhline(config["tau"], color=INK2, linewidth=0.8, linestyle=(0, (4, 3)),
                       label="provisional threshold")
            ax.axhline(config["tau_oof"], color=INK2, linewidth=0.9, linestyle=(0, (1, 2)),
                       label="out-of-fold threshold")
            if c:
                ax.axvline(scan["onset"], color=INK, linewidth=1.0, label="true onset")
            hits = np.flatnonzero(p >= config["tau"])
            outcome = "no trigger"
            if hits.size:
                y = int(hits[0])
                ax.plot(y, p[y], "o", color=BLUE, markersize=8, markeredgecolor="white",
                        markeredgewidth=1.5, label="first trigger (provisional)", zorder=5)
                outcome = ("false alarm" if not c else "premature" if y < scan["onset"]
                           else f"+{y - scan['onset']} rows")
            elif c:
                outcome = "missed"
            ax.set_title(f"{TITLES[c]}, {pitch:g} nm/px ({scan['id'][5:]}): {outcome}",
                         fontsize=8.5, color=INK, loc="left")
            tidy(ax)
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 1023)
    for ax in axes[-1]:
        ax.set_xlabel("scan row", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("p_deg = 1 - P(clean)", fontsize=8, color=INK2)
    legend(fig, axes)
    fig.suptitle("Development scans: GBDT B", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(FIGURES / "stage3_trajectories.png")
    plt.close(fig)


def onset_profiles(diagnostics):
    edges = np.array(diagnostics["onset_bins"])
    centres = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), dpi=140, sharey=True)
    for c, ax in enumerate(axes, start=1):
        for name in ("standard", "regularised"):
            mean = diagnostics[name]["around_onset"]["out_of_fold"][str(c)]["mean"]
            ax.plot(range(len(centres)), mean, color=COLOURS[name], linewidth=2, marker="o",
                    markersize=4.5, label=NAMES[name])
        ax.axvline(2.5, color=INK, linewidth=1.0)
        ax.set_title(TITLES[c], fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(len(centres)),
                      [f"{lo}\n{hi}" for lo, hi in zip(edges[:-1], edges[1:])])
        ax.set_xlabel("rows from onset (bin)", fontsize=8, color=INK2)
        ax.set_ylim(0, 1)
        tidy(ax)
    axes[0].set_ylabel("mean p_deg", fontsize=8, color=INK2)
    legend(fig, axes)
    fig.suptitle("Fitting scans, out of fold: score around onset", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / "stage3_onset_profiles.png")
    plt.close(fig)


def importance(diagnostics):
    families = ["radius", "morphology", "spectral", "trace_retrace", "ghost", "pitch"]
    count = diagnostics["standard"]["importance"]["features_per_family"]
    labels = [f"{f.replace('_', '-')} ({count[f]})" for f in families]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=140, sharey=True)
    y = np.arange(len(families))
    for name, offset in (("regularised", -0.19), ("standard", 0.19)):
        d = diagnostics[name]["importance"]
        axes[0].barh(y + offset, [d["gain_share_by_family"][f] for f in families], height=0.34,
                     color=COLOURS[name], label=NAMES[name])
        axes[1].barh(y + offset, [d["permutation_loss_increase"][f]["clean_vs_damaged"] for f in families],
                     height=0.34, color=COLOURS[name], label=NAMES[name])
    axes[0].set_title("Share of split gain (training)", fontsize=9, color=INK, loc="left")
    axes[1].set_title("Held-out loss increase when permuted", fontsize=9, color=INK, loc="left")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    for ax in axes:
        tidy(ax, "x")
    legend(fig, axes)
    fig.suptitle("Feature families (number of features)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / "stage3_importance.png")
    plt.close(fig)


def main():
    config = json.loads((ROOT / "configs/supervised.json").read_text())
    diagnostics = json.loads((ROOT / "reports/stage3_diagnostics.json").read_text())
    trajectories(config)
    onset_profiles(diagnostics)
    importance(diagnostics)


if __name__ == "__main__":
    main()
