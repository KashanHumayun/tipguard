"""Stage 4 figures. Trajectory scans are chosen by rule: the first dev scan id of
every (class, pitch), as in Stages 2 and 3, plus the two fitting-clean scans with
the highest out-of-fold belief (they set the threshold)."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, bayes as B, stage2
from stage3_plots import AXIS, FIGURES, GRID, INK, INK2, TITLES, legend, tidy

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
LOW, HIGH = 1e-4, 1 - 1e-6


def trajectories(config, diagnostics):
    name, tau = config["name"], config["tau"]
    dev = stage2.scan_table("dev")
    panels = [(min((s for s in dev if s["class"] == c and s["pitch"] == p), key=lambda s: s["id"]), "dev")
              for c in range(5) for p in (1.0, 5.0)]
    peaks = diagnostics[name]["clean_peaks"]["oof"]
    fit = {s["id"]: s for s in stage2.scan_table("fit")}
    panels += [(fit[s], "oof") for s in sorted(peaks, key=peaks.get, reverse=True)[:2]]
    prior = B.BeliefFilter(config["hazard"], config["type_weights"], config["beta"])
    prior_p = np.zeros(1024)
    for n in range(116):
        prior_p[96 + 8 * n + 7:] = B.belief_outputs(prior.update(np.zeros(5)))[0]
    fig, axes = plt.subplots(6, 2, figsize=(11, 12.5), dpi=140, sharex=True, sharey=True)
    for ax, (scan, split) in zip(axes.flat, panels):
        with np.load(ROOT / f"runs/stage4/{name}/{split}/{scan['id']}.npz") as z:
            p = z["p_deg"]
        ax.plot(np.clip(prior_p, LOW, HIGH), color=AXIS, linewidth=1.4, label="prior only (no evidence)")
        ax.plot(np.clip(p, LOW, HIGH), color=BLUE, linewidth=1.4, label="p_deg")
        ax.axhline(tau, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), label="provisional threshold")
        if scan["class"]:
            ax.axvline(scan["onset"], color=INK, linewidth=1.0, label="true onset")
        hits = np.flatnonzero(p >= tau)
        outcome = "missed" if scan["class"] else "no trigger"
        if hits.size:
            y = int(hits[0])
            ax.plot(y, np.clip(p[y], LOW, HIGH), "o", color=BLUE, markersize=8, markeredgecolor="white",
                    markeredgewidth=1.5, label="first trigger", zorder=5)
            outcome = ("false alarm" if not scan["class"] else "premature" if y < scan["onset"]
                       else f"+{y - scan['onset']} rows")
        where = ", fitting scan out of fold" if split == "oof" else ""
        ax.set_title(f"{TITLES[scan['class']]}, {scan['pitch']:g} nm/px ({scan['id'][5:]}{where}): {outcome}",
                     fontsize=8.5, color=INK, loc="left")
        ax.set_yscale("logit")
        ax.set_ylim(LOW, HIGH)
        ax.set_yticks([0.001, 0.1, 0.5, 0.9, 0.999, 0.99999], ["0.001", "0.1", "0.5", "0.9", "0.999", "0.99999"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(0, 1023)
        tidy(ax)
    for ax in axes[-1]:
        ax.set_xlabel("scan row", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("p_deg (log-odds scale)", fontsize=8, color=INK2)
    legend(fig, axes)
    fig.suptitle(f"Bayes {name}: belief trajectories", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIGURES / "stage4_trajectories.png")
    plt.close(fig)


def overview(results, diagnostics):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), dpi=140)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    for name, colour, marker in (("B", BLUE, "o"), ("A", ORANGE, "s")):
        bins = diagnostics[name]["reliability"]["oof"]["bins"]
        ax.plot([b["mean_belief"] for b in bins], [b["observed_damaged"] for b in bins], color=colour,
                marker=marker, markersize=6, linewidth=2, label=f"Bayes {name}")
    ax.set(xlim=(-0.02, 1.02), ylim=(0, 1.02))
    ax.set_xlabel("stated p_deg (bin mean)", fontsize=8, color=INK2)
    ax.set_ylabel("share of rows truly damaged", fontsize=8, color=INK2)
    ax.set_title("Belief v. outcome, out of fold", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[1]
    edges = diagnostics["onset_bins"]
    for c, colour, marker in ((1, BLUE, "o"), (2, ORANGE, "s"), (3, AQUA, "^"), (4, YELLOW, "D")):
        ax.plot(range(len(edges) - 1), diagnostics["emission_evidence_oof"]["around_onset"][str(c)],
                color=colour, marker=marker, markersize=5, linewidth=2, label=TITLES[c])
    ax.axvline(2.5, color=INK, linewidth=1)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(range(len(edges) - 1), [f"{a}\n{b}" for a, b in zip(edges[:-1], edges[1:])])
    ax.set_xlabel("rows from onset (bin)", fontsize=8, color=INK2)
    ax.set_ylabel("log likelihood ratio per block", fontsize=8, color=INK2)
    ax.set_title("Evidence for the true damage class, out of fold", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[2]
    for m, where, text, colour, marker in (
            ("bayes_" + results["selected"], "oof", "Bayes " + results["selected"], BLUE, "o"),
            ("gbdt_B", "oof", "GBDT B", ORANGE, "s"), ("cusum", "fit", "CUSUM (in-sample)", AQUA, "^"),
            ("baseline", "fit", "Official baseline (in-sample)", YELLOW, "D")):
        curve = results["operating_curves_diagnostic"][m][where]
        ax.plot([int(k) for k in curve], [v["latency_mean"] for v in curve.values()], color=colour,
                marker=marker, markersize=5, linewidth=2, label=text)
    ax.axvline(1, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_ylim(0, 400)
    ax.set_xlabel("clean fitting scans allowed to alarm (of 20; rule: 1)", fontsize=8, color=INK2)
    ax.set_ylabel("mean penalised latency, rows", fontsize=8, color=INK2)
    ax.set_title("Latency v. false alarms, fitting scans", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, facecolor="white", edgecolor="none", framealpha=1, loc="lower left")
    for ax in axes:
        tidy(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "stage4_diagnostics.png")
    plt.close(fig)


def main():
    diagnostics = json.loads((ROOT / "reports/stage4_diagnostics.json").read_text())
    trajectories(json.loads((ROOT / "configs/bayes.json").read_text()), diagnostics)
    overview(json.loads((ROOT / "reports/stage4_results.json").read_text()), diagnostics)


if __name__ == "__main__":
    main()
