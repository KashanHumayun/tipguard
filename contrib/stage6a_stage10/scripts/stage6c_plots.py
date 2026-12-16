"""Figures of Stage 6C: reports/figures/stage6c_false_alarms.png and stage6c_tradeoff.png."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stage5_common as C
import stage6b_common as K
import stage6c_common as P
from spm import ROOT

BLUE, ORANGE, INK, MUTED, GRID, RED = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#ec4647"
RES = json.loads((ROOT / "reports/stage6c_results.json").read_text())
FROZEN = json.loads(P.FROZEN.read_text())
COLORS = {"stage6a": BLUE, "stage6c": ORANGE}
LABELS = {"stage6a": "Stage 6A", "stage6c": "Stage 6C (augmented)"}


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(labelsize=8, color="#999999", labelcolor=MUTED)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def false_alarms():
    m = RES["methods"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    ax = axes[0]
    style(ax)
    groups = [(b, k) for b in P.BANKS for k in ("1", "0")]
    for j, n in enumerate(("stage6a", "stage6c")):
        x = np.arange(len(groups)) + (j - 0.5) * 0.36
        v = [m[n][b][f"tau_{k}"] for b, k in groups]
        far = np.array([d["far"] for d in v])
        lo = far - np.array([d["wilson_95"][0] for d in v])
        hi = np.array([d["wilson_95"][1] for d in v]) - far
        ax.bar(x, far, 0.32, color=COLORS[n], label=LABELS[n])
        ax.errorbar(x, far, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.axhline(0.05, color=RED, linewidth=0.8)
    ax.text(-0.45, 0.058, "5 %", fontsize=7.5, color=INK, ha="left")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{'audit (fresh)' if b == 'audit2' else 'optimisation'}\nτ{k}" for b, k in groups], fontsize=7.5)
    ax.set_ylabel("simulated clean FAR (of 120), Wilson 95 %", fontsize=9, color=MUTED)
    ax.set_ylim(0, 0.45)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("Simulated clean false-alarm rate", fontsize=9, color=INK, loc="left")

    ax = axes[1]
    style(ax)
    x = np.arange(len(K.FAMILIES))
    for j, n in enumerate(("stage6a", "stage6c")):
        for i, pitch in enumerate(("1nm", "5nm")):
            sc = P.BANKS["audit2"]()
            peaks = np.array(m[n]["audit2"]["_peaks"])
            hits = peaks >= FROZEN[n]["tau_1"]
            counts = [sum(h for h, s in zip(hits, sc) if s["family"] == f and f"{s['pixel_size_nm']:g}nm" == pitch) for f in K.FAMILIES]
            ax.bar(x + (2 * j + i - 1.5) * 0.2, counts, 0.18, color=COLORS[n] if i == 0 else "white", edgecolor=COLORS[n],
                   hatch=None if i == 0 else "///", linewidth=1, label=f"{LABELS[n]}, {pitch}")
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", " ") for f in K.FAMILIES], fontsize=8)
    ax.set_ylim(0, 10)
    ax.set_ylabel("alarms at τ₁ (of 10 per cell)", fontsize=9, color=MUTED)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    ax.set_title("Fresh audit bank: alarms by surface family and pitch", fontsize=9, color=INK, loc="left")

    ax = axes[2]
    style(ax, "both")
    a = np.array(m["stage6a"]["audit2"]["_peaks"])
    c = np.array(m["stage6c"]["audit2"]["_peaks"])
    ax.scatter(a, c, s=16, color=INK, alpha=0.7, edgecolor="white", linewidth=0.3)
    ax.axvline(FROZEN["stage6a"]["tau_1"], color=BLUE, linewidth=1)
    ax.axhline(FROZEN["stage6c"]["tau_1"], color=ORANGE, linewidth=1)
    lim = max(a.max(), c.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#999999", linewidth=0.8, linestyle="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    t = RES["mcnemar"]["audit2/tau_1"]
    ax.text(0.98 * lim, 0.03 * lim, f"alarm only 6A: {t['alarm_only_stage6a']}\nalarm only 6C: {t['alarm_only_stage6c']}\n"
            f"McNemar p = {t['p_exact_two_sided']:.2g}", fontsize=7.5, color=INK, ha="right", va="bottom")
    ax.set_xlabel("Stage 6A peak (blue line: its τ₁)", fontsize=8, color=MUTED)
    ax.set_ylabel("Stage 6C peak (orange line: its τ₁)", fontsize=8, color=MUTED)
    ax.set_title("Paired clean peaks, fresh audit bank", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/stage6c_false_alarms.png", dpi=150)
    plt.close(fig)


def tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    scans = C.fit_scans()
    for n in ("stage6a", "stage6c"):
        pol = P.policy(RES["centers"][n])
        bank = P.CenterBank(scans, P.fit_dev_bases("oof", scans, n == "stage6c"), RES["centers"][n])
        preds = K.extend(bank.outputs(pol), K.load_g("oof", scans))
        peaks = np.array(RES["methods"][n]["optimisation"]["_peaks"])
        taus = np.sort(np.concatenate([np.linspace(0.12, 0.6, 97), [FROZEN[n]["tau_0"], FROZEN[n]["tau_1"]]]))
        lat = [K.point(scans, preds, t)["latency_mean"] for t in taus]
        rr = [float(np.mean(peaks >= t)) for t in taus]
        style(axes[0], "both")
        axes[0].plot(rr, lat, color=COLORS[n], linewidth=2, label=LABELS[n])
        for k in ("0", "1"):
            t = FROZEN[n][f"tau_{k}"]
            axes[0].scatter(float(np.mean(peaks >= t)), K.point(scans, preds, t)["latency_mean"], s=30, color=COLORS[n],
                            edgecolor=INK, zorder=3)
            axes[0].annotate(f"τ{k}", (float(np.mean(peaks >= t)), K.point(scans, preds, t)["latency_mean"]),
                             xytext=(5, -10), textcoords="offset points", fontsize=7.5, color=INK)
    axes[0].axvline(0.05, color=RED, linewidth=0.8)
    axes[0].set_xlabel("simulated clean FAR (optimisation bank, 120 scans)", fontsize=8, color=MUTED)
    axes[0].set_ylabel("OOF mean penalised latency (rows)", fontsize=9, color=MUTED)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title("Latency against simulated false alarms (threshold sweep)", fontsize=9, color=INK, loc="left")

    ax = axes[1]
    style(ax)
    names = ("blunting", "fracture", "double tip", "debris")
    x = np.arange(4)
    for j, n in enumerate(("stage6a", "stage6c")):
        pc = RES["methods"][n]["oof"]["tau_1"]["per_class"]
        ax.bar(x + (j - 0.5) * 0.36, [pc[c]["latency_mean"] for c in "1234"], 0.32, color=COLORS[n], label=LABELS[n])
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("OOF mean penalised latency at τ₁ (rows)", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Per-class OOF latency at each detector's τ₁", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/stage6c_tradeoff.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    false_alarms()
    tradeoff()
