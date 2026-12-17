"""Figures of Stage 6A: reports/figures/stage6a_geometry.png and stage6a_trajectories.png."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stage5_common as C
from spm import ROOT, geometric as GEO, stage2

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, RED = "#191919", "#666666", "#e6e6e6", "#ec4647"
CLASSES = ("clean", "blunting", "fracture", "double tip", "debris")
RES = json.loads((ROOT / "reports/stage6a_results.json").read_text())
TAU = RES["tau_unchanged"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(labelsize=8, color="#999999", labelcolor=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def g_of(split, sid):
    with np.load(ROOT / "runs/stage6a/g" / split / f"{sid}.npz") as z:
        return z["G"]


def geometry(scans):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1.2, 1.1, 1]})
    ax = axes[0]
    style(ax)
    bins = np.linspace(-25, 3, 141)
    for pitch, color in ((1.0, BLUE), (5.0, ORANGE)):
        vals = np.concatenate([g_of(sp, s["id"])[1:s["onset"] if s["class"] else None] for sp, s in scans if s["pitch"] == pitch])
        ax.hist(vals, bins=bins, color=color, alpha=0.75, log=True, label=f"{pitch:g} nm/px (max {vals.max():.2f} nm)")
    ax.axvline(GEO.MARGIN_NM, color=RED, linewidth=1.4)
    ax.text(GEO.MARGIN_NM - 0.3, 3e3, "alarm: G > 2 nm", color=INK, fontsize=8, ha="right")
    ax.axvline(0, color="#999999", linewidth=0.8, linestyle="--")
    ax.text(-0.3, 3e2, "noise-free bound", color=MUTED, fontsize=8, ha="right")
    ax.set_xlabel("G(t) on nominal-tip rows (nm): clean scans and rows before onset, fit + dev", fontsize=8, color=MUTED)
    ax.set_ylabel("rows", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("No nominal-tip row comes within 1.3 nm of the alarm margin", fontsize=9, color=INK, loc="left")

    ax = axes[1]
    style(ax)
    rng = np.random.default_rng(0)
    for sp, s in scans:
        if not s["class"]:
            continue
        g = g_of(sp, s["id"])[s["onset"]]
        x = s["class"] + rng.uniform(-0.18, 0.18)
        ax.scatter(x, np.clip(g, -30, 50), s=22, color=BLUE if s["pitch"] == 1.0 else ORANGE,
                   marker="o" if sp == "fit" else "D", edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(GEO.MARGIN_NM, color=RED, linewidth=1.4)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(CLASSES[1:], fontsize=8)
    ax.set_ylabel("G at the true onset row (nm)", fontsize=9, color=MUTED)
    counts = RES["oof"]["g_diagnostics"]["G_at_onset_by_class"]
    for c in "1234":
        ax.text(int(c), 47, f"{counts[c]['fired']}/{counts[c]['n']} fit", ha="center", fontsize=8, color=INK)
    ax.set_ylim(-32, 52)
    ax.set_title("Onset-row G by class (blue 1 nm, orange 5 nm; diamonds dev)", fontsize=9, color=INK, loc="left")

    ax = axes[2]
    style(ax)
    ps = {**RES["oof"]["g_diagnostics"]["per_scan"], **RES["dev"]["g_diagnostics"]["per_scan"]}
    for v in ps.values():
        ax.scatter(v["line_noise"], v["max_G_nominal"], s=20, color=BLUE if v["pitch"] == 1.0 else ORANGE,
                   edgecolor="white", linewidth=0.5)
    ax.axhline(GEO.MARGIN_NM, color=RED, linewidth=1.4)
    ax.set_xlabel("1/f line-offset rms of the scan (nm, label metadata)", fontsize=8, color=MUTED)
    ax.set_ylabel("max G over nominal-tip rows (nm)", fontsize=9, color=MUTED)
    ax.set_ylim(-1.5, 2.5)
    ax.set_title("Per-scan maximum vs line noise", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/stage6a_geometry.png", dpi=150)
    plt.close(fig)


def trajectories(scans):
    ps = RES["oof"]["g_diagnostics"]["per_scan"]
    change = RES["oof"]["per_scan_latency_change_unchanged_tau"]
    pick = []
    for c in (2, 3, 4):  # first fired event per class whose latency changed
        pick.append(next(k for k, v in sorted(ps.items()) if v["class"] == c and k in change))
    pick.append(next(k for k, v in sorted(change.items()) if v["outcome_5b"] == "missed" and k not in pick))
    pick.append(next(k for k, v in sorted(ps.items()) if v["class"] == 2 and v["G_at_onset"] <= 2))
    pick.append(next(k for k, v in sorted(ps.items()) if v["class"] == 1))
    clean = sorted((v["max_G_nominal"], k) for k, v in ps.items() if v["class"] == 0)
    pick.append(clean[-1][1])
    pick.append(next(k for k, v in sorted(ps.items()) if v["class"] == 4 and k not in change))
    table = {s["id"]: s for _, s in scans}
    fig, axes = plt.subplots(4, 4, figsize=(14, 7.6), sharex=True, gridspec_kw={"height_ratios": [1, 0.8, 1, 0.8]})
    for n, sid in enumerate(pick):
        s = table[sid]
        ga, pa = axes[2 * (n // 4), n % 4], axes[2 * (n // 4) + 1, n % 4]
        style(ga)
        style(pa)
        g = g_of("fit", sid)
        ga.plot(np.arange(1, 1024), np.clip(g[1:], -40, 50), color=MUTED, linewidth=0.7)
        ga.axhline(GEO.MARGIN_NM, color=RED, linewidth=1)
        with np.load(ROOT / "runs/stage5b/policy/oof" / f"{sid}.npz") as z:
            p = z["p_deg"]
        with np.load(ROOT / "runs/stage6a/extension/oof" / f"{sid}.npz") as z:
            p2 = z["p_deg"]
        pa.plot(p2, color=INK, linewidth=1.6, label="5B + geometric")
        pa.plot(p, color=BLUE, linewidth=1.0, label="Stage 5B")
        pa.axhline(TAU, color="#999999", linewidth=0.8, linestyle="--")
        for ax in (ga, pa):
            if s["class"]:
                ax.axvline(s["onset"], color=RED, linewidth=0.8, alpha=0.6)
        ga.set_ylim(-42, 52)
        pa.set_ylim(-0.03, 1.05)
        fired = int(np.sum(g > GEO.MARGIN_NM))
        ga.set_title(f"{sid.replace('scan_train_', '#')} {CLASSES[s['class']]}, {s['pitch']:g} nm/px; "
                     f"G > 2 on {fired} row{'s' if fired != 1 else ''}", fontsize=8, color=INK, loc="left")
        if n % 4 == 0:
            ga.set_ylabel("G (nm)", fontsize=8, color=MUTED)
            pa.set_ylabel("p_deg", fontsize=8, color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("row", fontsize=8, color=MUTED)
    handles = [plt.Line2D([], [], color=INK, linewidth=1.6, label="Stage 5B + geometric alarm"),
               plt.Line2D([], [], color=BLUE, linewidth=1, label="frozen Stage 5B"),
               plt.Line2D([], [], color=RED, linewidth=1, label="2 nm margin / true onset"),
               plt.Line2D([], [], color="#999999", linewidth=0.8, linestyle="--", label="unchanged threshold 0.183")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("OOF fitting scans: G(t) (clipped) and the two detectors' outputs", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(ROOT / "reports/figures/stage6a_trajectories.png", dpi=150)
    plt.close(fig)
    return pick


def main():
    scans = [("fit", s) for s in C.fit_scans()] + [("dev", s) for s in stage2.scan_table("dev")]
    geometry(scans)
    print(trajectories(scans))


if __name__ == "__main__":
    main()
