"""Figures of Stage 5B (ml-env: the final GP surface needs scikit-learn).

reports/figures/stage5b_bo.png           BO convergence, GP surface on the simplex, half-life
reports/figures/stage5b_trajectories.png aligned base scores and the fused score around alarms
reports/figures/stage5b_comparison.png   OOF operating curves and ablations
Also writes reports/stage5b_gp_final.json (GP fitted on all 32 evaluations; descriptive).
"""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stage5b_common as B
from stage5b_bo import gp_model
import stage5_common as C
from spm import ROOT, fusion as F, stage2

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BASE_COLOR = {"gbdt_A": BLUE, "changeonly": ORANGE, "cusum": AQUA}
BASE_LABEL = {"gbdt_A": "GBDT A", "changeonly": "Change-only GBDT", "cusum": "CUSUM"}
MARK = {"anchor": "s", "sobol": "o", "ei": "D"}
FIG = ROOT / "reports/figures"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(labelsize=8, color="#999999", labelcolor=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def ternary(w_a, w_c, w_u):
    """A at (0, 0), change-only at (1, 0), CUSUM at the top."""
    return w_c + 0.5 * w_u, math.sqrt(3) / 2 * w_u


def bo_figure(bo):
    hist = bo["history"]
    best = bo["selected_index"]
    x = np.array([B.gp_input(e["w_A"], e["w_C"], e["half_life"]) for e in hist])
    y = np.array([e["objective"] for e in hist])
    gp = gp_model().fit(x, y)
    noise = gp.kernel_.k2.noise_level * gp._y_train_std ** 2
    sel = x[best:best + 1]
    mu_sel, sd_sel = gp.predict(sel, return_std=True)
    final = {"label": "GP refitted on all 32 evaluations; descriptive only, not used for selection",
             "kernel": str(gp.kernel_), "noise_sd_rows": float(math.sqrt(noise)),
             "posterior_mean_at_selected": float(mu_sel[0]),
             "posterior_latent_sd_at_selected": float(math.sqrt(max(sd_sel[0] ** 2 - noise, 0))),
             "observed_at_selected": float(y[best])}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.25, 1.05, 1]})
    ax = axes[0]
    style(ax)
    kinds = [e["source"].split(":")[0] for e in hist]
    for kind, label in (("anchor", "anchors (base detectors)"), ("sobol", "Sobol design"), ("ei", "EI steps")):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        ax.scatter(idx, y[idx], marker=MARK[kind], s=34, facecolor="white" if kind == "sobol" else BLUE,
                   edgecolor=BLUE, linewidth=1.2, label=label, zorder=3)
    for i, e in enumerate(hist):
        if e["gp"]:
            ax.errorbar(i, e["gp"]["mean"], yerr=2 * e["gp"]["sd_latent"], color="#b0b0b0", linewidth=1,
                        capsize=2, zorder=2)
    ax.step(range(len(y)), [hist[i]["incumbent_objective"] for i in range(len(y))], where="post",
            color=INK, linewidth=2, label="incumbent", zorder=4)
    ax.axhline(y[1], color=ORANGE, linewidth=1, linestyle="--", zorder=1)
    ax.text(len(y) - 0.5, y[1] - 8, "change-only GBDT alone", color=MUTED, fontsize=8, ha="right")
    for i, name in enumerate(("GBDT A", "change-only", "CUSUM")):
        ax.annotate(name, (i, y[i]), xytext=(7, 8), textcoords="offset points", fontsize=7, color=MUTED, va="center")
    ax.annotate(f"selected {y[best]:.1f}", (best, y[best]), xytext=(-8, -16), textcoords="offset points",
                fontsize=8, color=INK, ha="center")
    ax.set_xlabel("evaluation", fontsize=9, color=MUTED)
    ax.set_ylabel("OOF mean penalised latency at k = 1 (rows)", fontsize=9, color=MUTED)
    ax.set_title("Bayesian optimisation (gray: GP mean ± 2 sd before evaluation)", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax.set_ylim(190, 340)

    ax = axes[1]
    n = 120
    pts, xy = [], []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            w_u = i / n
            w_c = j / n
            w_a = max(0.0, 1.0 - w_u - w_c)
            pts.append(B.gp_input(w_a, w_c, hist[best]["half_life"]))
            xy.append(ternary(w_a, w_c, w_u))
    mu = gp.predict(np.array(pts))
    xy = np.array(xy)
    tri = ax.tricontourf(xy[:, 0], xy[:, 1], mu, levels=np.arange(195, 345, 10), cmap="Blues_r", extend="both")
    cbar = fig.colorbar(tri, ax=ax, fraction=0.045, pad=0.02)
    cbar.ax.tick_params(labelsize=7, labelcolor=MUTED)
    cbar.set_label("GP posterior mean (rows)", fontsize=8, color=MUTED)
    for i, e in enumerate(hist):
        px, py = ternary(e["w_A"], e["w_C"], e["w_U"])
        ax.scatter(px, py, marker=MARK[kinds[i]], s=20, facecolor="white", edgecolor=INK, linewidth=0.8, zorder=3)
    px, py = ternary(hist[best]["w_A"], hist[best]["w_C"], hist[best]["w_U"])
    ax.scatter(px, py, marker="*", s=180, color=YELLOW, edgecolor=INK, linewidth=0.8, zorder=4)
    for (vx, vy), name, align in (((0, 0), "GBDT A", "right"), ((1, 0), "change-only", "left"),
                                  ((0.5, math.sqrt(3) / 2), "CUSUM", "center")):
        ax.text(vx, vy + (0.04 if align == "center" else -0.08), name, fontsize=8, color=INK, ha="center")
    ax.plot([0, 1, 0.5, 0], [0, 0, math.sqrt(3) / 2, 0], color="#999999", linewidth=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.12, 1.0)
    ax.axis("off")
    ax.set_title(f"Weights (surface at h = {hist[best]['half_life']:.1f} rows; star = selected)", fontsize=9,
                 color=INK, loc="left", pad=16)

    ax = axes[2]
    style(ax)
    for i, e in enumerate(hist):
        ax.scatter(e["half_life"], y[i], marker=MARK[kinds[i]], s=28, facecolor="white" if kinds[i] == "sobol" else BLUE,
                   edgecolor=BLUE, linewidth=1.1, zorder=3)
    hs = np.linspace(0, 32, 200)
    line = np.array([B.gp_input(hist[best]["w_A"], hist[best]["w_C"], h) for h in hs])
    m, s = gp.predict(line, return_std=True)
    s = np.sqrt(np.maximum(s ** 2 - noise, 0))
    ax.fill_between(hs, m - 2 * s, m + 2 * s, color=GRID, linewidth=0)
    ax.plot(hs, m, color=INK, linewidth=2)
    ax.text(8, m[50] - 2 * s[50] - 9, "GP mean ± 2 sd at selected weights", fontsize=8, color=MUTED)
    ax.set_xlabel("EWMA half-life h (rows)", fontsize=9, color=MUTED)
    ax.set_ylabel("rows", fontsize=9, color=MUTED)
    ax.set_title("Half-life (all evaluations)", fontsize=9, color=INK, loc="left")
    ax.set_ylim(190, 340)
    fig.tight_layout()
    fig.savefig(FIG / "stage5b_bo.png", dpi=150)
    plt.close(fig)
    return final


def trajectories(config):
    fit = {s["id"]: s for s in C.fit_scans()}
    dev = {s["id"]: s for s in stage2.scan_table("dev")}
    panels = [("scan_train_066", "oof"), ("scan_train_075", "oof"), ("scan_train_091", "dev"), ("scan_train_120", "dev")]
    for pitch in (1.0, 5.0):
        for c in range(1, 5):
            panels.append((sorted(i for i, s in fit.items() if s["class"] == c and s["pitch"] == pitch)[0], "oof"))
    logit_tau = {b: F.logit(config["centers"][b]) for b in F.BASES}
    tau_s = F.logit(config["tau"])
    classes = ("clean", "blunting", "fracture", "double tip", "debris")
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 8.4), sharex=True, sharey=True)
    for ax, (sid, split) in zip(axes.ravel(), panels):
        s = (fit if split == "oof" else dev)[sid]
        style(ax)
        ax.axvspan(0, 96, color="#f2f2f2", linewidth=0)
        ax.axhline(0, color="#999999", linewidth=0.8)
        rows = None
        for b in F.BASES:
            with np.load(ROOT / B.SPEC["base_detectors"][b][split] / f"{sid}.npz") as z:
                p = z["p_deg"]
            rows = np.arange(96, p.size)
            ax.plot(rows, [F.centered(v, logit_tau[b]) for v in p[96:]], color=BASE_COLOR[b], linewidth=1.0, alpha=0.9)
        with np.load(B.RUNS / "policy" / split / f"{sid}.npz") as z:
            p = z["p_deg"]
        fused = np.array([F.logit(v) for v in p[96:]]) - tau_s
        ax.plot(rows, fused, color=INK, linewidth=2.0)
        hit = np.flatnonzero(p >= config["tau"])
        if hit.size:
            ax.axvline(hit[0], color=INK, linewidth=1, linestyle=":")
        if s["class"]:
            ax.axvline(s["onset"], color="#ec4647", linewidth=1.2)
        alarm = f"policy alarm {hit[0]}" if hit.size else "no policy alarm"
        ax.set_title(f"{sid.replace('scan_train_', '#')} ({split}) {classes[s['class']]}, {s['pitch']:g} nm/px\n{alarm}",
                     fontsize=8, color=INK, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("row", fontsize=8, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("log odds above own threshold", fontsize=8, color=MUTED)
    axes[0, 0].set_ylim(-4.6, 4.6)
    handles = [plt.Line2D([], [], color=BASE_COLOR[b], linewidth=1.2, label=BASE_LABEL[b]) for b in F.BASES]
    handles += [plt.Line2D([], [], color=INK, linewidth=2, label="BO fusion policy (S - threshold)"),
                plt.Line2D([], [], color="#ec4647", linewidth=1.2, label="true onset"),
                plt.Line2D([], [], color=INK, linewidth=1, linestyle=":", label="policy alarm")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Aligned scores: each curve crosses 0 where that detector (or the fused policy) alarms; "
                 "gray band = warm-up", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / "stage5b_trajectories.png", dpi=150)
    plt.close(fig)


def comparison(results):
    diag = results["diagnostics"]
    curves = diag["oof_operating_curves"]
    color = {"policy": INK, "changeonly": ORANGE, "gbdt_A": BLUE, "cusum_oof": AQUA, "bayes_B": YELLOW,
             "baseline": "#9aa0a6"}
    label = {"policy": "BO policy", "changeonly": "Change-only", "gbdt_A": "GBDT A", "cusum_oof": "CUSUM",
             "bayes_B": "Bayes B", "baseline": "Baseline"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    style(ax)
    ends = []
    for m in ("baseline", "bayes_B", "cusum_oof", "gbdt_A", "changeonly", "policy"):
        ks = sorted(curves[m], key=int)
        v = [curves[m][k]["latency_mean"] for k in ks]
        ax.plot([int(k) for k in ks], v, color=color[m], linewidth=2.4 if m == "policy" else 1.6, marker="o",
                markersize=4)
        ends.append([v[-1], m])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 9)
    for v, m in ends:
        ax.text(5.15, v, label[m], color=INK, fontsize=8, va="center")
    ax.set_xlim(-0.2, 6.2)
    ax.set_xlabel("clean fitting scans (of 20) allowed to alarm, k", fontsize=9, color=MUTED)
    ax.set_ylabel("OOF mean penalised latency (rows)", fontsize=9, color=MUTED)
    ax.set_title("Operating curves (OOF; policy values are policy-development, optimistic)", fontsize=9,
                 color=INK, loc="left")

    ax = axes[1]
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    pts = results["operating_points_oof"]
    abl = diag["leave_one_detector_out"]
    smooth = diag["smoothing_only"]
    rows = [("BO policy (A + C + U, h = %.0f)" % results["policy"]["half_life"], pts["policy"]),
            ("without GBDT A", abl["without_gbdt_A"]["points"]),
            ("without change-only", abl["without_changeonly"]["points"]),
            ("without CUSUM", abl["without_cusum"]["points"]),
            ("change-only + same smoothing", smooth["changeonly"]),
            ("GBDT A + same smoothing", smooth["gbdt_A"]),
            ("change-only alone", pts["changeonly"]),
            ("GBDT A alone", pts["gbdt_A"]),
            ("CUSUM alone", pts["cusum_oof"])]
    shades = {"0": "#9dc8f7", "1": BLUE, "2": "#0e3d7e"}
    for i, (name, p) in enumerate(rows):
        yv = len(rows) - 1 - i
        vals = [p[k]["latency_mean"] for k in "012"]
        ax.plot([min(vals), max(vals)], [yv, yv], color="#cccccc", linewidth=1, zorder=1)
        for k in "012":
            ax.scatter(p[k]["latency_mean"], yv, s=40, color=shades[k], edgecolor="white", linewidth=1, zorder=3,
                       label=f"k = {k}" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8, color=INK)
    ax.set_xlabel("OOF mean penalised latency (rows)", fontsize=9, color=MUTED)
    ax.set_title("Ablations (post-freeze diagnostics, same thresholding rule)", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "stage5b_comparison.png", dpi=150)
    plt.close(fig)


def main():
    bo = json.loads((ROOT / "reports/stage5b_bo.json").read_text())
    results = json.loads((ROOT / "reports/stage5b_results.json").read_text())
    config = F.load_config()
    final = bo_figure(bo)
    B.dump(ROOT / "reports/stage5b_gp_final.json", final)
    trajectories(config)
    comparison(results)
    print(json.dumps(final, indent=1))


if __name__ == "__main__":
    main()
