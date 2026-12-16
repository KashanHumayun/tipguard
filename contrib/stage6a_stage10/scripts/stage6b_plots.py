"""Figures of Stage 6B: reports/figures/stage6b_search.png and stage6b_false_alarms.png."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stage5b_common as B
import stage6b_common as K
from spm import ROOT

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, RED = "#191919", "#666666", "#e6e6e6", "#ec4647"
BO = json.loads((ROOT / "reports/stage6b_bo.json").read_text())
RES = json.loads((ROOT / "reports/stage6b_results.json").read_text())
DIA = json.loads((ROOT / "reports/stage6b_diagnostics.json").read_text())
FROZEN = json.loads(K.FROZEN.read_text())


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(labelsize=8, color="#999999", labelcolor=MUTED)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def search():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axes[0]
    style(ax, "both")
    ax.axvspan(0, 0.05, color=AQUA, alpha=0.12, linewidth=0)
    ax.text(0.003, 236, "feasible\nr ≤ 0.05", fontsize=8, color=INK, va="top")
    for key, color, marker, label in (("sobol", ORANGE, "s", "Sobol (32)"), ("risk_aware_bo", BLUE, "o", "risk-aware BO (32)")):
        h = BO[key]
        ax.scatter([e["r"] for e in h], [e["R"] for e in h], s=26, color=color, marker=marker, edgecolor="white",
                   linewidth=0.6, label=label, zorder=3)
    for n, color, lab in (("stage6a", INK, "Stage 6A"), ("fixed_60_40", YELLOW, "fixed 60/40")):
        f = BO["fixed"][n]
        ax.scatter(f["r"], f["R"], s=90, marker="*", color=color, edgecolor="white", linewidth=0.6, zorder=4, label=lab)
    ax.set_xlim(0, 0.38)
    ax.set_ylim(145, 240)
    ax.set_xlabel("r: simulated clean FAR at the policy's own OOF τ₁ (optimisation bank)", fontsize=8, color=MUTED)
    ax.set_ylabel("R (OOF, rows)", fontsize=9, color=MUTED)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("No evaluated policy meets the 5 % constraint", fontsize=9, color=INK, loc="left")

    ax = axes[1]
    style(ax)
    for key, color, label in (("risk_aware_bo", BLUE, "risk-aware BO"), ("sobol", ORANGE, "Sobol")):
        h = BO[key]
        ax.step(range(1, 33), [e["best_F"] for e in h], where="post", color=color, linewidth=2, label=f"{label}: best F")
        ax.step(range(1, 33), np.minimum.accumulate([e["r"] for e in h]) * 1000, where="post", color=color,
                linewidth=1, linestyle="--", label=f"{label}: lowest r × 1000")
    ax.axhline(50, color=RED, linewidth=0.8)
    ax.text(32, 54, "r = 0.05 (× 1000)", fontsize=7.5, color=INK, ha="right")
    ax.set_xlabel("evaluation", fontsize=8, color=MUTED)
    ax.set_ylabel("rows (best F)  /  r × 1000", fontsize=9, color=MUTED)
    ax.set_ylim(0, 480)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.set_title("Convergence: lowest r stalls at 0.075", fontsize=9, color=INK, loc="left")

    ax = axes[2]
    style(ax)
    peaks = DIA["stage6a_clean_peaks"]
    c6a = FROZEN["comparators"]["stage6a"]
    oof, dev = B.Bank("oof"), B.Bank("dev")
    pol = B.policy(c6a["w_A"], c6a["w_C"], c6a["half_life"])
    groups = [("fitting-clean\nOOF (20)", [p.max() for s, (p, _) in zip(oof.scans, K.extend(oof.outputs(pol), K.load_g("oof", oof.scans))) if not s["class"]]),
              ("dev clean\n(5)", [p.max() for s, (p, _) in zip(dev.scans, K.extend(dev.outputs(pol), K.load_g("dev", dev.scans))) if not s["class"]])]
    for bank, lab in (("optimisation", "optimisation\nbank (120)"), ("audit", "audit\nbank (120)")):
        sc, bases, g = K.load_sim(bank)
        groups.append((lab, [p.max() for p, _ in K.extend(K.ArrayBank(sc, bases).outputs(pol), g)]))
    rng = np.random.default_rng(0)
    for i, (lab, v) in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=12, color=[BLUE, INK, ORANGE, ORANGE][i], alpha=0.8,
                   edgecolor="white", linewidth=0.3, zorder=3)
        share = np.mean(np.array(v) >= c6a["tau_1"])
        ax.text(i, 0.73, f"{share:.0%}\n≥ τ₁", ha="center", fontsize=8, color=INK)
    tau_sim = DIA["sim_calibrated_threshold_tradeoff"]["stage6a"]["tau_sim"]
    for y, lab, ls in ((c6a["tau_1"], "τ₁ (OOF, 5 % rule)", "-"), (RES["tau_stage6_reference"], "Stage 6 τ (cal)", "--"),
                       (tau_sim, "τ for 6/120 sim alarms", ":")):
        ax.axhline(y, color=RED if ls == "-" else MUTED, linewidth=1, linestyle=ls, label=lab)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.64))
    ax.set_xticks(range(4))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Stage 6A peak score on clean scans", fontsize=9, color=MUTED)
    ax.set_title("Fresh clean scans peak above the OOF threshold", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/stage6b_search.png", dpi=150)
    plt.close(fig)


def false_alarms():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    style(ax)
    m = RES["methods"]["stage6a"]
    x = np.arange(len(K.FAMILIES))
    for j, (bank, pitch, color, hatch) in enumerate((("optimisation", "1nm", BLUE, None), ("optimisation", "5nm", BLUE, "///"),
                                                      ("audit", "1nm", ORANGE, None), ("audit", "5nm", ORANGE, "///"))):
        sc = K.design(bank)
        alarmed = set(m[bank]["tau_1"]["alarmed"])
        counts = [sum(s["scan_id"] in alarmed for s in sc if s["family"] == f and f"{s['pixel_size_nm']:g}nm" == pitch) for f in K.FAMILIES]
        ax.bar(x + (j - 1.5) * 0.2, counts, 0.18, color=color if hatch is None else "white", edgecolor=color,
               hatch=hatch, linewidth=1, label=f"{bank} bank, {pitch}")
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", " ") for f in K.FAMILIES], fontsize=8)
    ax.set_ylabel("Stage 6A clean false alarms at τ₁ (of 10)", fontsize=9, color=MUTED)
    ax.set_ylim(0, 10)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left")
    ax.set_title("Simulated false alarms by surface family and pitch", fontsize=9, color=INK, loc="left")

    ax = axes[1]
    style(ax, "both")
    c6a = FROZEN["comparators"]["stage6a"]
    pol = B.policy(c6a["w_A"], c6a["w_C"], c6a["half_life"])
    oof = B.Bank("oof")
    preds = K.extend(oof.outputs(pol), K.load_g("oof", oof.scans))
    sc, bases, g = K.load_sim("optimisation")
    sim_peaks = np.array([p.max() for p, _ in K.extend(K.ArrayBank(sc, bases).outputs(pol), g)])
    marks = (c6a["tau_1"], c6a["tau_0"], RES["tau_stage6_reference"], DIA["sim_calibrated_threshold_tradeoff"]["stage6a"]["tau_sim"])
    taus = np.sort(np.concatenate([np.linspace(0.12, 0.56, 89), marks]))
    lat = [K.point(oof.scans, preds, t)["latency_mean"] for t in taus]
    rr = [float(np.mean(sim_peaks >= t)) for t in taus]
    ax.plot(rr, lat, color=BLUE, linewidth=2)
    ax.axvline(0.05, color=RED, linewidth=0.8)
    for t, lab in ((c6a["tau_1"], "τ₁"), (c6a["tau_0"], "τ₀"), (RES["tau_stage6_reference"], "Stage 6 τ"),
                   (DIA["sim_calibrated_threshold_tradeoff"]["stage6a"]["tau_sim"], "6/120")):
        r_, l_ = float(np.mean(sim_peaks >= t)), K.point(oof.scans, preds, t)["latency_mean"]
        ax.scatter(r_, l_, s=30, color=INK, zorder=3)
        ax.annotate(f"{lab} = {t:.3f}", (r_, l_), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xlabel("simulated clean FAR (optimisation bank)", fontsize=8, color=MUTED)
    ax.set_ylabel("OOF mean penalised latency (rows)", fontsize=9, color=MUTED)
    ax.set_title("Stage 6A: threshold trade-off (post-hoc diagnostic)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/stage6b_false_alarms.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    search()
    false_alarms()
