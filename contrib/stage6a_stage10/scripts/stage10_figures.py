"""Stage 10 diagnostic figures from reports/stage10_results.json (official env)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures"
R = json.loads((ROOT / "reports/stage10_results.json").read_text())
NAMES = ["clean", "blunting", "fracture", "double tip", "debris"]
ARMS = [("existing", "Existing", "#257de0"), ("retrospective", "Retrospective change point", "#f47230"),
        ("retrospective_physics", "+ physics descriptors", "#00b894")]
SETS = [("audit", "Synthetic audit"), ("official_fit", "Official fit (secondary)"), ("official_dev", "Official dev (secondary)")]
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0f4a96"])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "text.color": "#191919",
                     "axes.edgecolor": "#bbbbbb", "grid.color": "#e8e8e8", "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG / f"stage10_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def per_class():
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True, sharey=True)
    x = np.arange(5)
    for ax, (key, title) in zip(axes, SETS):
        for i, (arm, label, color) in enumerate(ARMS):
            v = R[key]["arms"][arm]
            ax.bar(x + (i - 1) * 0.27, v["f1_by_class"], 0.25, color=color, label=f"{label}")
        macro = "   ".join(f"{lab}: {R[key]['arms'][a]['macro_f1']:.3f}" for a, lab, _ in ARMS)
        ax.set_title(f"{title}, n={R[key]['n']}\nmacro-F1  {macro}", loc="left", fontsize=9)
        ax.set_ylabel("F1")
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.32))
    axes[-1].set_xticks(x, NAMES)
    fig.tight_layout()
    save(fig, "per_class_f1")


def confusion():
    fig, axes = plt.subplots(3, 2, figsize=(8, 11.5), layout="constrained")
    for row, (key, title) in zip(axes, SETS):
        for ax, (arm, label) in zip(row, (("existing", "Existing"), ("retrospective_physics", "Retrospective + physics"))):
            cm = np.array(R[key]["arms"][arm]["confusion"])
            frac = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(frac, cmap=BLUES, vmin=0, vmax=1)
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if frac[i, j] > 0.55 else "#191919")
            ax.set_xticks(range(5), NAMES, rotation=40, ha="right")
            ax.set_yticks(range(5), NAMES)
            ax.set_title(f"{title}\n{label}", fontsize=9)
            ax.set_xlabel("predicted")
        row[0].set_ylabel("true")
    save(fig, "confusion")


def change_point():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, SETS):
        for label, name, color in (("first_alarm", "First alarm", "#257de0"), ("chosen", "Retrospective estimate", "#f47230")):
            e = np.sort(np.abs(R[key]["change_point"][label]["errors"]))
            ax.step(np.maximum(e, 0.8), np.arange(1, len(e) + 1) / len(e), where="post", color=color, lw=2, label=name)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 1024)
        ax.set_ylim(0, 1)
        ax.set_title(f"{title}, detected n={R[key]['n_degraded_detected']}", fontsize=9)
        ax.set_xlabel("|estimate − onset| (rows; 0 drawn at 0.8)")
        ax.grid(True)
    axes[0].set_ylabel("fraction of detected scans")
    axes[0].legend()
    save(fig, "change_point_error")


def macro():
    arms = ARMS + [("portable_descriptors_only", "Portable (descriptors only)", "#f2a600"),
                   ("diag_physics_at_first_alarm", "Physics at first alarm", "#ee7fac")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True, sharex=True, layout="constrained")
    y = np.arange(len(arms))[::-1]
    for ax, (key, title) in zip(axes, SETS):
        for yy, (arm, _, _) in zip(y, arms):
            v = R[key]["arms"][arm]
            ax.plot(v["ci95"], [yy, yy], color="#257de0", lw=2)
            ax.plot(v["macro_f1"], yy, "o", color="#257de0", ms=8, mec="white")
            ax.annotate(f"{v['macro_f1']:.3f}", (v["macro_f1"], yy), (0, 6), textcoords="offset points", ha="center")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("macro-F1 (95 % bootstrap interval)")
        ax.xaxis.grid(True)
    axes[0].set_yticks(y, [a[1] for a in arms])
    axes[0].set_ylim(-0.6, len(arms) - 0.3)
    save(fig, "macro_f1")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    per_class()
    confusion()
    change_point()
    macro()
