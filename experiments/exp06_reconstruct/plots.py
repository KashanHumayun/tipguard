"""EXP06 figures. Run: PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/plots.py"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import paths
from src.preprocessing.decode_cache import labels

FIG = paths.RESULTS / "figures"
ENTS = {e["scan_id"]: e for e in labels("train")}
T = np.load(paths.DATA_PROCESSED / "exp06" / "radius_truth_train.npz")
E5 = np.load(paths.DATA_PROCESSED / "exp06" / "e5_radius_cv.npz")
df = pd.read_csv(paths.RESULTS / "metrics" / "exp06_radius_per_scan.csv")


def base_r(s):
    return np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{s}.npz")["tip_radius_per_line"]


# 1. example trajectories: per class x pitch, the median-E5-RMSE scan
e5 = df[df.estimator == "E5_learned_offline"].set_index("scan_id")
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
for i, c in enumerate((1, 2)):
    for j, p in enumerate((1.0, 5.0)):
        sub = e5[(e5.cls == c) & (e5.pitch == p)].sort_values("rmse")
        s = sub.index[len(sub) // 2]
        ax = axes[i, j]
        cert = np.load(paths.DATA_PROCESSED / "exp03" / "bounds_train" / f"{s}.npz")["cert"]
        ax.plot(cert, ".", ms=1.5, color="0.75", label="per-line certificate (upper bound)")
        ax.plot(T[s], "k", lw=2, label="true $R_{eff}$")
        ax.plot(base_r(s), color="#e8590c", lw=1.3, label="official baseline")
        ax.plot(E5[s], color="#1971c2", lw=1.6, label="E5 offline (ours)")
        ax.axvline(ENTS[s]["onset_line"], color="r", ls="--", lw=0.8)
        ax.set_ylim(0, 60)
        ax.set_title(f"{['blunting','fracture'][i]}, {p:g} nm/px · {s} ({ENTS[s]['sample_category']}) · "
                     f"RMSE E5 {sub.loc[s,'rmse']:.1f} / base {df[(df.scan_id==s)&(df.estimator=='E1_official_baseline')].rmse.iloc[0]:.1f} nm",
                     fontsize=8.5)
        ax.set_ylabel("tip radius (nm)")
axes[1, 0].set_xlabel("scan line y"); axes[1, 1].set_xlabel("scan line y")
axes[0, 0].legend(fontsize=7, loc="upper left")
fig.suptitle("Tip-radius reconstruction on train (held-out folds; median-error scan per cell; red dashed = true onset)")
fig.tight_layout(); fig.savefig(FIG / "exp06_radius_examples.png", dpi=140); plt.close(fig)

# 2. RMSE comparison bars
order = [("E0_do_nothing", "-", "do nothing"), ("E1_official_baseline", "c", "official baseline"),
         ("E3_bound_calibrated", "c", "bound, trigger+pred. class (c)"), ("E5_learned_offline", "d", "E5 offline (d)"),
         ("E2_prior_curve", "a", "prior curve, oracle (a)"), ("E4_bound_shrunk", "a", "bound+prior, oracle (a)")]
fig, ax = plt.subplots(figsize=(9, 3.6))
for k, (est, sc, lab) in enumerate(order):
    v = df[(df.estimator == est) & (df.scenario == sc)].rmse
    ax.boxplot(v, positions=[k], widths=0.5, showfliers=False)
    ax.plot(np.full(v.size, k) + np.random.default_rng(k).uniform(-0.15, 0.15, v.size), v, ".", ms=3, alpha=0.5)
    ax.text(k, -3.5, f"{v.mean():.1f}", ha="center", fontsize=8)
ax.set_xticks(range(len(order))); ax.set_xticklabels([o[2] for o in order], fontsize=8, rotation=12)
ax.set_ylabel("radius RMSE (nm), y ≥ y0"); ax.set_ylim(-5, 45)
ax.set_title("Radius RMSE, train classes 1–2 (n = 60), 5-fold CV; numbers = mean")
fig.tight_layout(); fig.savefig(FIG / "exp06_radius_rmse.png", dpi=140); plt.close(fig)
print("ok")
