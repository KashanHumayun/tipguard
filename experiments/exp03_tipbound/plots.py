"""EXP03 figures (train CV, held-out predictions; tau = per-fold harness tau)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ENTRIES, load_bounds, paths
from src.preprocessing.decode_cache import load_scan

LB = paths.RESULTS / "metrics" / "leaderboard"
FIG = paths.RESULTS / "figures"
OUT = paths.DATA_PROCESSED / "exp03"
M = {"baseline": "official_baseline", "D2c bound-CUSUM": "exp03_D2c_combined_cusum", "D3 HGB-LLR-CUSUM": "exp03_D3_hgb_k2"}
COL = {"baseline": "#7f7f7f", "D2c bound-CUSUM": "#1f77b4", "D3 HGB-LLR-CUSUM": "#d62728"}
df = {k: pd.read_csv(LB / f"{v}_per_scan.csv").set_index("scan_id") for k, v in M.items()}
P = {k: (dict(np.load(OUT / f"pdeg_{v}.npz")) if k != "baseline" else None) for k, v in M.items()}
ent = {e["scan_id"]: e for e in ENTRIES}
CN = {0: "clean", 1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}


def p_of(k, sid):
    if k == "baseline":
        return np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz")["p_deg"]
    return P[k][sid]


# 1. trajectories: one example per class x pitch (first scan in manifest order)
fig, axes = plt.subplots(2, 5, figsize=(20, 6.5), sharex=True)
for i, pitch in enumerate((1.0, 5.0)):
    for c in range(5):
        ax = axes[i, c]
        sid = next(e["scan_id"] for e in ENTRIES if e["degradation_class"] == c and e["pixel_size_nm"] == pitch)
        for k in M:
            p = p_of(k, sid); tau = df[k].loc[sid, "tau"]
            ax.plot(p / tau, color=COL[k], lw=1.1, label=k)
            trig = int(df[k].loc[sid, "trig"])
            if trig >= 0:
                ax.plot(trig, 1.0, "v", color=COL[k], ms=7)
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        if c > 0:
            ax.axvline(ent[sid]["onset_line"], color="g", lw=1.2, ls="--")
        ax.axvline(103, color="0.6", lw=0.6)
        ax.set_ylim(0, 1.6); ax.set_title(f"{CN[c]} · {pitch:g} nm/px · {sid}", fontsize=9)
        if c == 0:
            ax.set_ylabel("p_deg / τ_fold  (alarm at 1)")
        if i == 1:
            ax.set_xlabel("scan line y")
axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("Held-out (5-fold CV) detection statistics vs official baseline; green dashed = true onset; ▼ = alarm; grey = end of clean reference (y=103)")
fig.tight_layout(); fig.savefig(FIG / "exp03_trajectories_vs_baseline.png", dpi=130); plt.close(fig)

# 2. latency CDF over degraded scans (misses/premature at their penalty)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, sub in zip(axes, ("all", 1.0, 5.0)):
    for k in M:
        d = df[k][df[k].cls > 0]
        if sub != "all":
            d = d[d.pitch == sub]
        x = np.sort(d.latency.values); ax.step(x, np.arange(1, x.size + 1) / x.size, where="post", color=COL[k],
                                               label=f"{k} (mean {d.latency.mean():.0f}, med {d.latency.median():.0f})")
    ax.set_xlabel("latency (lines; missed/premature = N_y − y0)"); ax.set_ylabel("fraction of degraded scans")
    ax.set_title("all degraded scans" if sub == "all" else f"{sub:g} nm/px"); ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("Latency CDF, train 5-fold CV, identical folds and τ protocol")
fig.tight_layout(); fig.savefig(FIG / "exp03_latency_cdf.png", dpi=140); plt.close(fig)

# 3. clean scans that set tau for D3 (highest peaks relative to fold tau)
k = "D3 HGB-LLR-CUSUM"
cl = df[k][df[k].cls == 0].copy(); cl["rel"] = cl.peak / cl.tau
top = cl.sort_values("rel", ascending=False).head(4)
fig, axes = plt.subplots(2, 4, figsize=(18, 8), gridspec_kw={"height_ratios": [3, 1]})
for j, (sid, r) in enumerate(top.iterrows()):
    tr, re = load_scan("train", sid); img = np.minimum(tr, re).astype(float); img -= np.median(img, 1, keepdims=True)
    lo, hi = np.percentile(img, [1, 99]); axes[0, j].imshow(img, cmap="afmhot", vmin=lo, vmax=hi, aspect="auto")
    axes[0, j].axhline(103, color="c", lw=1); axes[0, j].set_title(f"{sid} · {r.category} · {r.pitch:g} nm/px\npeak/τ = {r.rel:.2f}", fontsize=9)
    axes[0, j].set_xticks([])
    axes[1, j].plot(p_of(k, sid) / r.tau, color=COL[k]); axes[1, j].axhline(1, color="k", ls=":")
    b = load_bounds(sid)["combined"]; ax2 = axes[1, j].twinx(); ax2.plot(b, ".", ms=1, color="#1f77b4", alpha=0.4); ax2.set_yscale("log")
    ax2.set_ylabel("combined bound (nm)", fontsize=7); axes[1, j].set_xlabel("line")
fig.suptitle("D3: clean train scans with the highest held-out peak relative to fold τ (these set the operating point)")
fig.tight_layout(); fig.savefig(FIG / "exp03_clean_scans_setting_tau.png", dpi=120); plt.close(fig)
print("figures written")
