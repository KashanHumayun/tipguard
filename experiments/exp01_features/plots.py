"""Figures for exp01 (TRAIN only). Examples are chosen as the scan whose per-scan AUROC is closest to
its class x pitch median (typical cases, not cherry-picked)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CLASS_NAMES, load_all, paths
from src.preprocessing.decode_cache import load_scan

FIG = paths.RESULTS / "figures"; MET = paths.RESULTS / "metrics"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
entries, feats, names = load_all()
E = {e["scan_id"]: e for e in entries}
zf = np.load(paths.DATA_PROCESSED / "features" / "exp01_z.npz")
tj = np.load(paths.DATA_PROCESSED / "features" / "exp01_cv_trajectories.npz")
ps = pd.read_csv(MET / "exp01_separability_per_scan.csv")
cv = pd.read_csv(MET / "exp01_cusum_cv_per_scan.csv").rename(columns={"Unnamed: 0": "variant"})
SHOW = ("hf_frac_nm", "slope_q99", "grad_energy", "ac_lag1")


def smooth(x, w=15):  # display only (centered); detector never uses this
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def typical(cls, pitch, feat="hf_frac_nm"):
    g = ps[(ps.cls == cls) & (ps.pitch == pitch) & (ps.feature == feat)].copy()
    g["d"] = (g.auroc_early - g.auroc_early.median()).abs()
    return g.sort_values("d").scan_id.iloc[0]


# 1. feature trajectories
fig, axes = plt.subplots(4, 2, figsize=(10, 9), sharex=True)
for i, c in enumerate(range(1, 5)):
    for k, p in enumerate((1.0, 5.0)):
        sid = typical(c, p); e = E[sid]; ax = axes[i, k]
        z = zf[f"static__{sid}"]
        for n in SHOW:
            ax.plot(smooth(z[:, names.index(n)]), lw=1, label=n)
        ax.axvspan(0, 103, color="0.92", lw=0); ax.axvline(e["onset_line"], color="k", ls="--", lw=1)
        ax.set_ylim(-5.5, 5.5); ax.set_title(f"{CLASS_NAMES[c]}, {p:g} nm/px — {sid} ({e['sample_category']})", fontsize=8)
        if k == 0: ax.set_ylabel("robust z vs lines 0–102")
axes[0, 0].legend(fontsize=7, ncol=2, loc="lower left"); axes[-1, 0].set_xlabel("scan line y"); axes[-1, 1].set_xlabel("scan line y")
fig.suptitle("Self-referenced feature trajectories (15-line display smoothing; grey = reference lines 0–102; dashed = true onset)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "exp01_feature_trajectories.png"); plt.close(fig)

# 2. AUROC heatmap
agg = pd.read_csv(MET / "exp01_separability_by_class_pitch.csv")
tab = agg.pivot_table(index="feature", columns=["cls", "pitch"], values="median_auroc_early")
tab = tab.loc[(tab - 0.5).abs().mean(1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(tab.values, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(tab.shape[1]), [f"{CLASS_NAMES[c]}\n{p:g} nm/px" for c, p in tab.columns], fontsize=7)
ax.set_yticks(range(tab.shape[0]), tab.index)
for (i, j), v in np.ndenumerate(tab.values):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="w" if abs(v - .5) > .3 else "k")
fig.colorbar(im, label="median per-scan AUROC (post vs pre onset)")
ax.set_title("Within-scan separability, first 100 post-onset lines (train, n=15 scans per cell)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "exp01_auroc_heatmap.png"); plt.close(fig)

# 3. clean vs degraded z distributions
fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharey="row")
for k, p in enumerate((1.0, 5.0)):
    for j, n in enumerate(SHOW):
        ax = axes[k, j]; col = names.index(n); bins = np.linspace(-5, 5, 41)
        clean = np.concatenate([zf[f"static__{e['scan_id']}"][103:, col] for e in entries if e["degradation_class"] == 0 and e["pixel_size_nm"] == p])
        ax.hist(clean, bins, density=True, histtype="step", color="k", lw=1.2, label="clean (y≥103)")
        for c in range(1, 5):
            post = np.concatenate([zf[f"static__{e['scan_id']}"][e["onset_line"]:e["onset_line"] + 100, col]
                                   for e in entries if e["degradation_class"] == c and e["pixel_size_nm"] == p])
            ax.hist(post, bins, density=True, histtype="step", lw=1, label=CLASS_NAMES[c])
        ax.set_title(f"{n}, {p:g} nm/px", fontsize=8); ax.set_xlabel("robust z")
axes[0, 0].legend(fontsize=7); axes[0, 0].set_ylabel("density"); axes[1, 0].set_ylabel("density")
fig.suptitle("Clean lines vs first 100 post-onset lines (static reference, z clipped at ±5)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "exp01_z_distributions.png"); plt.close(fig)

# 4. CUSUM vs baseline trajectories (typical degraded examples) + 5. worst clean scans
def panel(ax, sid, title):
    e = E[sid]
    for v, col in (("static_step", "C0"), ("official_baseline", "C3")):
        ax.plot(tj[f"{v}__{sid}"], color=col, lw=1, label=v)
        r = cv[(cv.variant == v) & (cv.scan_id == sid)].iloc[0]
        if r.trig >= 0: ax.axvline(r.trig, color=col, ls=":", lw=1.2)
    if e["onset_line"] >= 0: ax.axvline(e["onset_line"], color="k", ls="--", lw=1)
    ax.set_ylim(-0.02, 1.02); ax.set_title(title, fontsize=8)

fig, axes = plt.subplots(3, 4, figsize=(13, 7.5), sharex=True)
for i, c in enumerate(range(1, 5)):
    for k, p in enumerate((1.0, 5.0)):
        sid = typical(c, p); panel(axes[k, i], sid, f"{CLASS_NAMES[c]}, {p:g} nm/px ({E[sid]['sample_category']})")
clean_peaks = sorted(((tj[f"static_step__{e['scan_id']}"].max(), e["scan_id"]) for e in entries if e["degradation_class"] == 0), reverse=True)
for j, (_, sid) in enumerate(clean_peaks[:4]):
    panel(axes[2, j], sid, f"CLEAN worst #{j+1}: {E[sid]['sample_category']}, {E[sid]['pixel_size_nm']:g} nm/px")
axes[0, 0].legend(fontsize=7); [a.set_xlabel("scan line y") for a in axes[-1]]; [axes[r, 0].set_ylabel("p_deg") for r in range(3)]
fig.suptitle("p_deg: self-referenced CUSUM (blue) vs official baseline (red); dashed = true onset, dotted = trigger at fold τ. Bottom row: clean scans with highest CUSUM peaks", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "exp01_cusum_vs_baseline.png"); plt.close(fig)

# 6. why: the worst clean scan's images (raw trace) — scene content appearing after the reference period
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, (_, sid) in zip(axes, clean_peaks[:4]):
    t, _ = load_scan("train", sid); img = np.asarray(t)
    img = img - np.median(img, axis=1, keepdims=True)
    ax.imshow(img, cmap="afmhot", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
    ax.axhline(103, color="c", lw=1); ax.set_title(f"{sid} ({E[sid]['sample_category']}, {E[sid]['pixel_size_nm']:g} nm/px)", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Clean scans that set τ for the CUSUM: scene content changes after the reference period (cyan line = y=103). Row-median levelled, display only.", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "exp01_worst_clean_scans.png"); plt.close(fig)

# double-tip 'valid' triggers: chance or signal?
d = cv[(cv.variant == "static_step") & (cv.cls == 3)]
print("double-tip static_step outcomes:", d.outcome.value_counts().to_dict(), "valid latencies:", sorted(d[d.outcome == "valid"].latency.astype(int).tolist()))
print("worst clean:", [(round(float(a), 3), s, E[s]["sample_category"], E[s]["pixel_size_nm"]) for a, s in clean_peaks[:5]])
print("figures written")
