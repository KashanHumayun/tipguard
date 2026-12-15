"""Sim-gap check: official train scans vs synthA, per-scan summary statistics.
    PYTHONPATH=. .venv/bin/python experiments/exp04_synth/simgap.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import paths
from src.preprocessing import synth
from src.preprocessing.decode_cache import labels, load_scan

paths.use_official_code()
from evaluation.baseline import apparent_log_radius  # noqa: E402

LINES = np.arange(8, 1024, 32)  # 32 sampled lines per scan


def row_detrend(z):
    x = np.linspace(-1, 1, z.shape[-1])
    c = np.polynomial.polynomial.polyfit(x, z.T, 2)
    return z - np.polynomial.polynomial.polyval(x, c)


def stats(tr, re, pitch):
    t = np.asarray(tr[LINES], dtype=np.float64); r = np.asarray(re[LINES], dtype=np.float64)
    m = row_detrend(np.minimum(t, r))
    spec = np.abs(np.fft.rfft(m, axis=1)) ** 2
    k = spec.shape[1]
    hf = spec[:, k // 4:].sum(1) / (spec[:, 1:].sum(1) + 1e-12)
    lr = np.array([apparent_log_radius(tr[y], re[y], pitch) for y in LINES])
    return dict(height_range=float(np.ptp(m)), row_std=float(np.median(m.std(1))),
                tr_absdiff=float(np.median(np.abs(t - r).mean(1))), hf_frac=float(np.median(hf)),
                frac_informative=float(np.isfinite(lr).mean()),
                app_radius_med=float(np.exp(np.nanmedian(lr))) if np.isfinite(lr).any() else np.nan)


def main():
    rows = []
    for e in labels("train"):
        tr, re = load_scan("train", e["scan_id"])
        rows.append(dict(set="train", source=e["sample_source"], cls=e["degradation_class"],
                         pitch=e["pixel_size_nm"], **stats(tr, re, e["pixel_size_nm"])))
    for m in json.loads((synth.SYNTH_DIR / "synthA" / "manifest_synthA.json").read_text()):
        with np.load(synth.SYNTH_DIR / "synthA" / m["file"]) as a:
            rows.append(dict(set="synthA", source="analytic", cls=m["degradation_class"], pitch=m["pixel_size_nm"],
                             **stats(a["height_trace"], a["height_retrace"], m["pixel_size_nm"])))
    df = pd.DataFrame(rows)
    df.to_csv(paths.RESULTS / "metrics" / "exp04_simgap_per_scan.csv", index=False)
    feats = ["height_range", "row_std", "tr_absdiff", "hf_frac", "frac_informative", "app_radius_med"]
    out = []
    for pitch in (1.0, 5.0):
        for comp, A in (("all_train", df[(df.set == "train") & (df.pitch == pitch)]),
                        ("analytic_train", df[(df.set == "train") & (df.source == "analytic") & (df.pitch == pitch)]),
                        ("nonanalytic_train", df[(df.set == "train") & (df.source != "analytic") & (df.pitch == pitch)])):
            B = df[(df.set == "synthA") & (df.pitch == pitch)]
            for f in feats:
                a, b = A[f].dropna(), B[f].dropna()
                ks = ks_2samp(a, b) if len(a) > 2 and len(b) > 2 else None
                out.append(dict(pitch=pitch, compare=comp, feature=f, n_train=len(a), n_synth=len(b),
                                train_median=float(a.median()), synth_median=float(b.median()),
                                ks_stat=None if ks is None else float(ks.statistic),
                                ks_p=None if ks is None else float(ks.pvalue)))
    tab = pd.DataFrame(out)
    tab.to_csv(paths.RESULTS / "metrics" / "exp04_simgap_ks.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    fig, axes = plt.subplots(2, len(feats), figsize=(20, 6.5))
    for i, pitch in enumerate((1.0, 5.0)):
        for j, f in enumerate(feats):
            ax = axes[i, j]
            groups = [("train analytic", df[(df.set == "train") & (df.source == "analytic") & (df.pitch == pitch)][f]),
                      ("train real/SimuScan", df[(df.set == "train") & (df.source != "analytic") & (df.pitch == pitch)][f]),
                      ("synthA", df[(df.set == "synthA") & (df.pitch == pitch)][f])]
            data = [g.dropna().to_numpy() for _, g in groups]
            log = f in ("height_range", "row_std", "app_radius_med")
            for (lab, _), d, c in zip(groups, data, ("#1f77b4", "#d62728", "#2ca02c")):
                if len(d):
                    v = np.log10(d) if log else d
                    ax.hist(v, bins=20, alpha=0.45, color=c, label=lab, density=True)
            ax.set_title(f"{f}{' (log10)' if log else ''} · {pitch:g} nm/px", fontsize=9)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Sim-gap: per-scan statistics, official train vs synthA (32 sampled lines per scan)")
    fig.tight_layout()
    fig.savefig(paths.RESULTS / "figures" / "exp04_simgap.png", dpi=130)


if __name__ == "__main__":
    main()
