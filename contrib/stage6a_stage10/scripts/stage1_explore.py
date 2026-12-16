"""Exploratory analysis of the cached features on the FITTING scans only.

Writes reports/stage1_exploration.json and reports/figures/*.png. No model or
detector is fitted: all numbers are descriptive statistics.
"""

import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, features as F

warnings.filterwarnings("ignore", "All-NaN|Mean of empty", RuntimeWarning)  # all-missing columns

OUT = ROOT / "reports"
CLASSES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
TITLES = ("Clean (pseudo-onset)", "Gradual blunting", "Abrupt fracture", "Double tip", "Debris pickup")
PITCHES = (1.0, 5.0)
BLUE, ORANGE, RED = "#257de0", "#f47230", "#dc3c3d"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OFFSETS = np.arange(-300, 601)
REFERENCE = F.CONFIG["reference_rows"]
SETTLE, SPAN, MIN_ROWS = 96, 256, 32  # post window = [y0+96, y0+352)
EVOLUTION = (
    ("app_log_radius__d32", "Apparent radius\n(change, ref. units)"),
    ("grad_p95__d32", "Gradient p95\n(change)"),
    ("curv_peak__d32", "Peak curvature\n(change)"),
    ("acf_len__d32", "Correlation length\n(change)"),
    ("band_high__d32", "10-40 nm energy\n(change)"),
    ("tr_resid_p99__d32", "Trace-retrace p99\n(change)"),
    ("ghost_excess96", "Excess autocorrelation\n(ghost, 96 rows)"),
)


def load_fit():
    split = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["fit"]
    pitch_of = {d["scan_id"]: d["pixel_size_nm"]
                for d in json.loads((ROOT / "cache/features/index.json").read_text())["scans"]}
    with np.load(ROOT / "cache/labels/train_labels.npz") as z:
        where = {str(s): i for i, s in enumerate(z["scan_id"])}
        onset, klass = z["onset_line"], z["degradation_class"]
        scans = []
        for s in split:
            with np.load(ROOT / f"cache/features/train/{s}.npz") as c:
                scans.append({"id": s, "pitch": pitch_of[s], "x": c["features"],
                              "base": c["base"].astype(np.float64),
                              "onset": int(onset[where[s]]), "class": int(klass[where[s]])})
    return scans


def pseudo_onsets(scans):
    """Clean scans have no onset: align them at quantiles of the fit onsets."""
    onsets = [s["onset"] for s in scans if s["class"]]
    return [int(q) for q in np.quantile(onsets, (0.1, 0.3, 0.5, 0.7, 0.9))]


def alignments(scans, klass, pitch, clean_onsets):
    for s in scans:
        if s["class"] == klass and s["pitch"] == pitch:
            for onset in ([s["onset"]] if klass else clean_onsets):
                yield s, onset


def aligned(values, onset):
    out = np.full(OFFSETS.size, np.nan)
    t = onset + OFFSETS
    ok = (t >= 0) & (t < values.size)
    out[ok] = values[t[ok]]
    return out


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=7, length=2)


def plot_evolution(scans, clean_onsets):
    fig, axes = plt.subplots(len(EVOLUTION), 5, figsize=(13, 1.55 * len(EVOLUTION) + 1),
                             sharex=True, sharey="row", dpi=140)
    for i, (name, label) in enumerate(EVOLUTION):
        column = F.FEATURE_NAMES.index(name)
        extent = []
        for klass in range(5):
            ax = axes[i, klass]
            for pitch, color in zip(PITCHES, (BLUE, ORANGE)):
                curves = np.array([aligned(s["x"][:, column].astype(float), o)
                                   for s, o in alignments(scans, klass, pitch, clean_onsets)])
                count = np.isfinite(curves).sum(axis=0)
                low, mid, high = np.nanpercentile(curves, (25, 50, 75), axis=0)
                # show an offset only where at least 4 alignments reach it
                low, mid, high = (np.where(count >= 4, v, np.nan) for v in (low, mid, high))
                ax.fill_between(OFFSETS, low, high, color=color, alpha=0.14, linewidth=0)
                ax.plot(OFFSETS, mid, color=color, linewidth=1.3, label=f"{pitch:g} nm/px")
                extent += [low, high]
            ax.axvline(0, color=INK2, linewidth=0.8)
            style(ax)
            if i == 0:
                ax.set_title(TITLES[klass], fontsize=9, color=INK)
            if i == len(EVOLUTION) - 1:
                ax.set_xlabel("rows after onset", fontsize=8, color=INK2)
        values = np.concatenate(extent)
        values = values[np.isfinite(values)]
        lo, hi = np.percentile(values, (1, 99))
        pad = 0.08 * (hi - lo + 1e-6)
        axes[i, 0].set_ylim(lo - pad, hi + pad)
        axes[i, 0].set_ylabel(label, fontsize=8, color=INK)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Fitting scans only: median and interquartile band, aligned at onset",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT / "figures/feature_evolution.png")
    plt.close(fig)


def shifts(scans, clean_onsets):
    """Post-onset minus pre-onset median of every per-row feature and of the
    ghost excess, per alignment. Per-row features are in reference units."""
    names = F.BASE_NAMES + ("ghost_excess96",)
    ghost = F.FEATURE_NAMES.index("ghost_excess96")
    out = {}
    for klass in range(5):
        for pitch in PITCHES:
            rows = []
            for s, onset in alignments(scans, klass, pitch, clean_onsets):
                base = s["base"]
                first = base[:REFERENCE]
                reference = np.nanmedian(first, axis=0)
                floor = np.array([F.BASE_FLOORS[n] for n in F.BASE_NAMES])
                scale = np.fmax(1.4826 * np.nanmedian(np.abs(first - reference), axis=0), floor)
                pre, post = slice(REFERENCE - 1, onset), slice(onset + SETTLE, onset + SETTLE + SPAN)

                def median(values, window):
                    part = values[window]
                    return np.where(np.isfinite(part).sum(axis=0) >= MIN_ROWS,
                                    np.nanmedian(part, axis=0) if len(part) else np.nan, np.nan)

                if len(base[pre]) < MIN_ROWS or len(base[post]) < MIN_ROWS:
                    continue
                change = (median(base, post) - median(base, pre)) / scale
                g = s["x"][:, ghost].astype(float)
                rows.append(np.r_[change, median(g, post) - median(g, pre)])
            out[(klass, pitch)] = np.array(rows)
    return names, out


def summarise(names, table):
    """Median shift, and share of alignments whose |shift| exceeds the 90th
    percentile of |shift| in clean scans of the same pitch."""
    out = {}
    for pitch in PITCHES:
        clean = np.abs(table[(0, pitch)])
        threshold = np.nanpercentile(clean, 90, axis=0)
        for klass in range(5):
            values = table[(klass, pitch)]
            finite = np.isfinite(values)
            n = finite.sum(axis=0)
            above = np.where(n > 0, (np.abs(values) > threshold).sum(axis=0) / np.maximum(n, 1), np.nan)
            med = np.nanmedian(values, axis=0)
            out[f"{CLASSES[klass]}@{pitch:g}nm"] = {
                name: {"n": int(n[j]), "median_shift": None if not n[j] else round(float(med[j]), 3),
                       "share_above_clean_p90": None if not n[j] else round(float(above[j]), 3),
                       "clean_abs_p90": None if not np.isfinite(threshold[j]) else round(float(threshold[j]), 3)}
                for j, name in enumerate(names)}
    return out


def plot_shifts(names, summary):
    cmap = LinearSegmentedColormap.from_list("bgr", [BLUE, "#efefef", RED])
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), dpi=140, sharey=True)
    for ax, pitch in zip(axes, PITCHES):
        shown = [n for n in names if n != "ghost_excess96"]
        cells = [[summary[f"{c}@{pitch:g}nm"][n] for c in CLASSES] for n in shown]
        med = np.array([[np.nan if c["median_shift"] is None else c["median_shift"] for c in r] for r in cells])
        ax.imshow(np.clip(med, -4, 4), cmap=cmap, norm=TwoSlopeNorm(0, -4, 4), aspect="auto")
        for i, row in enumerate(cells):
            for j, cell in enumerate(row):
                if cell["median_shift"] is None:
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color=INK2)
                    continue
                strong = abs(cell["median_shift"]) > 2.8
                text = f"{cell['median_shift']:+.1f}  ({100 * cell['share_above_clean_p90']:.0f}%)"
                ax.text(j, i, text, ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if strong else INK)
        ax.set_xticks(range(5), ["clean", "blunting", "fracture", "double", "debris"], fontsize=8)
        ax.set_yticks(range(len(shown)), shown, fontsize=8)
        ax.set_title(f"{pitch:g} nm/px", fontsize=9, color=INK)
        ax.tick_params(length=0, colors=INK2)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("Fitting scans: median post-minus-pre shift in reference units\n"
                 "(share of scans beyond the clean 90th percentile); colour clipped at ±4",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "figures/shift_by_class.png")
    plt.close(fig)


def inventory(scans):
    """Missing values, ranges, clipping and redundancy on fitting rows >= 95."""
    out = {"rows_per_pitch": {}, "missing_rate": {}, "quantiles": {}}
    start = REFERENCE - 1
    for pitch in PITCHES:
        x = np.concatenate([s["x"][start:] for s in scans if s["pitch"] == pitch])
        base = np.concatenate([s["base"][start:] for s in scans if s["pitch"] == pitch])
        key = f"{pitch:g}nm"
        out["rows_per_pitch"][key] = len(x)
        out["missing_rate"][key] = {n: round(float(np.mean(~np.isfinite(base[:, j]))), 4)
                                    for j, n in enumerate(F.BASE_NAMES)}
        out["missing_rate"][key].update({n: round(float(np.mean(~np.isfinite(x[:, F.FEATURE_NAMES.index(n)]))), 4)
                                         for n in F.GHOST_NAMES})
        out["quantiles"][key] = {
            n: [None if not np.isfinite(v) else round(float(v), 4)
                for v in np.nanpercentile(base[:, j], (1, 50, 99))]
            for j, n in enumerate(F.BASE_NAMES)}
    x = np.concatenate([s["x"][start:] for s in scans]).astype(np.float64)
    change = [j for j, n in enumerate(F.FEATURE_NAMES) if n.split("__")[-1] in ("d8", "d32", "d96")]
    clipped = np.abs(x[:, change]) >= F.CONFIG["change_clip"]
    out["inf_values"] = int(np.isinf(x).sum())
    out["change_values_at_clip"] = round(float(clipped.sum() / np.isfinite(x[:, change]).sum()), 5)
    out["most_clipped"] = sorted(((F.FEATURE_NAMES[j], round(float(clipped[:, i].mean()), 4))
                                  for i, j in enumerate(change)), key=lambda kv: -kv[1])[:5]
    spread = np.nanstd(x, axis=0)
    out["constant_features"] = [F.FEATURE_NAMES[j] for j in np.flatnonzero(~(spread > 0))]
    # pairwise redundancy on a regular subsample, missing values set to the median
    sample = x[::16].copy()
    fill = np.nan_to_num(np.nanmedian(sample, axis=0))
    sample = np.where(np.isfinite(sample), sample, fill)
    keep = sample.std(axis=0) > 0
    r = np.abs(np.corrcoef(sample[:, keep], rowvar=False))
    names = np.array(F.FEATURE_NAMES)[keep]
    i, j = np.where(np.triu(r > 0.95, 1))
    out["pairs_with_abs_r_above_0.95"] = [[str(names[a]), str(names[b]), round(float(r[a, b]), 3)]
                                          for a, b in zip(i, j)]
    return out


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    scans = load_fit()
    clean_onsets = pseudo_onsets(scans)
    names, table = shifts(scans, clean_onsets)
    summary = summarise(names, table)
    result = {"data": "fitting split only", "n_scans": len(scans),
              "clean_pseudo_onsets": clean_onsets, "inventory": inventory(scans),
              "shift_definition": {"pre": [REFERENCE - 1, "onset"],
                                   "post": [f"onset+{SETTLE}", f"onset+{SETTLE + SPAN}"],
                                   "min_rows": MIN_ROWS},
              "shifts": summary}
    (OUT / "stage1_exploration.json").write_text(json.dumps(result, indent=1) + "\n")
    plot_evolution(scans, clean_onsets)
    plot_shifts(names, summary)
    inv = result["inventory"]
    print(json.dumps({k: inv[k] for k in ("rows_per_pitch", "missing_rate", "inf_values",
                      "change_values_at_clip", "most_clipped", "constant_features")}))
    print("redundant pairs:", len(inv["pairs_with_abs_r_above_0.95"]))
    for key, value in summary.items():
        top = sorted(((v["share_above_clean_p90"], n, v["median_shift"], v["n"])
                      for n, v in value.items() if v["n"]), reverse=True)[:5]
        print(key, " | ".join(f"{n} {s:.2f} ({m:+.2f}, n={k})" for s, n, m, k in top))


if __name__ == "__main__":
    main()
