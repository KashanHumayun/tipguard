"""Representative score trajectories (dev) and which evidence drives triggers.

Trajectory scans are chosen by rule, not by outcome: the first dev scan id of
every (class, pitch). Writes reports/figures/stage2_trajectories.png and
reports/stage2_diagnostics.json.
"""

import collections
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, detector as D, stage2

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TITLES = ("Clean", "Gradual blunting", "Abrupt fracture", "Double tip", "Debris pickup")


def plot(params, tau):
    scans = stage2.scan_table("dev")
    fig, axes = plt.subplots(5, 2, figsize=(11, 10), dpi=140, sharex=True, sharey=True)
    for c in range(5):
        for j, pitch in enumerate((1.0, 5.0)):
            scan = min((s for s in scans if s["class"] == c and s["pitch"] == pitch), key=lambda s: s["id"])
            p = D.run_cached(params, pitch, *stage2.cached(scan["id"]))[0]
            ax = axes[c, j]
            ax.plot(p, color=BLUE, linewidth=1.2, label="detector output p_deg")
            ax.axhline(tau, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)), label="threshold")
            if c:
                ax.axvline(scan["onset"], color=INK, linewidth=1.0, label="true onset")
            hits = np.flatnonzero(p >= tau)
            outcome = "no trigger"
            if hits.size:
                y = int(hits[0])
                ax.plot(y, p[y], "o", color=ORANGE, markersize=8, markeredgecolor="white",
                        markeredgewidth=1.5, label="first trigger", zorder=5)
                outcome = ("false alarm" if not c else "premature" if y < scan["onset"]
                           else f"+{y - scan['onset']} rows")
            elif c:
                outcome = "missed"
            ax.set_title(f"{TITLES[c]}, {pitch:g} nm/px ({scan['id'][5:]}): {outcome}",
                         fontsize=8.5, color=INK, loc="left")
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=7, length=2)
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 1023)
    for ax in axes[-1]:
        ax.set_xlabel("scan row", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("p_deg = s/(1+s)", fontsize=8, color=INK2)
    handles = {}
    for ax in axes.flat:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    fig.legend(handles.values(), handles.keys(), loc="upper right", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Development scans: causal detection score", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(ROOT / "reports/figures/stage2_trajectories.png")
    plt.close(fig)


def attribution(params, tau):
    """Families among the two that make the score, at the trigger row (or, for
    clean scans without a trigger, at the row of the highest score)."""
    out = {}
    for split in stage2.ALLOWED:
        counts = collections.defaultdict(collections.Counter)
        totals = collections.Counter()
        for scan in stage2.scan_table(split):
            base, matrix = stage2.cached(scan["id"])
            core = D.StatisticalCore(params, scan["pitch"])
            scores, evidence = [], []
            for b, f in zip(base, matrix):
                scores.append(core.step(D.channel_values(b, f))[0])
                evidence.append(core.evidence)
            p = np.array(scores) / (1 + np.array(scores))
            hits = np.flatnonzero(p >= tau)
            if not scan["class"]:
                kind = "false_alarm" if hits.size else "clean_peak"
                row = int(hits[0]) if hits.size else int(np.argmax(p))
            elif hits.size:
                row = int(hits[0])
                kind = "premature" if row < scan["onset"] else "valid"
            else:
                continue
            family = {}
            for f in D.FAMILIES:
                values = [evidence[row][i] for i, c in enumerate(D.CHANNELS)
                          if c[2] == f and np.isfinite(evidence[row][i])]
                if values:
                    family[f] = np.mean(values)
            totals[kind] += 1
            counts[kind].update(sorted(family, key=family.get)[-params["top_families"]:])
        out[split] = {kind: {"scans": totals[kind], "family_in_top_two": dict(counts[kind])}
                      for kind in totals}
    return out


def head_start(params, tau):
    """For valid triggers: share of the threshold score already present at the
    onset row. A large share means the trigger owes much to pre-onset drift."""
    out = {}
    for method in D.CONFIGS:
        p_method = D.load_params(ROOT / f"configs/detector_{method}.json")
        level = p_method["tau"] / (1 - p_method["tau"])
        out[method] = {}
        for split in stage2.ALLOWED:
            shares = []
            for scan in stage2.scan_table(split):
                if not scan["class"]:
                    continue
                p = D.run_cached(p_method, scan["pitch"], *stage2.cached(scan["id"]))[0]
                hits = np.flatnonzero(p >= p_method["tau"])
                if hits.size and hits[0] >= scan["onset"]:
                    shares.append(p[scan["onset"]] / (1 - p[scan["onset"]]) / level)
            shares = np.array(shares)
            out[method][split] = {"valid_triggers": len(shares),
                                  "at_least_half_threshold_at_onset": int((shares >= 0.5).sum()),
                                  "median_share_at_onset": float(np.median(shares))}
    return out


def step_response():
    """Noise-free: rows from a sustained shift to the alarm. The shift is given in
    pooled clean spreads and applied to the named channels after the reference."""
    cases = {"radius only": ("app_log_radius",), "rough + band_high": ("rough", "band_high")}
    out = {}
    for method in D.CONFIGS:
        params = D.load_params(ROOT / f"configs/detector_{method}.json")
        for key, stats in params["pitch"].items():
            for case, channels in cases.items():
                for size in (2, 5, 10, 30):
                    core = D.StatisticalCore(params, float(key))
                    rest = np.zeros(len(D.NAMES))
                    rest[D.NAMES.index("ghost_excess96")] = stats["ghost_center"]
                    moved = rest.copy()
                    for name in channels:
                        moved[D.NAMES.index(name)] = size * stats["spread"][name]
                    rows = None
                    for t in range(1024):
                        score = core.step(moved if t >= 96 else rest)[0]
                        if score / (1 + score) >= params["tau"]:
                            rows = t - 96 + 1
                            break
                    out.setdefault(f"{method} {key}nm, {case}", {})[f"{size} spreads"] = rows
    return out


def main():
    params = D.load_params()
    plot(params, params["tau"])
    result = {"selected": params["name"], "trigger_attribution": attribution(params, params["tau"]),
              "head_start": head_start(params, params["tau"]),
              "rows_to_alarm_after_noise_free_shift": step_response()}
    (ROOT / "reports/stage2_diagnostics.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
