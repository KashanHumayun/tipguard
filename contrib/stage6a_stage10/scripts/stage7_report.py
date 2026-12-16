"""Stage 7 analysis: tables, paired bootstrap, exact-onset counts, latency-vs-FAR plots.
Reads runs/stage7/validation + reports/stage7_raw.json. Reporting only; nothing is selected or tuned.
Writes reports/stage7_results.json, reports/stage7_comparison.md, reports/figures/stage7_*.png
"""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from spm import ROOT, UPSTREAM

raw = json.loads((ROOT / "reports/stage7_raw.json").read_text())
fz = json.loads((ROOT / "configs/stage7_frozen.json").read_text())
labels = json.loads((UPSTREAM / "data/release/val/manifest_val.json").read_text())
LAB = fz["labels"]; TAU = raw["tau"]; N = 1024
CLS = ["clean", "gradual blunting", "abrupt fracture", "double tip", "debris pickup"]
ORDER = ["baseline", "cusum", "gbdt_A", "gbdt_B", "bayes_B", "changeonly", "policy", "geometric_6A", "null"]
P = {n: {e["scan_id"]: np.load(ROOT / f"runs/stage7/validation/{n}/{e['scan_id']}.npz")["p_deg"] for e in labels} for n in ORDER}

def first(p, tau):
    i = np.flatnonzero(p >= tau); return int(i[0]) if i.size else -1

def scan_stats(name, tau):
    rows = []
    for e in labels:
        c, y0 = e["degradation_class"], e["onset_line"]; p = P[name][e["scan_id"]]
        t = first(p, tau)
        if c == 0:
            rows.append(dict(id=e["scan_id"], cls=0, alarm=t >= 0, peak=float(p.max()))); continue
        if t < 0: o, lat = "missed", N - y0
        elif t < y0: o, lat = "premature", N - y0
        else: o, lat = "valid", t - y0
        rows.append(dict(id=e["scan_id"], cls=c, onset=y0, t=t, outcome=o, lat=lat, exact=(t == y0), pitch=e["pixel_size_nm"]))
    return rows

def wilson(k, n, z=1.96):
    ph = k / n; d = 1 + z * z / n; m = (ph + z * z / (2 * n)) / d; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [max(0, m - h), min(1, m + h)]

S, R = {}, {}
for n in ORDER:
    rows = scan_stats(n, TAU[n]); S[n] = rows
    deg = [r for r in rows if r["cls"]]; cl = [r for r in rows if not r["cls"]]
    lat = np.array([r["lat"] for r in deg], float)
    rep = raw["results"][n]; o = rep["trigger_outcomes_degraded"]
    mine = {k: sum(r["outcome"] == k for r in deg) for k in ("valid", "premature", "missed")}
    assert mine == {k: o[k] for k in mine}, (n, mine, o)
    assert abs(lat.mean() - rep["latency_lines"]["mean"]) < 1e-6 and abs(np.median(lat) - rep["latency_lines"]["median"]) < 1e-6, n
    fa = sum(r["alarm"] for r in cl); assert abs(fa / len(cl) - rep["false_alarm_rate_clean"]) < 1e-9
    byc = {}
    for c in range(1, 5):
        d = [r for r in deg if r["cls"] == c]; l = np.array([r["lat"] for r in d], float)
        byc[c] = dict(n=len(d), mean=float(l.mean()), median=float(np.median(l)),
                      valid=sum(r["outcome"] == "valid" for r in d), premature=sum(r["outcome"] == "premature" for r in d),
                      missed=sum(r["outcome"] == "missed" for r in d), exact=sum(r["exact"] for r in d))
    pit = {}
    for pz in (1.0, 5.0):
        d = [r for r in deg if r["pitch"] == pz]; l = np.array([r["lat"] for r in d], float)
        c = [e for e in labels if e["degradation_class"] == 0 and e["pixel_size_nm"] == pz]
        pit[str(pz)] = dict(n=len(d), mean=float(l.mean()), valid=sum(r["outcome"] == "valid" for r in d),
                            premature=sum(r["outcome"] == "premature" for r in d), missed=sum(r["outcome"] == "missed" for r in d),
                            clean_fa=sum(r["alarm"] for r in cl if r["id"] in {x["scan_id"] for x in c}), n_clean=len(c))
    R[n] = dict(label=LAB.get(n, n), tau=TAU[n], far=fa / len(cl), far_k=fa, far_n=len(cl), far_ci=wilson(fa, len(cl)),
                meets_far_target=rep["meets_far_target"], mean=float(lat.mean()), median=float(np.median(lat)),
                valid=mine["valid"], premature=mine["premature"], missed=mine["missed"],
                exact=sum(r["exact"] for r in deg), macro_f1=rep["macro_f1"], f1_by_class=rep["f1_by_class"],
                confusion=rep["confusion_true_by_predicted"], by_class=byc, by_pitch=pit,
                false_alarm_scans=[r["id"] for r in cl if r["alarm"]], runtime=raw["runtime"][n])
base = np.array([r["lat"] for r in S["baseline"] if r["cls"]], float)
rng = np.random.default_rng(20261214)
idx = rng.integers(0, base.size, (10000, base.size))
for n in ORDER:
    l = np.array([r["lat"] for r in S[n] if r["cls"]], float)
    R[n]["pct_improvement_mean_vs_baseline"] = float(100 * (base.mean() - l.mean()) / base.mean())
    R[n]["pct_improvement_median_vs_baseline"] = float(100 * (np.median(base) - np.median(l)) / np.median(base))
    diff = (l[idx] - base[idx]).mean(1)
    R[n]["paired_diff_vs_baseline"] = dict(mean=float((l - base).mean()), ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                                           faster=int((l < base).sum()), equal=int((l == base).sum()), slower=int((l > base).sum()))
lp = np.array([r["lat"] for r in S["policy"] if r["cls"]], float); lg = np.array([r["lat"] for r in S["geometric_6A"] if r["cls"]], float)
dd = (lg[idx] - lp[idx]).mean(1)
R["_6A_minus_5B"] = dict(mean=float((lg - lp).mean()), ci95=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                         faster=int((lg < lp).sum()), slower=int((lg > lp).sum()))
K.dump(ROOT / "reports/stage7_results.json", R)

# ---- tables
M = ["# Stage 7 comparison: official validation (50 scans: 40 degraded, 10 clean), frozen Stage 6 thresholds", "",
     "| Detector | τ | FAR (k/10) [Wilson 95 %] | Mean lat. | Median lat. | Δ mean vs baseline | Δ median vs baseline | valid / premature / missed | exact onset | macro-F1 |", "|---|---|---|---|---|---|---|---|---|---|"]
for n in ORDER:
    r = R[n]
    M.append(f"| {r['label']} | {r['tau']:.4g} | {r['far']*100:.0f} % ({r['far_k']}/{r['far_n']}) [{r['far_ci'][0]*100:.0f}, {r['far_ci'][1]*100:.0f}] | {r['mean']:.1f} | {r['median']:.1f} | "
             f"{r['pct_improvement_mean_vs_baseline']:+.1f} % | {r['pct_improvement_median_vs_baseline']:+.1f} % | {r['valid']} / {r['premature']} / {r['missed']} | {r['exact']} | {r['macro_f1']:.3f} |")
M += ["", "Δ = percentage latency reduction relative to the official baseline (positive = faster). FAR meets the 5 % target only at 0/10.", "",
      "## Paired latency vs baseline (40 degraded scans; scan-level bootstrap, 10,000 resamples; negative = faster)", "",
      "| Detector | mean diff [95 %] | faster / equal / slower |", "|---|---|---|"]
for n in ORDER[1:]:
    d = R[n]["paired_diff_vs_baseline"]; M.append(f"| {R[n]['label']} | {d['mean']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] | {d['faster']} / {d['equal']} / {d['slower']} |")
d = R["_6A_minus_5B"]; M.append(f"| 6A minus 5B | {d['mean']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] | {d['faster']} faster / {d['slower']} slower |")
M += ["", "## Per class: mean / median penalised latency (valid / premature / missed; exact onset)", "",
      "| Detector | " + " | ".join(CLS[1:]) + " |", "|---|---|---|---|---|"]
for n in ORDER:
    M.append(f"| {R[n]['label']} | " + " | ".join(f"{R[n]['by_class'][c]['mean']:.0f} / {R[n]['by_class'][c]['median']:.0f} ({R[n]['by_class'][c]['valid']}/{R[n]['by_class'][c]['premature']}/{R[n]['by_class'][c]['missed']}; {R[n]['by_class'][c]['exact']})" for c in range(1, 5)) + " |")
M += ["", "## F1 by class (" + ", ".join(CLS) + ")", "", "| Detector | " + " | ".join(CLS) + " |", "|---|---|---|---|---|---|"]
for n in ORDER:
    M.append(f"| {R[n]['label']} | " + " | ".join(f"{v:.2f}" for v in R[n]["f1_by_class"]) + " |")
M += ["", "## Per pitch: mean latency (valid/premature/missed); clean false alarms", "", "| Detector | 1 nm/px | 5 nm/px |", "|---|---|---|"]
for n in ORDER:
    c = lambda z: f"{R[n]['by_pitch'][z]['mean']:.0f} ({R[n]['by_pitch'][z]['valid']}/{R[n]['by_pitch'][z]['premature']}/{R[n]['by_pitch'][z]['missed']}); FA {R[n]['by_pitch'][z]['clean_fa']}/{R[n]['by_pitch'][z]['n_clean']}"
    M.append(f"| {R[n]['label']} | {c('1.0')} | {c('5.0')} |")
M += ["", "## Clean scans that alarmed", ""] + [f"- {R[n]['label']}: {', '.join(R[n]['false_alarm_scans']) or 'none'}" for n in ORDER]
M += ["", "## Confusion matrices (rows true, columns predicted; clean, blunting, fracture, double tip, debris)", ""] + [f"- {R[n]['label']}: {R[n]['confusion']}" for n in ORDER]
M += ["", "## Runtime (4 workers)", "", "| Detector | wall s | s / scan |", "|---|---|---|"] + [f"| {R[n]['label']} | {R[n]['runtime']['wall_s_4_workers']:.0f} | {R[n]['runtime']['s_per_scan']:.1f} |" for n in ORDER]
(ROOT / "reports/stage7_comparison.md").write_text("\n".join(M) + "\n")

# ---- figures (static, light surface; highlighted entities use the first three validated categorical slots)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"geometric_6A": "#257de0", "policy": "#f47230", "changeonly": "#00b894", "baseline": "#191919"}
MK = {"geometric_6A": "o", "policy": "s", "changeonly": "^", "baseline": "D"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": SUB, "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB})
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
a = ax[0]
off = {"baseline": (-8, 10), "cusum": (8, 2), "gbdt_A": (8, 2), "gbdt_B": (8, -4), "bayes_B": (8, 4), "changeonly": (8, -12), "policy": (8, -4), "geometric_6A": (8, 4), "null": (8, -4)}
jit = {"baseline": 0.0, "cusum": 0.0, "gbdt_A": 0.0, "gbdt_B": 0.0, "bayes_B": 0.0, "changeonly": 0.0, "policy": 0.0, "geometric_6A": 0.0, "null": 0.0}
for n in ORDER:
    r = R[n]; c = COL.get(n, "#b0b0b0")
    a.scatter(r["far"] * 100, r["mean"], s=70, color=c, marker=MK.get(n, "o"), edgecolor="white", linewidth=1.5, zorder=3)
    a.annotate(r["label"], (r["far"] * 100, r["mean"]), xytext=off[n], textcoords="offset points", fontsize=9, color=INK, ha=("right" if n == "baseline" else "left"))
a.axvline(5, color=SUB, lw=1, ls=(0, (4, 3))); a.text(5.3, a.get_ylim()[0] + 4, "5 % target", color=SUB, fontsize=8, va="bottom")
a.set_xlabel("False-alarm rate on 10 clean validation scans (%)"); a.set_ylabel("Mean penalised latency, 40 degraded scans (lines)")
a.set_title("Operating points at the frozen Stage 6 thresholds", loc="left", color=INK, fontsize=11)
a.set_xlim(-2, 32)
b = ax[1]
for n in ["baseline", "changeonly", "policy", "geometric_6A"]:
    cand = np.unique(np.concatenate([[v] for v in [P[n][e["scan_id"]].max() for e in labels]] + [[1.0001]]))
    pts = []
    for tau in np.concatenate([[0.0], cand]):
        rows = scan_stats(n, max(tau, 1e-300)); cl = [r for r in rows if not r["cls"]]; dg = [r for r in rows if r["cls"]]
        pts.append((100 * sum(r["alarm"] for r in cl) / len(cl), np.mean([r["lat"] for r in dg])))
    best = {}
    for x, y in pts: best[x] = min(y, best.get(x, 1e9))
    xs = sorted(best); b.step(xs, [best[x] for x in xs], where="post", color=COL[n], lw=2, label=R[n]["label"], zorder=2)
    b.scatter(R[n]["far"] * 100, R[n]["mean"], s=70, color=COL[n], marker=MK[n], edgecolor="white", linewidth=1.5, zorder=4)
b.axvline(5, color=SUB, lw=1, ls=(0, (4, 3)))
b.set_xlabel("False-alarm rate on 10 clean validation scans (%)"); b.set_ylabel("Mean penalised latency (lines)")
b.set_title("Threshold sweep (diagnostic only; markers = frozen thresholds)", loc="left", color=INK, fontsize=11)
b.legend(frameon=False, fontsize=9, labelcolor=INK)
for x in ax:
    x.grid(color=GRID, lw=0.8, zorder=0); x.spines[["top", "right"]].set_visible(False); x.set_axisbelow(True)
fig.text(0.01, 0.005, "Validation FAR has only 11 attainable levels (10 clean scans). Sweeps were not used to choose thresholds.", fontsize=8, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(ROOT / "reports/figures/stage7_latency_vs_far.png", dpi=160)
# per-class bars
fig, ax = plt.subplots(figsize=(11, 4.6), facecolor="white")
names = ["baseline", "changeonly", "policy", "geometric_6A"]; w = 0.2
for i, n in enumerate(names):
    v = [R[n]["by_class"][c]["mean"] for c in range(1, 5)]
    bars = ax.bar(np.arange(4) + (i - 1.5) * (w + 0.02), v, w, color=COL[n], label=R[n]["label"], zorder=3)
    for xx, vv in zip(np.arange(4) + (i - 1.5) * (w + 0.02), v): ax.text(xx, vv + 6, f"{vv:.0f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(CLS[1:]); ax.set_ylabel("Mean penalised latency (lines)")
ax.set_title("Per-class latency at the frozen thresholds (10 scans per class)", loc="left", color=INK, fontsize=11)
ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.1))
fig.tight_layout(); fig.savefig(ROOT / "reports/figures/stage7_per_class.png", dpi=160)
print("\n".join(M[:16]))
