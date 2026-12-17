"""Stage 8 analysis. Protocol A = Stage 6 thresholds (independent of validation; as Stage 7).
Protocol B = official pooled calibration (30 train + 10 val clean; val clean is IN the calibration set).
Everything here is post-validation reporting: nothing is selected, tuned or fed back.
Writes reports/stage8_results.json, reports/stage8_comparison.md, reports/figures/stage8_*.png
"""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from stage2_stream import official
from spm import ROOT, UPSTREAM

fz = json.loads((ROOT / "configs/stage8_frozen.json").read_text())
for f, d in fz["sha256"].items():
    assert K.sha256(f) == d, f
TH = json.loads((ROOT / "configs/stage8_thresholds.json").read_text())
TAU = {"A": TH["tau_A_stage6_5scans"], "B": TH["tau_B_pooled_40scans"]}
VAL_LAB = UPSTREAM / "data/release/val/manifest_val.json"
labels = json.loads(VAL_LAB.read_text()); N = 1024
S7 = ROOT / "runs/stage7/validation"; S8 = ROOT / "runs/stage8/val"
DIR = {"baseline": S7 / "baseline", "policy": S7 / "policy", "geometric_6A": S7 / "geometric_6A"}
DET = ["baseline", "geometric_alone", "baseline_G", "fixed6040", "fixed6040_G", "policy", "geometric_6A"]
LAB = {"baseline": "Official baseline", "geometric_alone": "Geometric rule alone", "baseline_G": "Baseline + geometric",
       "fixed6040": "Fixed 60/40 fusion", "fixed6040_G": "Fixed 60/40 + geometric", "policy": "BO fusion (5B)",
       "geometric_6A": "BO fusion + geometric (6A)"}
CLS = ["clean", "gradual blunting", "abrupt fracture", "double tip", "debris pickup"]
P = {n: {e["scan_id"]: np.load((DIR.get(n) or S8 / n) / f"{e['scan_id']}.npz")["p_deg"] for e in labels} for n in DET}
PRED = lambda n: DIR.get(n) or S8 / n

def first(p, tau):
    i = np.flatnonzero(p >= tau); return int(i[0]) if i.size else -1
def stats(n, tau):
    rows = []
    for e in labels:
        c, y0 = e["degradation_class"], e["onset_line"]; t = first(P[n][e["scan_id"]], tau)
        if c == 0: rows.append(dict(cls=0, id=e["scan_id"], alarm=t >= 0)); continue
        o, lat = ("missed", N - y0) if t < 0 else ("premature", N - y0) if t < y0 else ("valid", t - y0)
        rows.append(dict(cls=c, id=e["scan_id"], outcome=o, lat=lat, exact=(t == y0)))
    return rows
def wilson(k, n, z=1.96):
    ph = k / n; d = 1 + z * z / n; m = (ph + z * z / (2 * n)) / d; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return [max(0, m - h), min(1, m + h)]

R, LATV = {"A": {}, "B": {}}, {"A": {}, "B": {}}
for pr in "AB":
    for n in DET:
        tau = TAU[pr][n]; rows = stats(n, tau)
        rep = json.loads(official("score", "--pred", PRED(n), "--labels", VAL_LAB, "--tau", repr(tau), "--per-scan"))
        deg = [r for r in rows if r["cls"]]; cl = [r for r in rows if not r["cls"]]
        lat = np.array([r["lat"] for r in deg], float); LATV[pr][n] = lat
        oc = {k: sum(r["outcome"] == k for r in deg) for k in ("valid", "premature", "missed")}
        assert oc == {k: rep["trigger_outcomes_degraded"][k] for k in oc}
        assert abs(lat.mean() - rep["latency_lines"]["mean"]) < 1e-6 and abs(np.median(lat) - rep["latency_lines"]["median"]) < 1e-6
        fa = sum(r["alarm"] for r in cl); assert abs(fa / 10 - rep["false_alarm_rate_clean"]) < 1e-9
        byc = {c: dict(mean=float(np.mean([r["lat"] for r in deg if r["cls"] == c])), median=float(np.median([r["lat"] for r in deg if r["cls"] == c])),
                       valid=sum(r["outcome"] == "valid" for r in deg if r["cls"] == c), premature=sum(r["outcome"] == "premature" for r in deg if r["cls"] == c),
                       missed=sum(r["outcome"] == "missed" for r in deg if r["cls"] == c), exact=sum(r["exact"] for r in deg if r["cls"] == c)) for c in range(1, 5)}
        R[pr][n] = dict(label=LAB[n], tau=tau, far_k=fa, far=fa / 10, far_ci=wilson(fa, 10), mean=float(lat.mean()), median=float(np.median(lat)),
                        exact=sum(r["exact"] for r in deg), macro_f1=rep["macro_f1"], f1_by_class=rep["f1_by_class"], confusion=rep["confusion_true_by_predicted"],
                        by_class=byc, false_alarm_scans=[r["id"] for r in cl if r["alarm"]], **oc)
    base = LATV[pr]["baseline"]
    for n in DET: R[pr][n]["pct_vs_baseline_mean"] = float(100 * (base.mean() - R[pr][n]["mean"]) / base.mean())
    for n in DET: R[pr][n]["pct_vs_baseline_median"] = float(100 * (np.median(base) - R[pr][n]["median"]) / np.median(base))
# consistency with the independent Stage 7 results (protocol A, same thresholds)
S7R = json.loads((ROOT / "reports/stage7_results.json").read_text())
for n in ("baseline", "policy", "geometric_6A"):
    for k in ("mean", "median", "valid", "premature", "missed", "exact", "macro_f1", "far_k"):
        a, b = R["A"][n][k], S7R[n][k] if k != "far_k" else S7R[n]["far_k"]
        assert abs(a - b) < 1e-9, (n, k, a, b)
null_lat = np.array([N - e["onset_line"] for e in labels if e["degradation_class"]], float)

# ---- contribution analysis (linear combinations of per-scan latencies; scan-level bootstrap)
rng = np.random.default_rng(20261214); idx = rng.integers(0, 40, (10000, 40))
def boot(v): m = v[idx].mean(1); return dict(mean=float(v.mean()), ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))])
CONTRIB = {}
for pr in "AB":
    L = LATV[pr]; b, bG, f, fG, bo, boG = L["baseline"], L["baseline_G"], L["fixed6040"], L["fixed6040_G"], L["policy"], L["geometric_6A"]
    CONTRIB[pr] = {
        "total_baseline_minus_6A": boot(b - boG),
        "geometric_rule": boot(0.5 * ((b - bG) + (bo - boG))),
        "fusion_of_frozen_components_fixed_6040": boot(0.5 * ((b - f) + (bG - fG))),
        "bayesian_optimised_weights_vs_fixed_6040": boot(0.5 * ((f - bo) + (fG - boG))),
        "marginal_G_on_baseline": boot(b - bG), "marginal_G_on_fixed": boot(f - fG), "marginal_G_on_BO": boot(bo - boG),
        "marginal_G_alone_vs_null": boot(null_lat - L["geometric_alone"]),
        "marginal_fusion_6040_vs_baseline_noG": boot(b - f), "marginal_fusion_6040_vs_baseline_G": boot(bG - fG),
        "marginal_BO_vs_6040_noG": boot(f - bo), "marginal_BO_vs_6040_G": boot(fG - boG),
        "waterfall_chain": {"baseline": float(b.mean()), "+geometric": float(bG.mean()), "+fusion (fixed 60/40)": float(fG.mean()), "+BO weights (=6A)": float(boG.mean())}}
    # paired 6A vs 5B and vs others
    for k, v in (("6A_minus_5B", boG - bo), ("6A_minus_fixed6040_G", boG - fG), ("6A_minus_baseline_G", boG - bG), ("5B_minus_baseline", bo - b)):
        CONTRIB[pr][k] = dict(boot(v), faster=int((v < 0).sum()), equal=int((v == 0).sum()), slower=int((v > 0).sum()))
K.dump(ROOT / "reports/stage8_results.json", {"tau": TAU, "results": R, "contributions": CONTRIB})

# ---- markdown
def table(pr, title):
    M = [f"### {title}", "", "| Detector | τ | FAR (k/10) [Wilson 95 %] | Mean | Median | Δ mean vs baseline | valid / premature / missed | exact onset | macro-F1 |", "|---|---|---|---|---|---|---|---|---|"]
    for n in DET:
        r = R[pr][n]
        M.append(f"| {r['label']} | {r['tau']:.4g} | {r['far']*100:.0f} % ({r['far_k']}/10) [{r['far_ci'][0]*100:.0f}, {r['far_ci'][1]*100:.0f}] | {r['mean']:.1f} | {r['median']:.1f} | {r['pct_vs_baseline_mean']:+.1f} % | {r['valid']} / {r['premature']} / {r['missed']} | {r['exact']} | {r['macro_f1']:.3f} |")
    return M + [""]
M = ["# Stage 8 comparison (validation scans; post-validation ablations)", "",
     "**Protocol A** = Stage 6 thresholds (5 clean calibration scans), identical to Stage 7: validation is independent of the thresholds.",
     "**Protocol B** = official pooled calibration (30 train + 10 val clean scans): the 10 val clean scans are inside the calibration set, so val FAR is in-sample. Latency uses only degraded val scans, which never entered the calibration.", ""]
M += table("A", "Protocol A: Stage 6 thresholds (post-validation ablations; the baseline, 5B and 6A rows reproduce Stage 7 exactly)")
M += table("B", "Protocol B: official pooled calibration (40 clean scans)")
for pr in "AB":
    M += [f"### Per class, protocol {pr}: mean / median latency (valid/premature/missed; exact onset)", "", "| Detector | " + " | ".join(CLS[1:]) + " |", "|---|---|---|---|---|"]
    for n in DET: M.append(f"| {LAB[n]} | " + " | ".join(f"{R[pr][n]['by_class'][c]['mean']:.0f} / {R[pr][n]['by_class'][c]['median']:.0f} ({R[pr][n]['by_class'][c]['valid']}/{R[pr][n]['by_class'][c]['premature']}/{R[pr][n]['by_class'][c]['missed']}; {R[pr][n]['by_class'][c]['exact']})" for c in range(1, 5)) + " |")
    M += ["", f"F1 by class, protocol {pr} ({', '.join(CLS)})", ""] + [f"- {LAB[n]}: {[round(v, 2) for v in R[pr][n]['f1_by_class']]}" for n in DET] + [""]
M += ["### Factorial table: mean latency (lines)", "", "| Base detector | protocol | no geometric rule | + geometric rule |", "|---|---|---|---|",
      *[f"| {nm} | {pr} | {a} | {b} |" for pr in "AB" for nm, a, b in (
          ("none (NullDetector: all missed)", f"{null_lat.mean():.1f}", f"{R[pr]['geometric_alone']['mean']:.1f}"),
          ("official baseline", f"{R[pr]['baseline']['mean']:.1f}", f"{R[pr]['baseline_G']['mean']:.1f}"),
          ("fixed 60/40 fusion", f"{R[pr]['fixed6040']['mean']:.1f}", f"{R[pr]['fixed6040_G']['mean']:.1f}"),
          ("BO fusion (5B / 6A)", f"{R[pr]['policy']['mean']:.1f}", f"{R[pr]['geometric_6A']['mean']:.1f}"))], ""]
M += ["### Contributions to the 6A improvement over the official baseline (lines of mean latency; positive = faster; 95 % scan-level bootstrap)", "",
      "Shapley-style split (averaging the two orders of each factor), so the three parts add to the total exactly.", "",
      "| Component | protocol A | protocol B |", "|---|---|---|"]
for k, nm in (("total_baseline_minus_6A", "**Total (baseline − 6A)**"), ("geometric_rule", "Geometric (physics) rule"),
              ("fusion_of_frozen_components_fixed_6040", "Fusion of frozen components (fixed 60/40, no BO)"),
              ("bayesian_optimised_weights_vs_fixed_6040", "Bayesian-optimised weights (BO vs fixed 60/40)")):
    f = lambda pr: f"{CONTRIB[pr][k]['mean']:+.1f} [{CONTRIB[pr][k]['ci95'][0]:+.1f}, {CONTRIB[pr][k]['ci95'][1]:+.1f}]"
    M.append(f"| {nm} | {f('A')} | {f('B')} |")
M += ["", "Marginal effects (not averaged):", "", "| Effect | protocol A | protocol B |", "|---|---|---|"]
for k, nm in (("marginal_G_alone_vs_null", "G alone vs NullDetector"), ("marginal_G_on_baseline", "+G on baseline"), ("marginal_G_on_fixed", "+G on fixed 60/40"),
              ("marginal_G_on_BO", "+G on BO fusion"), ("marginal_fusion_6040_vs_baseline_noG", "fixed 60/40 vs baseline (no G)"),
              ("marginal_fusion_6040_vs_baseline_G", "fixed 60/40 vs baseline (with G)"), ("marginal_BO_vs_6040_noG", "BO vs fixed 60/40 (no G)"),
              ("marginal_BO_vs_6040_G", "BO vs fixed 60/40 (with G)")):
    f = lambda pr: f"{CONTRIB[pr][k]['mean']:+.1f} [{CONTRIB[pr][k]['ci95'][0]:+.1f}, {CONTRIB[pr][k]['ci95'][1]:+.1f}]"
    M.append(f"| {nm} | {f('A')} | {f('B')} |")
M += ["", "Paired differences (negative = first is faster):", "", "| Pair | protocol A | protocol B |", "|---|---|---|"]
for k, nm in (("6A_minus_5B", "6A − 5B"), ("6A_minus_fixed6040_G", "6A − fixed 60/40+G"), ("6A_minus_baseline_G", "6A − baseline+G"), ("5B_minus_baseline", "5B − baseline")):
    f = lambda pr: f"{CONTRIB[pr][k]['mean']:+.1f} [{CONTRIB[pr][k]['ci95'][0]:+.1f}, {CONTRIB[pr][k]['ci95'][1]:+.1f}]; {CONTRIB[pr][k]['faster']} faster / {CONTRIB[pr][k]['slower']} slower"
    M.append(f"| {nm} | {f('A')} | {f('B')} |")
M += ["", "### Clean val scans that alarmed", ""] + [f"- {LAB[n]}: A {R['A'][n]['false_alarm_scans'] or 'none'}; B {R['B'][n]['false_alarm_scans'] or 'none'}" for n in DET]
(ROOT / "reports/stage8_comparison.md").write_text("\n".join(M) + "\n")

# ---- figures (static, light surface)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"geometric_6A": "#257de0", "policy": "#f47230", "baseline": "#191919"}; MK = {"geometric_6A": "o", "policy": "s", "baseline": "D"}
fig, ax = plt.subplots(1, 2, figsize=(13, 5.4), facecolor="white")
off = {"baseline": (9, 5, "left"), "geometric_alone": (9, -4, "left"), "baseline_G": (9, -3, "left"), "fixed6040": (9, 5, "left"),
       "fixed6040_G": (9, 7, "left"), "policy": (9, -9, "left"), "geometric_6A": (9, -9, "left")}
for a, pr in zip(ax, "AB"):
    for n in DET:
        r = R[pr][n]; a.scatter(r["far"] * 100, r["mean"], s=70, color=COL.get(n, "#b0b0b0"), marker=MK.get(n, "o"), edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy, ha = off[n]; a.annotate(r["label"], (r["far"] * 100, r["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK, ha=ha)
    a.axvline(5, color=SUB, lw=1, ls=(0, (4, 3))); a.grid(color=GRID, lw=0.8, zorder=0); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    a.set_xlabel("False-alarm rate on 10 clean validation scans (%)"); a.set_ylabel("Mean penalised latency, 40 degraded scans (lines)")
    a.set_title("Protocol A: Stage 6 thresholds (independent)" if pr == "A" else "Protocol B: pooled 40-scan calibration (val clean in-sample)", loc="left", fontsize=11, color=INK)
    a.set_xlim(-4, 40); a.set_ylim(100, 450)
fig.text(0.01, 0.005, "Post-validation ablations. 10 clean scans: FAR resolution is 10 points; dashed line = 5 % target.", fontsize=8, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(ROOT / "reports/figures/stage8_latency_vs_far.png", dpi=160)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="white", sharey=True)
steps = ["baseline", "+geometric", "+fusion (fixed 60/40)", "+BO weights (=6A)"]
for a, pr in zip(ax, "AB"):
    ch = CONTRIB[pr]["waterfall_chain"]; v = [ch[k] for k in steps]
    a.bar(0, v[0], 0.6, color="#191919", zorder=3); a.text(0, v[0] + 6, f"{v[0]:.0f}", ha="center", fontsize=9, color=INK)
    for i in range(1, 4):
        a.bar(i, v[i - 1] - v[i], 0.6, bottom=v[i], color="#257de0", zorder=3); a.text(i, v[i - 1] + 6, f"−{v[i-1]-v[i]:.0f}  →  {v[i]:.0f}", ha="center", fontsize=9, color=INK)
    a.set_xticks(range(4)); a.set_xticklabels([s.replace(" (", "\n(") for s in steps], fontsize=9)
    a.set_title(f"Protocol {pr}: sequential path baseline → 6A", loc="left", fontsize=11, color=INK)
    a.grid(axis="y", color=GRID, lw=0.8, zorder=0); a.spines[["top", "right"]].set_visible(False); a.set_ylim(0, 330)
ax[0].set_ylabel("Mean penalised latency (lines)")
fig.text(0.01, 0.005, "One ordering of the chain; the order-averaged split with intervals is in stage8_comparison.md.", fontsize=8, color=SUB)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(ROOT / "reports/figures/stage8_decomposition.png", dpi=160)
print("\n".join(M[:40]))
