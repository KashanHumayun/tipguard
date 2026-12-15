"""EXP15: improvement headroom + operating-point comparison from EXISTING predictions (no training).

  PYTHONPATH=. .venv/bin/python experiments/exp15_headroom/analyze.py

Part 1 (headroom, fold-tau outcomes from the leaderboard per-scan CSVs):
  outcome overlaps, error correlations, oracle coverage / oracle min latency (offline diagnostic only),
  physics floor (first_observable_line - onset), latency decomposition, value of fixing each error.
Part 2 (operating points, full p_deg arrays):
  (a) in-sample curve: global tau set so that exactly m of the 30 clean scans alarm, m = 0..12;
  (b) cross-validated points: per-fold tau letting m of the 24 training-fold clean scans alarm
      (nested peaks for fold-trained D3), m = 0..3. m = 1 is the leaderboard protocol.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.evaluation.cv_eval import fold_of, LB_DIR  # noqa: E402
from src.preprocessing.decode_cache import labels  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
N = 1024
CAND = {"D3": "exp03_D3_hgb_k2", "exp09": "exp09_synth_hgb", "exp10_hard": "exp10_n3000_hard"}
EXTRA = {"baseline": "official_baseline", "exp10_n3000": "exp10_n3000",
         "exp13_V1": "exp13_stack_ghost", "exp13_V2": "exp13_stack_ghost_pitch"}
ALL = {**CAND, **EXTRA}


def per_scan(name):
    return pd.read_csv(LB_DIR / f"{name}_per_scan.csv").set_index("scan_id")


def cusum_p(llr, k, s0=5.0):  # identical to experiments/exp03_tipbound/register_nested.py
    S, p = 0.0, np.empty(llr.size)
    for y, x in enumerate(llr.astype(np.float64)):
        S = max(0.0, S + x - k); p[y] = S / (S + s0)
    return p


def load_p():
    P = {}
    P["baseline"] = {f.stem: np.load(f)["p_deg"] for f in (DP / "pred_baseline_train").glob("scan_train_*.npz")}
    for key, f in (("D3", DP / "exp03/pdeg_exp03_D3_hgb_k2.npz"), ("exp09", DP / "exp09/pdeg_exp09_synth_hgb.npz"),
                   ("exp10_n3000", DP / "exp10/pdeg_exp10_n3000.npz"), ("exp10_hard", DP / "exp10/pdeg_exp10_n3000_hard.npz"),
                   ("exp13_V1", DP / "exp15/pdeg_exp13_stack_ghost.npz"), ("exp13_V2", DP / "exp15/pdeg_exp13_stack_ghost_pitch.npz")):
        with np.load(f) as a:
            P[key] = {s: a[s].astype(np.float64) for s in a.files}
    return P


def d3_nested_peaks(clean):
    C = np.load(DP / "exp03/d3_calib_llr.npz")
    calib = {f: [] for f in range(5)}
    for key in C.files:
        f, sid = key.split("__", 1)
        if sid in clean:
            calib[int(f)].append(float(cusum_p(C[key], 2.0).max()))
    return calib


def outcomes(p_by, ents, tau_by_scan):
    rows = {}
    for sid, e in ents.items():
        trig = metrics.predicted_onset(p_by[sid], tau_by_scan[sid])
        if e["degradation_class"] == 0:
            rows[sid] = dict(fa=trig >= 0)
        else:
            lat, out = metrics.latency(trig, e["onset_line"], N)
            rows[sid] = dict(lat=lat, out=out)
    deg = [r for r in rows.values() if "lat" in r]
    return dict(n_fa=int(sum(r["fa"] for r in rows.values() if "fa" in r)),
                mean=float(np.mean([r["lat"] for r in deg])), median=float(np.median([r["lat"] for r in deg])),
                valid=sum(r["out"] == "valid" for r in deg), premature=sum(r["out"] == "premature" for r in deg),
                missed=sum(r["out"] == "missed" for r in deg))


def main():
    ents = {e["scan_id"]: e for e in labels("train")}
    clean = {s for s, e in ents.items() if e["degradation_class"] == 0}
    deg_ids = sorted(s for s in ents if s not in clean)
    out = {}

    # ---------------- Part 1: headroom from fold-tau outcomes ----------------
    T = {k: per_scan(v) for k, v in ALL.items()}
    D = {k: t.loc[deg_ids] for k, t in T.items()}
    ref = D["exp09"]
    floor = []
    for s in deg_ids:
        fo, y0 = ents[s]["first_observable_line"], ents[s]["onset_line"]
        floor.append(np.nan if (fo is None or fo < 0 or fo >= N) else max(0, fo - y0))
    floor = pd.Series(floor, index=deg_ids)
    out["physics_floor"] = dict(n_unobservable=int(floor.isna().sum()),
                                mean_floor_observable=float(floor.mean()),
                                mean_floor_all_unobservable_as_missed=float(
                                    np.mean([f if not np.isnan(f) else N - ents[s]["onset_line"] for s, f in floor.items()])))

    def decomp(d):
        tot = len(d)
        return {o: dict(n=int((d.outcome == o).sum()), contrib_to_mean=float(d.latency[d.outcome == o].sum() / tot))
                for o in ("valid", "premature", "missed")}
    out["decomposition"] = {k: decomp(D[k]) for k in ALL}

    err = {k: (d.outcome != "valid").astype(int) for k, d in D.items()}
    out["pairwise"] = {}
    for a, b in combinations(list(CAND) + ["baseline"], 2):
        ea, eb = err[a], err[b]
        phi = float(np.corrcoef(ea, eb)[0, 1])
        rho = float(spearmanr(D[a].latency, D[b].latency).statistic)
        sets = {o: (set(D[a].index[D[a].outcome == o]), set(D[b].index[D[b].outcome == o])) for o in ("valid", "premature", "missed")}
        fa = (set(T[a].index[T[a].false_alarm == True]), set(T[b].index[T[b].false_alarm == True]))  # noqa: E712
        out["pairwise"][f"{a}|{b}"] = dict(
            error_phi=phi, latency_spearman=rho,
            **{f"{o}_both": len(x & y) for o, (x, y) in sets.items()},
            **{f"{o}_only_{a}": len(x - y) for o, (x, y) in sets.items()},
            **{f"{o}_only_{b}": len(y - x) for o, (x, y) in sets.items()},
            fa_both=len(fa[0] & fa[1]), fa_a=sorted(fa[0]), fa_b=sorted(fa[1]))

    def oracle(keys):
        L = pd.concat([D[k].latency.rename(k) for k in keys], axis=1)
        V = pd.concat([(D[k].outcome == "valid").rename(k) for k in keys], axis=1)
        return dict(models=keys, coverage_any_valid=int(V.any(axis=1).sum()), n_degraded=len(deg_ids),
                    oracle_mean=float(L.min(axis=1).mean()), oracle_median=float(L.min(axis=1).median()),
                    best_single={k: float(D[k].latency.mean()) for k in keys})
    out["oracle"] = [oracle(list(CAND)), oracle(["exp09", "exp10_hard"]), oracle(list(CAND) + ["baseline", "exp10_n3000", "exp13_V1", "exp13_V2"])]

    # value of fixing each exp10_hard error
    h = D["exp10_hard"]
    others = [k for k in ALL if k != "exp10_hard"]
    typ = h[h.outcome == "valid"].groupby("cls").latency.median()
    fixes = []
    for s in h.index[h.outcome != "valid"]:
        alt = [(D[k].loc[s, "latency"], k) for k in others if D[k].loc[s, "outcome"] == "valid"]
        fix_lat, src = (min(alt) if alt else (float(typ.get(h.loc[s, "cls"], h[h.outcome == "valid"].latency.median())), "typical_valid"))
        fixes.append(dict(scan_id=s, outcome=h.loc[s, "outcome"], cls=int(h.loc[s, "cls"]), pitch=float(h.loc[s, "pitch"]),
                          category=h.loc[s, "category"], source=h.loc[s, "source"], onset=int(h.loc[s, "onset"]),
                          penalty=float(h.loc[s, "latency"]), fix_latency=float(fix_lat), fix_source=src,
                          unobservable=bool(np.isnan(floor[s])),
                          gain_in_mean=float((h.loc[s, "latency"] - fix_lat) / len(deg_ids))))
    F = pd.DataFrame(fixes).sort_values("gain_in_mean", ascending=False)
    F["cum_mean_after_fix"] = h.latency.mean() - F.gain_in_mean.cumsum()
    F.to_csv(paths.RESULTS / "metrics" / "exp15_fix_value_exp10_hard.csv", index=False)
    out["fix_value_exp10_hard"] = dict(
        current_mean=float(h.latency.mean()),
        by_outcome=F.groupby("outcome").gain_in_mean.sum().to_dict(),
        by_class=F.groupby("cls").gain_in_mean.sum().to_dict(),
        by_pitch=F.groupby("pitch").gain_in_mean.sum().to_dict(),
        n_fixable_by_another_model=int((F.fix_source != "typical_valid").sum()),
        top10=F.head(10)[["scan_id", "outcome", "cls", "pitch", "category", "onset", "penalty", "fix_source", "gain_in_mean"]].to_dict("records"),
        mean_if_top5_fixed=float(F.cum_mean_after_fix.iloc[4]), mean_if_top10_fixed=float(F.cum_mean_after_fix.iloc[9]))

    # ---------------- Part 2: operating points ----------------
    P = load_p()
    folds = fold_of()
    d3cal = d3_nested_peaks(clean)
    curves, cvpts = {}, {}
    for k, p_by in P.items():
        peaks = sorted((float(np.max(p_by[s])) for s in clean), reverse=True)
        curves[k] = []
        for m in range(0, 13):
            tau = float(np.nextafter(peaks[m], np.inf))
            r = outcomes(p_by, ents, {s: tau for s in ents})
            curves[k].append(dict(m_allowed=m, tau=tau, **r))
        cvpts[k] = []
        for m in range(0, 4):
            taus = {}
            for f in range(5):
                pk = d3cal[f] if k == "D3" else [float(np.max(p_by[s])) for s, ff in folds.items() if ff != f and s in clean]
                pk = sorted(pk, reverse=True)
                taus[f] = float(np.nextafter(pk[m], np.inf))
            cvpts[k].append(dict(m_allowed_of_24=m, **outcomes(p_by, ents, {s: taus[folds[s]] for s in ents})))
    out["insample_curves"], out["cv_points"] = curves, cvpts

    # matched-FA table (in-sample): latency at exactly 0,1,2,3 clean alarms
    out["matched_fa_insample"] = {k: {c["n_fa"]: dict(mean=c["mean"], valid=c["valid"], premature=c["premature"], missed=c["missed"])
                                      for c in v if c["n_fa"] <= 4} for k, v in curves.items()}

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sty = {"baseline": ("#888888", "o"), "D3": ("#1f77b4", "s"), "exp09": ("#2ca02c", "^"), "exp10_n3000": ("#98df8a", "v"),
           "exp10_hard": ("#d62728", "D"), "exp13_V1": ("#9467bd", "x"), "exp13_V2": ("#c5b0d5", "+")}
    for k, v in curves.items():
        c, mk = sty[k]
        ax.plot([x["n_fa"] for x in v], [x["mean"] for x in v], "-", color=c, lw=1.4, label=k)
        ax.plot([x["n_fa"] for x in cvpts[k]], [x["mean"] for x in cvpts[k]], mk, color=c, ms=7, mfc="none")
    ax.axvline(1.5, color="k", ls=":", lw=0.8)
    ax.text(1.55, ax.get_ylim()[1] * 0.97, "5 % of 30", fontsize=8, va="top")
    ax.set_xlabel("false alarms on the 30 clean train scans")
    ax.set_ylabel("mean penalised latency (lines, 120 degraded)")
    ax.set_title("Latency vs false alarms. Lines: global tau, in-sample; markers: CV tau (m = 0..3 of 24)", fontsize=9)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(paths.RESULTS / "figures" / "exp15_latency_vs_fa.png", dpi=150)

    (paths.RESULTS / "metrics" / "exp15_headroom.json").write_text(json.dumps(out, indent=1, default=float))
    # concise print
    print("FLOOR", out["physics_floor"])
    for k, v in out["decomposition"].items():
        print("DECOMP", k, {o: (x["n"], round(x["contrib_to_mean"], 1)) for o, x in v.items()})
    for k, v in out["pairwise"].items():
        print("PAIR", k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items() if not a.startswith("fa_") or a == "fa_both"}, "FA", v["fa_a"], v["fa_b"])
    for o in out["oracle"]:
        print("ORACLE", o)
    fv = out["fix_value_exp10_hard"]
    print("FIX", {k: v for k, v in fv.items() if k != "top10"})
    for r in fv["top10"]:
        print("  ", r)
    for k, v in out["matched_fa_insample"].items():
        print("MATCHED", k, {fa: (round(x["mean"], 1), x["valid"], x["premature"], x["missed"]) for fa, x in v.items()})
    for k, v in cvpts.items():
        print("CV", k, [(x["m_allowed_of_24"], x["n_fa"], round(x["mean"], 1), x["valid"], x["premature"], x["missed"]) for x in v])


if __name__ == "__main__":
    main()
