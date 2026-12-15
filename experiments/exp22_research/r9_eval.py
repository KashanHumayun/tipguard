"""R9 (preregistration A7 / A7.1): stratified false-alarm calibration of frozen bagD.

Fit on synthCal (600 clean analytic scans, 12 pitch x category cells). Develop/select on synthB + obsTrain ONLY.
Official train, obsTest, synthC and val are NOT read here.

Variants (p is the calibrated alarm probability; tau = official calibrate_threshold on synthB clean peaks, 5 %):
  bagD     p = S/(S+10)                                                  (reference)
  V1 global      p = F_global(S)        (monotone in S: must equal bagD exactly; sanity check)
  V2 pitch       p = F_pitch(S)
  V3 category    p = F_cat(S)
  V4 hier(lam)   p = F_cell shrunk to F_pitch shrunk to F_global, lam in LAMS (selected on synthB)
  V5 norm(lam)   x' = (x - mu_s)/sd_s * sd_g + mu_g per stratum (shrunk like V4), then unchanged CUSUM, p = S/(S+10)
A scan whose sample_category is not one of the 6 analytic categories falls back to global (public-field rule).

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r9_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, cusum_scores  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
CLIP, K, H = 5.0, 1.0, 10.0
CATS = ("bacteria", "beads", "circular_fibers", "grating", "linear_fibers", "pores")
LAMS = (0, 5, 10, 20, 50, 100, np.inf)
N = 1024


def entries(name):
    return json.loads((DP / "exp09" / "feats" / name / "_entries.json").read_text())


def llr(name):
    with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
        return {k: a[k].astype(np.float64) for k in a.files}


def stratum(e):
    return (float(e["pixel_size_nm"]), e["sample_category"]) if e["sample_category"] in CATS else None


# ---------- monotone CDF objects ----------
class CDF:
    def __init__(self, peaks):
        self.a = np.sort(np.asarray(peaks, float)); self.n = len(self.a)

    def __call__(self, S):
        a, n = self.a, self.n
        q = np.interp(S, np.concatenate([[0.0], a]), np.arange(0, n + 1) / (n + 1))
        over = np.maximum(S - a[-1], 0.0)
        return np.where(S > a[-1], n / (n + 1) + (1 / (n + 1)) * over / (over + H), q)


def mix(f, nf, g, lam):
    if lam == 0:
        return f
    if np.isinf(lam):
        return g
    return lambda S: (nf * f(S) + lam * g(S)) / (nf + lam)


def score(es, P, tau=None, strict=False):
    peaks = sorted((float(P[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0), reverse=True)
    if tau is None:
        tau = float(np.nextafter(peaks[0], np.inf)) if strict else metrics.calibrate_threshold(peaks, 0.05)
    per = {}
    for e in es:
        if e["degradation_class"] > 0:
            l, o = metrics.latency(metrics.predicted_onset(P[e["scan_id"]], tau), e["onset_line"], N)
            per[e["scan_id"]] = (float(l), o)
    lat = np.array([v[0] for v in per.values()])
    oc = {k: sum(v[1] == k for v in per.values()) for k in ("valid", "premature", "missed")}
    fa = int(sum(P[e["scan_id"]].max() >= tau for e in es if e["degradation_class"] == 0))
    return dict(tau=tau, mean=round(float(lat.mean()), 2), clean_fa=fa, **oc), per


def tradeoff(ref, new):
    ids = sorted(ref)
    rec = sum(ref[i][1] == "premature" and new[i][1] == "valid" for i in ids)
    newprem = sum(ref[i][1] != "premature" and new[i][1] == "premature" for i in ids)
    newmiss = sum(ref[i][1] == "valid" and new[i][1] == "missed" for i in ids)
    both = [i for i in ids if ref[i][1] == "valid" and new[i][1] == "valid"]
    d = np.array([new[i][0] - ref[i][0] for i in ids])
    rng = np.random.default_rng(2026121672)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return dict(recovered_premature=int(rec), new_premature=int(newprem), new_missed=int(newmiss),
                added_delay_both_valid=round(float(np.mean([new[i][0] - ref[i][0] for i in both])), 2) if both else 0.0,
                n_both_valid=len(both), delta_mean=round(float(d.mean()), 2),
                delta_ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])


def obs_alarms(es, P, tau):
    out = {}
    for e in es:
        if e["degradation_class"] == 0:
            sc = e.get("scenario", "?")
            o = out.setdefault(sc, [0, 0]); o[1] += 1; o[0] += int(P[e["scan_id"]].max() >= tau)
    return {k: f"{a}/{n}" for k, (a, n) in sorted(out.items())}, sum(a for a, _ in out.values())


def main():
    ec, Lc = entries("synthCal"), llr("synthCal")
    assert all(e["degradation_class"] == 0 for e in ec) and len(ec) == 600
    eb, Lb = entries("synthB"), llr("synthB")
    eo, Lo = entries("obsTrain"), llr("obsTrain")
    Sc = {s: cusum_scores(v, K, CLIP) for s, v in Lc.items()}
    peak = {e["scan_id"]: float(Sc[e["scan_id"]].max()) for e in ec}
    cells = {}
    for e in ec:
        cells.setdefault(stratum(e), []).append(peak[e["scan_id"]])
    Fg = CDF(list(peak.values()))
    Fp = {p: CDF([peak[e["scan_id"]] for e in ec if float(e["pixel_size_nm"]) == p]) for p in (1.0, 5.0)}
    Fc = {c: CDF([peak[e["scan_id"]] for e in ec if e["sample_category"] == c]) for c in CATS}
    Fs = {s: CDF(v) for s, v in cells.items()}
    res = {"synthCal": {}}

    # ---- calibration-set diagnostics: per-cell 95th pct in bagD p units, bootstrap CI (A7.1) ----
    rng = np.random.default_rng(2026121671)
    for s, v in sorted(cells.items()):
        v = np.asarray(v); pv = v / (v + H)
        bs = [np.percentile(pv[rng.integers(0, len(pv), len(pv))], 95) for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res["synthCal"][f"{s[0]:g}nm/{s[1]}"] = dict(n=len(v), q95_p=round(float(np.percentile(pv, 95)), 4),
                                                   ci=[round(float(lo), 4), round(float(hi), 4)],
                                                   flag_halfwidth_gt_0p05=bool((hi - lo) / 2 > 0.05),
                                                   frac_peak_zero=round(float(np.mean(v == 0)), 3))
    for k, v in res["synthCal"].items():
        print("cal", k, v, flush=True)

    def S_of(L):
        return {s: cusum_scores(v, K, CLIP) for s, v in L.items()}
    Sb, So = S_of(Lb), S_of(Lo)

    def apply(es, S, fn):
        return {e["scan_id"]: fn(e)(S[e["scan_id"]]) for e in es}

    def calib(kind, lam=None):
        def pick(e):
            st = stratum(e)
            if st is None or kind == "global":
                return Fg
            if kind == "pitch":
                return Fp[st[0]]
            if kind == "category":
                return Fc[st[1]]
            parent = mix(Fp[st[0]], 300, Fg, lam)
            return mix(Fs[st], len(cells[st]), parent, lam)
        return pick

    # V5 normalisation stats from synthCal clean lines >= REF_END (clipped)
    def mstats(ids):
        x = np.concatenate([np.clip(Lc[i][REF_END:], -CLIP, CLIP) for i in ids])
        return x.mean(), x.std()
    ids_all = [e["scan_id"] for e in ec]
    mg, sg = mstats(ids_all)
    mp = {p: mstats([e["scan_id"] for e in ec if float(e["pixel_size_nm"]) == p]) for p in (1.0, 5.0)}
    ms = {s: mstats([e["scan_id"] for e in ec if stratum(e) == s]) for s in cells}

    def shrink(a, na, b, lam):
        if lam == 0:
            return a
        if np.isinf(lam):
            return b
        return tuple((na * x + lam * y) / (na + lam) for x, y in zip(a, b))

    def norm_P(es, L, lam):
        P = {}
        for e in es:
            st = stratum(e); x = L[e["scan_id"]]
            if st is not None:
                par = shrink(mp[st[0]], 300, (mg, sg), lam)
                m, sd = shrink(ms[st], len(cells[st]), par, lam)
                x = (np.clip(x, -CLIP, CLIP) - m) / sd * sg + mg
            S = cusum_scores(x, K, CLIP)
            P[e["scan_id"]] = S / (S + H)
        return P

    def run(name, Pb, Po, Pc=None):
        a, per = score(eb, Pb); b, _ = score(eb, Pb, strict=True)
        od, ot = obs_alarms(eo, Po, a["tau"])
        r = dict(m5=a, strict=b, obsTrain_healthy=od, obsTrain_healthy_total=ot)
        if Pc is not None:  # expected premature (exposure-matched, synthCal clean trajectories of the same stratum)
            fa_line = {}
            for e in ec:
                t = np.flatnonzero(Pc[e["scan_id"]] >= a["tau"])
                fa_line.setdefault(stratum(e), []).append(t[0] if len(t) else N)
            allfl = np.concatenate([np.asarray(v) for v in fa_line.values()])
            exp = 0.0
            for e in eb:
                if e["degradation_class"] > 0:
                    fl = np.asarray(fa_line.get(stratum(e), allfl))
                    exp += float(np.mean(fl < e["onset_line"]))
            r["expected_premature_synthCal"] = round(exp, 2)
            r["synthCal_clean_alarm_rate_insample"] = round(float(np.mean(allfl < N)), 3)
        print(f"{name:16s} 5%: {a}  strict: {b['mean']}  obsTrain healthy {ot} {od}  "
              f"E[prem] {r.get('expected_premature_synthCal')}", flush=True)
        return r, per

    base = {s: v / (v + H) for s, v in Sb.items()}
    baseO = {s: v / (v + H) for s, v in So.items()}
    baseC = {s: v / (v + H) for s, v in Sc.items()}
    res["bagD"], per0 = run("bagD", base, baseO, baseC)
    pers = {}
    for kind in ("global", "pitch", "category"):
        fn = calib(kind)
        res[kind], pers[kind] = run(kind, apply(eb, Sb, fn), apply(eo, So, fn), apply(ec, Sc, fn))
    for lam in LAMS:
        fn = calib("hier", lam); nm = f"hier_{lam:g}"
        res[nm], pers[nm] = run(nm, apply(eb, Sb, fn), apply(eo, So, fn), apply(ec, Sc, fn))
    for lam in LAMS:
        nm = f"norm_{lam:g}"
        res[nm], pers[nm] = run(nm, norm_P(eb, Lb, lam), norm_P(eo, Lo, lam), norm_P(ec, Lc, lam))
    assert res["global"]["m5"]["mean"] == res["bagD"]["m5"]["mean"], "global calibration must equal bagD (monotone)"

    for nm in pers:
        res[nm]["tradeoff_vs_bagD"] = tradeoff(per0, pers[nm])

    def best(prefix):
        c = [n for n in res if n.startswith(prefix)]
        return min(c, key=lambda n: (res[n]["m5"]["mean"], res[n]["strict"]["mean"]))
    sel = {"V1_global": "global", "V2_pitch": "pitch", "V3_category": "category",
           "V4_hier": best("hier_"), "V5_norm": best("norm_")}
    b0 = res["bagD"]

    def go(n):
        r = res[n]
        return (b0["m5"]["mean"] - r["m5"]["mean"] >= 10 and r["strict"]["mean"] <= b0["strict"]["mean"]
                and r["obsTrain_healthy_total"] <= b0["obsTrain_healthy_total"])
    res["selection"] = {v: dict(config=n, mean=res[n]["m5"]["mean"], strict=res[n]["strict"]["mean"],
                                obs=res[n]["obsTrain_healthy_total"], go=go(n), **res[n]["tradeoff_vs_bagD"])
                        for v, n in sel.items()}
    passing = [v for v in sel if res["selection"][v]["go"]]
    res["finalist"] = min(passing, key=lambda v: res["selection"][v]["mean"]) if passing else None
    print(json.dumps(res["selection"], indent=1), "\nfinalist:", res["finalist"], flush=True)
    (paths.RESULTS / "metrics" / "exp22_r9.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
