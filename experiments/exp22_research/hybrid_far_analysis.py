"""Post-A11 analysis (no training, no synthC, no val): latency vs FAR for x_w = (1-w) x_bagD + w x_GRU,
w in {0, .125, .25, .375, .5}, on dev sets (synthB, synthD, synthE) and official CV (descriptive);
plus the mechanism of extreme clean-scan scores (bagD vs GRU evidence on the top clean scans)."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
import a11_final_eval as A  # noqa: E402  (frozen prep, nets, prior)
import r13_survival as R  # noqa: E402
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
DP = paths.DATA_PROCESSED
WS = (0.0, 0.125, 0.25, 0.375, 0.5)
FARS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10)


def llrs(name):
    es, X = R.load([name]); X = A.FrozenPrep()(X, es)
    nets = []
    for s in (0, 1, 2):
        n = R.Net(83); n.load_state_dict(torch.load(DP / "exp22" / f"r13_standard_{s}.pt")); nets.append(n.eval())
    with torch.no_grad():
        Lg = np.mean([R.llr_from_proba(1 / (1 + np.exp(-n(torch.from_numpy(X)).double().numpy())), A.FZ["prior"]) for n in nets], axis=0)
    with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
        Lb = np.stack([a[e["scan_id"]].astype(np.float64) for e in es])
    return es, Lb, Lg


def P_of(L):
    S = np.stack([R.cusum_scores(l, R.K, R.CLIP) for l in L]); return S / (S + R.H)


def curve(es, P):
    clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
    peaks = sorted((float(P[i].max()) for i in clean), reverse=True)
    out = {}
    for a in FARS:
        tau = float(np.nextafter(peaks[0], np.inf)) if a == 0 else R.metrics.calibrate_threshold(peaks, a)
        lat = [R.metrics.latency(R.metrics.predicted_onset(P[i], tau), e["onset_line"], R.N)[0] for i, e in enumerate(es) if e["degradation_class"] > 0]
        out[str(a)] = round(float(np.mean(lat)), 1)
    return out


def main():
    res = {"curves": {}, "clean_extremes": {}}
    for name in ("synthB", "synthD", "synthE"):
        es, Lb, Lg = llrs(name)
        res["curves"][name] = {str(w): curve(es, P_of((1 - w) * Lb + w * Lg)) for w in WS}
        print(name, json.dumps(res["curves"][name]), flush=True)
        # mechanism: top-5 clean scans by fused peak
        clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
        Pf = P_of(0.5 * (Lb + Lg)); Pb = P_of(Lb); Pg = P_of(Lg)
        Sf = {i: Pf[i].max() for i in clean}
        top = sorted(clean, key=lambda i: -Sf[i])[:5]
        rows = []
        for i in top:
            e = es[i]; y = np.arange(R.N) >= R.REF_END
            ex = int(np.argmax(Pf[i]))
            rows.append(dict(scan=e["scan_id"], cat=e["sample_category"], pitch=e["pixel_size_nm"], peak_fused=round(float(Pf[i].max()), 4),
                             peak_bagD=round(float(Pb[i].max()), 4), peak_gru=round(float(Pg[i].max()), 4), peak_line=ex,
                             mean_llr_bagD=round(float(Lb[i][y].mean()), 2), mean_llr_gru=round(float(Lg[i][y].mean()), 2),
                             frac_gru_pos=round(float((Lg[i][y] > 0).mean()), 3), frac_bagD_pos=round(float((Lb[i][y] > 0).mean()), 3),
                             corr=round(float(np.corrcoef(Lb[i][y], Lg[i][y])[0, 1]), 3)))
        res["clean_extremes"][name] = rows
        for r in rows:
            print("  ", r, flush=True)
        # global: correlation of bagD and GRU evidence on clean lines; GRU evidence autocorrelation
        cl = np.concatenate([Lb[i][R.REF_END:] for i in clean]); cg = np.concatenate([Lg[i][R.REF_END:] for i in clean])
        ac = lambda L: float(np.mean([np.corrcoef(L[i][R.REF_END:-1], L[i][R.REF_END + 1:])[0, 1] for i in clean if L[i][R.REF_END:].std() > 0]))  # noqa: E731
        res.setdefault("clean_stats", {})[name] = dict(corr_bagD_gru=round(float(np.corrcoef(cl, cg)[0, 1]), 3),
                                                       mean_bagD=round(float(cl.mean()), 2), mean_gru=round(float(cg.mean()), 2),
                                                       sd_bagD=round(float(cl.std()), 2), sd_gru=round(float(cg.std()), 2),
                                                       lag1_bagD=round(ac(Lb), 3), lag1_gru=round(ac(Lg), 3))
        print("  clean stats", res["clean_stats"][name], flush=True)
    # official CV (descriptive, per-fold tau at 5 % and strict)
    sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
    from gate import strict_cv
    es, Lb, Lg = llrs("train"); ents = {e["scan_id"]: e for e in es}
    res["official_cv"] = {}
    for w in WS:
        P = P_of((1 - w) * Lb + w * Lg); Pd = {e["scan_id"]: P[i] for i, e in enumerate(es)}
        d = cv_eval._rows(Pd, None); dd = d[d.cls > 0]
        res["official_cv"][str(w)] = dict(m5=round(float(dd.latency.mean()), 1), fa=int(d[d.cls == 0].false_alarm.sum()),
                                          premature=int((dd.outcome == "premature").sum()), strict=round(strict_cv(Pd, ents)[1]["mean"], 1))
    print("official CV", json.dumps(res["official_cv"]), flush=True)
    (paths.RESULTS / "metrics" / "exp22_hybrid_far.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
