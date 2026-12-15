"""A10: single pre-registered bagD + GRU fusion test on fresh synthE / obsE. Fixed rule, no tuning.
synthC / official val / hidden data are not read.

  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp22_research/a10_fusion_eval.py
"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
import r13_survival as R  # noqa: E402
from src import paths  # noqa: E402
DP = paths.DATA_PROCESSED
PRIOR = 0.396


def llrs(name, prep, nets):
    es, Xe = R.load([name]); Xe = prep(Xe, es)
    with torch.no_grad():
        Lg = np.mean([R.llr_from_proba(1 / (1 + np.exp(-n(torch.from_numpy(Xe)).double().numpy())), PRIOR) for n in nets], axis=0)
    with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
        Lb = np.stack([a[e["scan_id"]].astype(np.float64) for e in es])
    return es, Lb, Lg


def P_of(L):
    S = np.stack([R.cusum_scores(l, R.K, R.CLIP) for l in L]); return S / (S + R.H)


def outc(es, P, tau):
    return {i: R.metrics.latency(R.metrics.predicted_onset(P[i], tau), e["onset_line"], R.N) for i, e in enumerate(es) if e["degradation_class"] > 0}


def main():
    es_tr, X = R.load(R.TRAIN_SETS); prep = R.Prep(X); del X
    nets = []
    for s in R.SEEDS:
        n = R.Net(83); n.load_state_dict(torch.load(DP / "exp22" / f"r13_standard_{s}.pt")); nets.append(n.eval())
    es, Lb, Lg = llrs("synthE", prep, nets)
    eo, Lbo, Lgo = llrs("obsE", prep, nets)
    Pb, Pf = P_of(Lb), P_of(0.5 * (Lb + Lg))
    Pbo, Pfo = P_of(Lbo), P_of(0.5 * (Lbo + Lgo))
    b, lb = R.score(es, Pb); f, lf = R.score(es, Pf)
    bs, lbs = R.score(es, Pb, strict=True); fs, lfs = R.score(es, Pf, strict=True)
    rng = np.random.default_rng(2026121712)
    ids = sorted(lb); d = np.array([lf[i] - lb[i] for i in ids])
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    ci = [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)]
    hb, hf = R.healthy(eo, Pbo, b["tau"]), R.healthy(eo, Pfo, f["tau"])
    Ob, Of = outc(es, Pb, b["tau"]), outc(es, Pf, f["tau"])
    clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
    fab = {i for i in clean if Pb[i].max() >= b["tau"]}; faf = {i for i in clean if Pf[i].max() >= f["tau"]}
    res = dict(n_degraded=len(ids), n_clean=len(clean), bagD=b, fused=f, delta=round(float(d.mean()), 2), ci=ci,
               strict_bagD=bs, strict_fused=fs, strict_paired=R.paired(lbs, lfs),
               obsE_healthy=dict(bagD=hb, fused=hf, n=sum(e["degradation_class"] == 0 for e in eo)),
               by_class={str(c): dict(bagD=round(float(np.mean([lb[i] for i in ids if es[i]["degradation_class"] == c])), 1),
                                      fused=round(float(np.mean([lf[i] for i in ids if es[i]["degradation_class"] == c])), 1)) for c in (1, 2, 3, 4)},
               by_pitch={str(p): dict(bagD=round(float(np.mean([lb[i] for i in ids if es[i]["pixel_size_nm"] == p])), 1),
                                      fused=round(float(np.mean([lf[i] for i in ids if es[i]["pixel_size_nm"] == p])), 1)) for p in (1.0, 5.0)},
               recovered_missed=sum(Ob[i][1] == "missed" and Of[i][1] == "valid" for i in ids),
               new_missed=sum(Ob[i][1] != "missed" and Of[i][1] == "missed" for i in ids),
               recovered_premature=sum(Ob[i][1] == "premature" and Of[i][1] != "premature" for i in ids),
               new_premature=sum(Ob[i][1] != "premature" and Of[i][1] == "premature" for i in ids),
               clean_fa_overlap=dict(bagD=len(fab), fused=len(faf), both=len(fab & faf)))
    res["gate"] = dict(improve_10=bool(res["delta"] <= -10 and ci[1] < 0), strict_ok=bool(fs["mean"] <= bs["mean"]),
                       healthy_ok=bool(hf <= hb + 3))
    res["gate"]["finalist"] = all(res["gate"].values())
    print(json.dumps(res, indent=1, default=float), flush=True)
    (paths.RESULTS / "metrics" / "exp22_a10_fusion.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
