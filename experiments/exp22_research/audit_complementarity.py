"""Audit 1 (reporting only): per-scan complementarity of the R13 standard GRU and frozen bagD on synthD and synthB.
No training; saved R13 nets, cached bagD evidence. Official train / val / synthC are not read."""
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
import r13_survival as R  # noqa: E402
from src import paths  # noqa: E402
DP = paths.DATA_PROCESSED


def per_scan(es, P, tau):
    return {i: R.metrics.latency(R.metrics.predicted_onset(P[i], tau), e["onset_line"], R.N) for i, e in enumerate(es) if e["degradation_class"] > 0}


def main():
    es_tr, X = R.load(R.TRAIN_SETS); prep = R.Prep(X); lab, _ = R.targets(es_tr); prior = float(lab[lab >= 0].mean()); del X
    nets = []
    for s in R.SEEDS:
        n = R.Net(83); n.load_state_dict(torch.load(DP / "exp22" / f"r13_standard_{s}.pt")); nets.append(n.eval())
    out = {}
    for name in ("synthD", "synthB"):
        es, Xe = R.load([name]); Xe = prep(Xe, es)
        Pb, Pg = R.bagd_P(name, es), R.deploy("standard", nets, Xe, prior)
        tb, tg = R.score(es, Pb)[0]["tau"], R.score(es, Pg)[0]["tau"]
        Ob, Og = per_scan(es, Pb, tb), per_scan(es, Pg, tg)
        clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
        fab = {i for i in clean if Pb[i].max() >= tb}; fag = {i for i in clean if Pg[i].max() >= tg}
        r = {"clean_fa": dict(bagD=len(fab), gru=len(fag), both=len(fab & fag))}
        for cname, cls in (("all", (1, 2, 3, 4)), ("double_tip", (3,)), ("blunt", (1,)), ("fracture", (2,)), ("debris", (4,))):
            ids = [i for i in Ob if es[i]["degradation_class"] in cls]
            vb = {i for i in ids if Ob[i][1] == "valid"}; vg = {i for i in ids if Og[i][1] == "valid"}
            lb = np.array([Ob[i][0] for i in ids]); lg = np.array([Og[i][0] for i in ids])
            both = sorted(vb & vg)
            r[cname] = dict(n=len(ids), mean_bagD=round(float(lb.mean()), 1), mean_gru=round(float(lg.mean()), 1),
                            valid_bagD=len(vb), valid_gru=len(vg), valid_both=len(both), only_bagD=len(vb - vg), only_gru=len(vg - vb),
                            gru_recovers_bagD_missed=sum(Ob[i][1] == "missed" and Og[i][1] == "valid" for i in ids),
                            bagD_recovers_gru_missed=sum(Og[i][1] == "missed" and Ob[i][1] == "valid" for i in ids),
                            spearman_latency=round(float(spearmanr(lb, lg)[0]), 3),
                            phi_valid=round(float(np.corrcoef([i in vb for i in ids], [i in vg for i in ids])[0, 1]), 3),
                            oracle_min_mean=round(float(np.minimum(lb, lg).mean()), 1))
        out[name] = r
        print(name, json.dumps(r), flush=True)
    (paths.RESULTS / "metrics" / "exp22_audit_complementarity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__" and "fusion" not in sys.argv:
    main()


def fusion_headroom():
    """Single pre-fixed fusion (no tuning): mean of bagD LLR and GRU-standard LLR -> CUSUM k=1, h=10. Headroom only."""
    es_tr, X = R.load(R.TRAIN_SETS); prep = R.Prep(X); lab, _ = R.targets(es_tr); prior = float(lab[lab >= 0].mean()); del X
    nets = []
    for s in R.SEEDS:
        n = R.Net(83); n.load_state_dict(torch.load(DP / "exp22" / f"r13_standard_{s}.pt")); nets.append(n.eval())
    res = {}
    for name in ("synthD", "synthB", "obsDev"):
        es, Xe = R.load([name]); Xe = prep(Xe, es)
        with torch.no_grad():
            Lg = np.mean([R.llr_from_proba(1 / (1 + np.exp(-n(torch.from_numpy(Xe)).double().numpy())), prior) for n in nets], axis=0)
        with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
            Lb = np.stack([a[e["scan_id"]].astype(np.float64) for e in es])
        S = np.stack([R.cusum_scores(0.5 * (Lb[i] + Lg[i]), R.K, R.CLIP) for i in range(len(es))]); Pf = S / (S + R.H)
        res[name] = (es, Pf)
    out = {}
    for name in ("synthD", "synthB"):
        es, Pf = res[name]; Pb = R.bagd_P(name, es)
        a, la = R.score(es, Pb); b, lb = R.score(es, Pf); sa = R.score(es, Pb, strict=True)[0]; sb = R.score(es, Pf, strict=True)[0]
        dt = [i for i, e in enumerate(es) if e["degradation_class"] == 3]
        out[name] = dict(bagD=a, fused=b, paired=R.paired(la, lb), strict_bagD=sa["mean"], strict_fused=sb["mean"],
                         double_tip_bagD=round(float(np.mean([la[i] for i in dt])), 1), double_tip_fused=round(float(np.mean([lb[i] for i in dt])), 1))
        if name == "synthD":
            eo, Po = res["obsDev"]; out[name]["obsDev_healthy"] = dict(bagD=R.healthy(eo, R.bagd_P("obsDev", eo), a["tau"]), fused=R.healthy(eo, Po, b["tau"]))
        print(name, json.dumps(out[name]), flush=True)
    (paths.RESULTS / "metrics" / "exp22_audit_fusion_headroom.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__" and "fusion" in sys.argv:
    fusion_headroom()
