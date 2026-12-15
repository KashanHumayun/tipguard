"""A12.1 Phase 1: mechanism audit of D(t) = G(t) - B(t) (development data: synthB, synthD, synthE)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
from a12_common import REF_END  # noqa: E402
SYN = ("synthB", "synthD", "synthE")


def stats(x):
    x = np.asarray(x, float)
    if x.size < 5:
        return None
    med = np.median(x); mad = 1.4826 * np.median(np.abs(x - med))
    t = np.arange(x.size)
    slope = np.polyfit(t, x, 1)[0] * 100
    ac = np.corrcoef(x[:-1], x[1:])[0, 1] if x.std() > 0 else 0.0
    pos = x > 0
    run, best = 0, 0
    for v in pos:
        run = run + 1 if v else 0; best = max(best, run)
    return dict(median=med, mad=mad, slope_per100=slope, lag1=ac, frac_pos=pos.mean(), longest_pos_run=best)


rows = []
for n in SYN:
    es, Lb, Lg = C.load(n)
    D = Lg - Lb
    Pb, Pf = C.cusum_P(Lb), C.cusum_P(0.5 * (Lb + Lg))
    tb, tf = C.tau_of(es, Pb), C.tau_of(es, Pf)
    lb, lf = C.latencies(es, Pb, tb), C.latencies(es, Pf, tf)
    for i, e in enumerate(es):
        c = e["degradation_class"]
        if c == 0:
            grp = "extreme_clean" if Pf[i].max() >= tf else "ordinary_clean"
            region = D[i, REF_END:]
        elif c == 3 and lf[i][1] == "valid" and lb[i][1] != "valid":
            grp = "double_recovered_by_fusion"
            fo = e.get("first_observable_line") or e["onset_line"]
            region = D[i, max(fo, e["onset_line"], REF_END):]
        elif c == 3:
            grp = "double_other"
            fo = e.get("first_observable_line") or e["onset_line"]
            region = D[i, max(fo, e["onset_line"], REF_END):] if fo is not None and fo >= 0 else D[i, max(e["onset_line"], REF_END):]
        else:
            continue
        pre = D[i, :REF_END]
        rows.append(dict(set=n, grp=grp, prefix=stats(pre), prefix20=stats(D[i, 20:REF_END]), region=stats(region),
                         gru_only_extreme=bool(c == 0 and Pf[i].max() >= tf and Pb[i].max() < tb),
                         peak_f=float(Pf[i].max()), peak_b=float(Pb[i].max()),
                         prefixB=float(np.median(Lb[i, :REF_END])), prefixG=float(np.median(Lg[i, :REF_END])),
                         postB=float(np.median(Lb[i, REF_END:])), postG=float(np.median(Lg[i, REF_END:]))))
res = {"groups": {}}
for g in ("ordinary_clean", "extreme_clean", "double_recovered_by_fusion", "double_other"):
    R = [r for r in rows if r["grp"] == g and r["region"] is not None]
    res["groups"][g] = dict(n=len(R), **{f"{w}_{k}": round(float(np.median([r[w][k] for r in R])), 3)
                                          for w in ("prefix", "region") for k in R[0]["region"]})
    if g == "extreme_clean":
        res["groups"][g]["n_gru_only"] = int(sum(r["gru_only_extreme"] for r in R))
cl = [r for r in rows if r["grp"] in ("ordinary_clean", "extreme_clean")]
y = np.array([r["grp"] == "extreme_clean" for r in cl])
pred = {}
for w in ("prefix", "prefix20"):
    for k in ("median", "mad", "slope_per100", "lag1", "frac_pos", "longest_pos_run"):
        v = np.array([r[w][k] for r in cl])
        pred[f"{w}_{k}"] = dict(auc_extreme=round(float(roc_auc_score(y, v)), 3),
                                rho_post_median=round(float(spearmanr(v, [r["region"]["median"] for r in cl])[0]), 3),
                                rho_inflation=round(float(spearmanr(v, [r["peak_f"] - r["peak_b"] for r in cl])[0]), 3),
                                rho_fusion_peak=round(float(spearmanr(v, [r["peak_f"] for r in cl])[0]), 3))
for nm, key, post in (("prefixB_median", "prefixB", "postB"), ("prefixG_median", "prefixG", "postG")):
    v = np.array([r[key] for r in cl])
    pred[nm] = dict(auc_extreme=round(float(roc_auc_score(y, v)), 3), rho_own_post=round(float(spearmanr(v, [r[post] for r in cl])[0]), 3),
                    rho_fusion_peak=round(float(spearmanr(v, [r["peak_f"] for r in cl])[0]), 3))
res["prefix_prediction_clean"] = pred
for g, v in res["groups"].items():
    print(g, v, flush=True)
for k, v in pred.items():
    print(k, v, flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_cfar_audit.json").write_text(json.dumps(res, indent=1))
