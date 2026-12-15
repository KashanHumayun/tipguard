"""A12.2 gate test: do large positive GRU residuals D = G - B separate degradation from healthy outliers, across all
development sets (synthB, synthD, synthE, obsDev, obsE)? Criterion fixed in the preregistration before running."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
from a12_common import REF_END  # noqa: E402
SETS = ("synthB", "synthD", "synthE", "obsDev", "obsE")
EDGES = [-np.inf, -2, -1, 0, 1, 2, 3, 4, np.inf]
res = {}
for n in SETS:
    es, B, G = C.load(n); D = G - B
    Pf = C.cusum_P(0.5 * (B + G))
    clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
    pk = np.array([Pf[i].max() for i in clean]); thr = np.quantile(pk, 0.9)
    outl = [i for i, p in zip(clean, pk) if p >= thr]
    deg = []
    for i, e in enumerate(es):
        fo = e.get("first_observable_line")
        if e["degradation_class"] > 0 and fo is not None and 0 <= fo < C.N:
            deg.append((i, max(fo, e["onset_line"], REF_END)))
    deg = [(i, s) for i, s in deg if s < C.N - 5]
    lines_deg = np.concatenate([D[i, s:] for i, s in deg]); lines_out = np.concatenate([D[i, REF_END:] for i in outl])
    lines_cl = np.concatenate([D[i, REF_END:] for i in clean])
    h = lambda x: np.histogram(x, EDGES)[0] / x.size + 1e-6  # noqa: E731
    llr_out = np.log(h(lines_deg) / h(lines_out)); llr_cl = np.log(h(lines_deg) / h(lines_cl))
    exc = lambda i, s: float(np.mean(D[i, s:] > 2))  # noqa: E731
    q95 = lambda i, s: float(np.quantile(D[i, s:], 0.95))  # noqa: E731
    yd = [exc(i, s) for i, s in deg]; yo = [exc(i, REF_END) for i in outl]
    auc_exc = roc_auc_score([1] * len(yd) + [0] * len(yo), yd + yo)
    auc_q95 = roc_auc_score([1] * len(deg) + [0] * len(outl), [q95(i, s) for i, s in deg] + [q95(i, REF_END) for i in outl])
    by_cls = {}
    for c in (1, 2, 3, 4):
        dc = [(i, s) for i, s in deg if es[i]["degradation_class"] == c]
        if len(dc) >= 5:
            by_cls[c] = round(float(roc_auc_score([1] * len(dc) + [0] * len(outl), [exc(i, s) for i, s in dc] + yo)), 3)
    crit_b = float(llr_out[6] - llr_out[3])          # bin [3,4) minus bin [0,1)
    res[n] = dict(n_deg=len(deg), n_outliers=len(outl), auc_exceed2=round(float(auc_exc), 3), auc_q95=round(float(auc_q95), 3),
                  auc_exceed2_by_class=by_cls, llr_vs_outliers_by_bin=llr_out.round(2).tolist(), llr_vs_clean_by_bin=llr_cl.round(2).tolist(),
                  crit_a_pass=bool(auc_exc >= 0.70), crit_b=round(crit_b, 2), crit_b_pass=bool(crit_b >= 1.0),
                  outlier_line_frac_D_gt2=round(float(np.mean(lines_out > 2)), 3), deg_line_frac_D_gt2=round(float(np.mean(lines_deg > 2)), 3),
                  clean_line_frac_D_gt2=round(float(np.mean(lines_cl > 2)), 3))
    print(n, res[n], flush=True)
res["generalises"] = bool(all(res[n]["crit_a_pass"] and res[n]["crit_b_pass"] for n in SETS))
res["bins"] = ["<-2", "[-2,-1)", "[-1,0)", "[0,1)", "[1,2)", "[2,3)", "[3,4)", ">=4"]
print("GENERALISES:", res["generalises"], flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_residual_test.json").write_text(json.dumps(res, indent=1))
