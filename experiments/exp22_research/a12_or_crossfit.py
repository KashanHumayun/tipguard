"""A12: honest development estimate of maxqq by cross-fitting the quantile map (estimate on 2 synth sets, evaluate on
the 3rd), plus the Fusion-chart CUSUM drift k in {0.5, 1, 1.5, 2} (persistence argument), alone and inside maxqq."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
SYN = ("synthB", "synthD", "synthE")
D = {n: C.load(n) for n in SYN}
res = {}


def qq(pairs):
    pb = np.concatenate([a for a, _ in pairs]); pf = np.concatenate([b for _, b in pairs])
    q = np.linspace(0.5, 1.0, 101)
    xf, xb = np.quantile(pf, q), np.quantile(pb, q)
    xf = np.maximum.accumulate(xf + np.arange(xf.size) * 1e-12)
    return np.r_[0.0, xf, 1.0], np.r_[0.0, xb, 1.0]


for k in (0.5, 1.0, 1.5, 2.0):
    CH = {n: (C.cusum_P(Lb), C.cusum_P(0.5 * (Lb + Lg), k=k)) for n, (es, Lb, Lg) in D.items()}
    clp = {n: tuple(np.array([CH[n][j][i].max() for i, e in enumerate(D[n][0]) if e["degradation_class"] == 0]) for j in (0, 1)) for n in SYN}
    row, d_all = {}, []
    for n in SYN:
        es = D[n][0]
        xf, xb = qq([clp[m] for m in SYN if m != n])
        Pq = np.maximum(CH[n][0], np.interp(CH[n][1], xf, xb))
        mq, lq = C.score(es, Pq); sq = C.score(es, Pq, 0)[0]
        mf, lf = C.score(es, C.cusum_P(0.5 * (D[n][1] + D[n][2]))); sf = C.score(es, C.cusum_P(0.5 * (D[n][1] + D[n][2])), 0)[0]
        mk, _ = C.score(es, CH[n][1]); sk = C.score(es, CH[n][1], 0)[0]
        row[n] = dict(maxqq_cf=(round(mq, 1), round(sq, 1)), fusion_k=(round(mk, 1), round(sk, 1)), fusion=(round(mf, 1), round(sf, 1)))
        d_all += [lq[i][0] - lf[i][0] for i in sorted(lq)]
    row["pooled_maxqq_cf_minus_fusion"] = C.boot(d_all)
    res[str(k)] = row
    print("k", k, json.dumps(row), flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_or_crossfit.json").write_text(json.dumps(res, indent=1))
