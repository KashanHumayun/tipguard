"""D3: supervised per-line evidence (HistGradientBoosting) -> log-likelihood-ratio CUSUM.
Outer folds = shared protocol; tau calibration uses NESTED out-of-fold scores (inner 4-fold
inside each outer training set) so training-fold clean peaks are not in-sample."""
import json
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from common import CFG, ENTRIES, cv_score, folds, line, paths, summarise, baseline_p
from d3_features import scan_matrix, line_labels, REF_END

D3 = CFG["D3"]
t0 = time.perf_counter()
X, Y = {}, {}
for e in ENTRIES:
    X[e["scan_id"]], names = scan_matrix(e)
    Y[e["scan_id"]] = line_labels(e)
print(f"matrices built in {time.perf_counter()-t0:.1f}s; {len(names)} inputs")


def fit(sids):
    Xs = np.vstack([X[s][Y[s] >= 0] for s in sids]); ys = np.concatenate([Y[s][Y[s] >= 0] for s in sids])
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                       l2_regularization=1.0, random_state=0)
    m.fit(Xs, ys)
    prior = ys.mean()
    return m, np.log(prior / (1 - prior))


def llr(model, prior_logit, sid):
    p = np.clip(model.predict_proba(X[sid])[:, 1], 1e-6, 1 - 1e-6)
    v = np.log(p / (1 - p)) - prior_logit
    v[:REF_END] = 0.0
    return np.clip(v, -D3["llr_clip"], D3["llr_clip"])


def cusum(v, k):
    S, out = 0.0, np.empty(v.size)
    for i, x in enumerate(v):
        S = max(0.0, S + x - k); out[i] = S
    return out


F = folds()
outer_llr, calib_llr = {}, {}
for f, (tr_idx, te_idx) in enumerate(F):
    tr = [ENTRIES[i]["scan_id"] for i in tr_idx]
    m, pl = fit(tr)
    for i in te_idx:
        outer_llr[ENTRIES[i]["scan_id"]] = llr(m, pl, ENTRIES[i]["scan_id"])
    # nested OOF on the outer training set (for tau calibration only)
    strata = [ENTRIES[i]["degradation_class"] * 10 + int(ENTRIES[i]["pixel_size_nm"]) for i in tr_idx]
    inner = StratifiedKFold(4, shuffle=True, random_state=CFG["seed"])
    for a, b in inner.split(tr_idx, strata):
        mi, pli = fit([tr[j] for j in a])
        for j in b:
            calib_llr[(f, tr[j])] = llr(mi, pli, tr[j])
    print(f"fold {f} done {time.perf_counter()-t0:.0f}s")

s0 = 5.0
results, best, traj = {}, None, {}
for k in D3["cusum_k"]:
    name = f"D3_hgb_k{k:g}"
    P = {s: (lambda S: S / (S + s0))(cusum(v, k)) for s, v in outer_llr.items()}
    C = {key: (lambda S: S / (S + s0))(cusum(v, k)) for key, v in calib_llr.items()}
    df = cv_score(lambda e, f, P=P: P[e["scan_id"]], calib_pfun=lambda e, f, C=C: C[(f, e["scan_id"])])
    results[name] = df; traj[name] = P
base = cv_score(lambda e, f: baseline_p(e["scan_id"]))
summary = {"official_baseline": summarise(base)}
summary.update({k: summarise(v, base) for k, v in results.items()})
for k, s in summary.items():
    print(line(k, s))
for k in results:
    s = summary[k]
    print(k, {c: (x["valid"], x["premature"], x["missed"], round(x["mean"])) for c, x in s["by_class"].items()},
          {p: (x["valid"], x["premature"], x["missed"], round(x["mean"]), round(x["FAR"], 2)) for p, x in s["by_pitch"].items()})
(paths.RESULTS / "metrics" / "exp03_cv_hgb.json").write_text(json.dumps(summary, indent=1))
np.savez_compressed(paths.DATA_PROCESSED / "exp03" / "d3_llr.npz", **{s: v.astype(np.float32) for s, v in outer_llr.items()})
np.savez_compressed(paths.DATA_PROCESSED / "exp03" / "d3_calib_llr.npz", **{f"{f}__{s}": v.astype(np.float32) for (f, s), v in calib_llr.items()})
# feature importance proxy not available for HGB without permutation; skipped
print(f"total {time.perf_counter()-t0:.0f}s")
