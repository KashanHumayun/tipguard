"""(a) Fit the D3 evidence model on ALL 150 train scans (deliverable only; no CV claims from it).
(b) Check streaming Detector == batch pipeline on 2 scans (same model).
(c) Official causality audit (harness.run_scan + audit_causality, decoy future rows) on 3 train scans.
(d) Measure ms/line on this machine (single process)."""
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from common import ENTRIES, paths
from d3_features import scan_matrix, line_labels, REF_END
from src.preprocessing.decode_cache import load_scan

paths.use_official_code()
from evaluation import harness  # noqa: E402

X, Y = {}, {}
for e in ENTRIES:
    X[e["scan_id"]], _ = scan_matrix(e); Y[e["scan_id"]] = line_labels(e)
Xs = np.vstack([X[s][Y[s] >= 0] for s in X]); ys = np.concatenate([Y[s][Y[s] >= 0] for s in X])
m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                   random_state=0).fit(Xs, ys)
prior = ys.mean()
from src.models.tipguard_d3 import MODEL_PATH, TipGuardD3  # noqa: E402
joblib.dump({"model": m, "prior_logit": float(np.log(prior / (1 - prior))), "trained_on": "all 150 train scans",
             "inputs": 35}, MODEL_PATH)
print("model saved", MODEL_PATH, "n_lines", len(ys), "prior", round(prior, 3))

picks = [next(e for e in ENTRIES if e["degradation_class"] == c and e["pixel_size_nm"] == p)
         for c, p in ((4, 1.0), (1, 5.0), (0, 1.0))]
for e in picks[:2]:
    tr, re = load_scan("train", e["scan_id"])
    det = TipGuardD3(e)
    t0 = time.perf_counter()
    ps = np.array([det.step(y, np.array(tr[y]), np.array(re[y]))[0] for y in range(1024)])
    ms = (time.perf_counter() - t0) / 1024 * 1e3
    pb = np.clip(m.predict_proba(X[e["scan_id"]])[:, 1], 1e-6, 1 - 1e-6)
    v = np.clip(np.log(pb / (1 - pb)) - np.log(prior / (1 - prior)), -6, 6); v[:REF_END] = 0
    S, pbat = 0.0, []
    for x in v:
        S = max(0.0, S + x - 3.0); pbat.append(S / (S + 5.0))
    print(f"{e['scan_id']} cls={e['degradation_class']} pitch={e['pixel_size_nm']}: stream==batch max|dp|={np.max(np.abs(ps - np.array(pbat))):.2e}, {ms:.2f} ms/line")

info_keys = ("scan_id", "pixel_size_nm", "fov_nm", "nominal_R0_nm", "nominal_alpha_deg", "sample_source", "sample_category")
for e in picks:
    tr, re = load_scan("train", e["scan_id"])
    tr, re = np.array(tr), np.array(re)
    info = harness.public_info(e, tr.shape)
    ref = harness.run_scan(TipGuardD3, tr, re, info)
    harness.audit_causality(TipGuardD3, tr, re, info, ref, cuts=[450], seed=20261215)
    print(f"causality audit PASSED on {e['scan_id']} (cut 450; decoy rows after cut)")
