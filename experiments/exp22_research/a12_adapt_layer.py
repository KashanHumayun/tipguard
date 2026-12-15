"""A12.1 Phase 4(b): fold-isolated logistic adaptation layer on official-train DEGRADED scans (labelled lines; clean
scans never used). Variants: [B, G] and [B, G, D-m], each with pixel-size (5 nm) interactions. Evidence = logit p -
logit(prior). Nested CV vs Fusion (per-fold tau from the other folds' clean scans); no-harm check of the all-fold layer
on synthB/D/E and obs healthy alarms."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
from a12_common import REF_END, line_labels  # noqa: E402
from a12_hybrid import fold_lat  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402


def design(B, G, es, variant):
    p5 = np.array([e["pixel_size_nm"] > 3 for e in es], float)[:, None] * np.ones_like(B)
    b, g = np.clip(B, -10, 10), np.clip(G, -10, 10)
    cols = [b, g, b * p5, g * p5, p5]
    if variant == "BGD":
        m = np.median((G - B)[:, :REF_END], 1)[:, None]
        dm = np.clip(G - B - m, -10, 10); cols += [dm, dm * p5]
    return np.stack(cols, -1)


def fit(X, es):
    lab = np.stack([line_labels(e) for e in es])
    msk = lab >= 0
    m = LogisticRegression(C=1.0, max_iter=2000).fit(X[msk], lab[msk])
    prior = float(lab[msk].mean())
    return m, prior


def ev(m, prior, X):
    z = m.decision_function(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2])
    return z - np.log(prior / (1 - prior))


es, B, G = C.load("train"); folds = cv_eval.fold_of(); ents = {e["scan_id"]: e for e in es}
res = {"cv": {}, "synth": {}, "obs_healthy": {}}
Pfus = C.cusum_P(0.5 * (B + G))
for variant in ("BG", "BGD"):
    X = design(B, G, es, variant)
    out = {False: {}, True: {}}; ref = {False: {}, True: {}}; coefs = {}
    for f in range(cv_eval.N_FOLDS):
        tr = [i for i, e in enumerate(es) if e["degradation_class"] > 0 and folds[e["scan_id"]] != f]
        m, prior = fit(X[tr], [es[i] for i in tr])
        coefs[f] = np.r_[m.coef_[0], m.intercept_].round(3).tolist()
        P = C.cusum_P(ev(m, prior, X))
        for strict in (False, True):
            out[strict].update(fold_lat(es, P, folds, f, strict)); ref[strict].update(fold_lat(es, Pfus, folds, f, strict))
    r = {"coefs_by_fold": coefs}
    for strict in (False, True):
        deg = [s for s in out[strict] if ents[s]["degradation_class"] > 0]
        r["strict" if strict else "m5"] = dict(mean=round(float(np.mean([out[strict][s][0] for s in deg])), 1),
                                               fusion=round(float(np.mean([ref[strict][s][0] for s in deg])), 1),
                                               paired=C.boot([out[strict][s][0] - ref[strict][s][0] for s in deg]),
                                               fa=int(sum(out[strict][s][1] for s in out[strict] if ents[s]["degradation_class"] == 0)),
                                               premature=sum(out[strict][s][1] == "premature" for s in deg), missed=sum(out[strict][s][1] == "missed" for s in deg),
                                               real_derived=round(float(np.mean([out[strict][s][0] for s in deg if ents[s]["sample_source"] != "analytic"])), 1),
                                               real_derived_fusion=round(float(np.mean([ref[strict][s][0] for s in deg if ents[s]["sample_source"] != "analytic"])), 1))
    res["cv"][variant] = r
    tr = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
    m, prior = fit(X[tr], [es[i] for i in tr])
    tauE = None; dl = []
    for n in ("synthB", "synthD", "synthE"):
        e2, B2, G2 = C.load(n); P = C.cusum_P(ev(m, prior, design(B2, G2, e2, variant))); Pf = C.cusum_P(0.5 * (B2 + G2))
        (a, la), (b, lb) = C.score(e2, P), C.score(e2, Pf)
        res["synth"].setdefault(variant, {})[n] = (round(a, 1), round(b, 1))
        dl += [la[i][0] - lb[i][0] for i in sorted(la)]
        if n == "synthE":
            tauE = (C.tau_of(e2, P), C.tau_of(e2, Pf))
    res["synth"][variant]["pooled_paired_vs_Fusion"] = C.boot(dl)
    h = [0, 0]
    for n in ("obsDev", "obsE", "obsTrain"):
        e2, B2, G2 = C.load(n)
        for j, P in enumerate((C.cusum_P(ev(m, prior, design(B2, G2, e2, variant))), C.cusum_P(0.5 * (B2 + G2)))):
            h[j] += int(sum(P[i].max() >= tauE[j] for i, e in enumerate(e2) if e["degradation_class"] == 0 and e.get("scenario") != "S0"))
    res["obs_healthy"][variant] = dict(layer=h[0], fusion=h[1])
    print(variant, "CV", json.dumps({k: v for k, v in r.items() if k != "coefs_by_fold"}), "synth", res["synth"][variant], "obsH", res["obs_healthy"][variant], flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_adapt_layer.json").write_text(json.dumps(res, indent=1))
