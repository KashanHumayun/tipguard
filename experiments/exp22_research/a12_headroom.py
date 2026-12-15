"""A12 workstreams 1-4, analysis only (development data; no training). Writes results/metrics/exp22_a12_headroom.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
from a12_common import REF_END, line_labels  # noqa: E402
SYN = ("synthB", "synthD", "synthE")
res = {}
D = {n: C.load(n) for n in SYN}

import os
SKIP12 = os.environ.get("SKIP12") == "1"
if SKIP12:
    res = json.loads((C.paths.RESULTS / "metrics" / "exp22_a12_headroom_part12.json").read_text())
# ---- 1. per-scan oracle headroom (each detector at its own 5 % tau)
res.setdefault("oracle", {})
for n, (es, Lb, Lg) in ([] if SKIP12 else D.items()):
    dets = {"bagD": Lb, "GRU": Lg, "Fusion": 0.5 * (Lb + Lg)}
    lat = {k: C.score(es, C.cusum_P(v))[1] for k, v in dets.items()}
    idx = list(lat["bagD"])
    L = {k: np.array([lat[k][i][0] for i in idx]) for k in dets}
    pitch = np.array([es[i]["pixel_size_nm"] for i in idx]); cls = np.array([es[i]["degradation_class"] for i in idx])
    o3 = np.minimum.reduce([L[k] for k in dets]); o2 = np.minimum(L["bagD"], L["Fusion"])
    # realisable-by-pitch oracle (in-sample best detector per pitch group; optimistic)
    bp = {p: min(dets, key=lambda k: L[k][pitch == p].mean()) for p in (1.0, 5.0)}
    pp = np.array([L[bp[p]][j] for j, p in enumerate(pitch)])
    res["oracle"][n] = dict(mean={k: round(float(v.mean()), 1) for k, v in L.items()}, oracle3=round(float(o3.mean()), 1),
                            oracle_bagD_Fusion=round(float(o2.mean()), 1), best_by_pitch=bp, by_pitch_oracle=round(float(pp.mean()), 1),
                            by_class={str(c): {k: round(float(L[k][cls == c].mean()), 1) for k in dets} | {"oracle3": round(float(o3[cls == c].mean()), 1)} for c in (1, 2, 3, 4)},
                            by_pitch={str(p): {k: round(float(L[k][pitch == p].mean()), 1) for k in dets} for p in (1.0, 5.0)},
                            fusion_best_share=round(float(np.mean(L["Fusion"] <= np.minimum(L["bagD"], L["GRU"]))), 3))
    print("oracle", n, json.dumps(res["oracle"][n]), flush=True)

# ---- 2. pitch-dependent weights grid (w1 for 1 nm/px, w5 for 5 nm/px)
grid = (0.0, 0.25, 0.5, 0.75, 1.0)
res.setdefault("pitch_grid", {})
for n, (es, Lb, Lg) in ([] if SKIP12 else D.items()):
    pit = np.array([e["pixel_size_nm"] for e in es])[:, None]
    tab = {}
    for w1 in grid:
        for w5 in grid:
            w = np.where(pit == 1.0, w1, w5)
            P = C.cusum_P((1 - w) * Lb + w * Lg)
            tab[f"{w1},{w5}"] = (round(C.score(es, P)[0], 1), round(C.score(es, P, 0)[0], 1))
    res["pitch_grid"][n] = tab
pooled = {k: (round(np.mean([res["pitch_grid"][n][k][0] for n in SYN]), 1), round(np.mean([res["pitch_grid"][n][k][1] for n in SYN]), 1)) for k in res["pitch_grid"]["synthB"]}
res["pitch_grid_pooled_mean_of_sets"] = pooled
if not SKIP12:
    (C.paths.RESULTS / "metrics" / "exp22_a12_headroom_part12.json").write_text(json.dumps(res, indent=1))
print("pitch grid (5 %, strict) mean over sets; top 8:", sorted(pooled.items(), key=lambda kv: kv[1][0])[:8], "fusion 0.5,0.5:", pooled["0.5,0.5"], flush=True)

# ---- 3. long-run-covariance (Fisher) weights per pitch: w ∝ Σ^-1 δ
def fisher(es_list, Lb_list, Lg_list):
    out = {}
    for p in (1.0, 5.0):
        cm, dv, cl_lines = [], [], []
        for es, Lb, Lg in zip(es_list, Lb_list, Lg_list):
            for i, e in enumerate(es):
                if e["pixel_size_nm"] != p:
                    continue
                X = np.stack([np.clip(Lb[i], -5, 5), np.clip(Lg[i], -5, 5)], 1)
                if e["degradation_class"] == 0:
                    cm.append(X[REF_END:].mean(0)); cl_lines.append(X[REF_END:])
                else:
                    lab = line_labels(e)
                    if (lab == 1).sum() > 20:
                        dv.append(X[lab == 1].mean(0))
        cm, dv = np.array(cm), np.array(dv)
        mu0 = cm.mean(0); delta = dv.mean(0) - mu0
        Sig_scan = np.cov(cm.T) * (C.N - REF_END)              # between-scan (long-run) covariance of the line mean, per line
        Sig_line = np.cov(np.concatenate(cl_lines).T)        # i.i.d. per-line covariance (ignores persistence)
        w_lr = np.linalg.solve(Sig_scan, delta); w_iid = np.linalg.solve(Sig_line, delta)
        out[str(p)] = dict(delta=delta.round(3).tolist(), mu_clean=mu0.round(3).tolist(), sd_scanmean=np.sqrt(np.diag(np.cov(cm.T))).round(3).tolist(),
                           corr_scanmean=round(float(np.corrcoef(cm.T)[0, 1]), 3),
                           w_gru_longrun=round(float(w_lr[1] / w_lr.sum()), 3), w_gru_iid=round(float(w_iid[1] / w_iid.sum()), 3),
                           n_clean=len(cm), n_deg=len(dv))
    return out
res["fisher"] = {"est_B+D": fisher(*zip(*[D[n] for n in ("synthB", "synthD")])), "est_E": fisher(*zip(D["synthE"])),
                 "est_all": fisher(*zip(*[D[n] for n in SYN]))}
print("fisher", json.dumps(res["fisher"]), flush=True)

# ---- 4. reference-block reliability: does the guaranteed-clean block predict later clean-scan bias / peak?
res["refblock"] = {}
for n, (es, Lb, Lg) in D.items():
    cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
    Pf = C.cusum_P(0.5 * (Lb + Lg))
    r = {}
    for nm, L in (("bagD", Lb), ("GRU", Lg), ("diff", Lg - Lb)):
        ref = np.array([np.clip(L[i][40:REF_END], -5, 5).mean() for i in cl])
        post = np.array([np.clip(L[i][REF_END:], -5, 5).mean() for i in cl])
        r[nm] = dict(corr_ref_post=round(float(np.corrcoef(ref, post)[0, 1]), 3),
                     corr_ref_fusionpeak=round(float(np.corrcoef(ref, [Pf[i].max() for i in cl])[0, 1]), 3))
    # same for degraded scans: ref vs post-onset (to check a correction would not erase signal)
    dg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
    r["deg_ref_mean_GRU"] = round(float(np.mean([Lg[i][40:REF_END].mean() for i in dg])), 3)
    r["clean_ref_mean_GRU"] = round(float(np.mean([Lg[i][40:REF_END].mean() for i in cl])), 3)
    res["refblock"][n] = r
print("refblock", json.dumps(res["refblock"]), flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_headroom.json").write_text(json.dumps(res, indent=1))
