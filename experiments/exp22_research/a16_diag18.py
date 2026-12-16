"""A16 diagnostic (user request): regression on the 18 non-analytic official-train scans. Separates direct detection changes
(Ext evaluated at PS40's own per-fold tau) from threshold recalibration (Ext tau vs PS40 tau); identifies the first
extension flag (jump/bead/blur) behind each changed trigger; per-fold taus; paired differences by source. No tuning."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import a12_common as C  # noqa: E402
from a16_eval import dets  # noqa: E402  (module-level evaluation guarded below)
from src.evaluation import cv_eval  # noqa: E402
NAMES = ("jump", "bead", "blur")
es, F, D = dets("train")
fo = cv_eval.fold_of()
cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
taus = {k: {} for k in D}
for k, P in D.items():
    for f in range(cv_eval.N_FOLDS):
        taus[k][f] = C.metrics.calibrate_threshold(sorted((float(P[i].max()) for i in cl if fo[es[i]["scan_id"]] != f), reverse=True), 0.05)


def trig(P, tau):
    h = np.flatnonzero(P >= tau)
    return int(h[0]) if h.size else -1


rows = []
for i, e in enumerate(es):
    if e["degradation_class"] == 0:
        continue
    f = fo[e["scan_id"]]; on = e["onset_line"]
    tp, te, td = trig(D["PS40"][i], taus["PS40"][f]), trig(D["Ext"][i], taus["Ext"][f]), trig(D["Ext"][i], taus["PS40"][f])
    lp, le, ld = (C.metrics.latency(t, on, C.N) for t in (tp, te, td))
    first = {n: (int(np.flatnonzero(F[i][:, j])[0]) if F[i][:, j].any() else -1) for j, n in enumerate(NAMES)}
    cause = None
    if te != tp and te >= 0 and D["Ext"][i][te] > D["PS40"][i][te]:
        cause = [n for j, n in enumerate(NAMES) if F[i][te, j]]
    rows.append(dict(scan_id=e["scan_id"], source=e.get("sample_source"), cls=e["degradation_class"], pitch=e["pixel_size_nm"], fold=f, onset=on,
                     trig_PS40=tp, trig_Ext=te, trig_Ext_at_PS40_tau=td, lat_PS40=lp, lat_Ext=le, lat_Ext_at_PS40_tau=ld,
                     d_total=le[0] - lp[0], d_direct=ld[0] - lp[0], d_recal=le[0] - ld[0], first_flag_line=first, flag_at_trigger=cause))
out = dict(per_fold_tau={k: {f: round(v, 6) for f, v in t.items()} for k, t in taus.items()},
           tau_identical_PS40_vs_Ext=all(taus["PS40"][f] == taus["Ext"][f] for f in range(cv_eval.N_FOLDS)),
           clean_scans_with_any_flag=int(sum(F[i].any() for i in cl)))
for src in sorted({r["source"] for r in rows}):
    rs = [r for r in rows if r["source"] == src]
    d = np.array([r["d_total"] for r in rs])
    out.setdefault("by_source", {})[src] = dict(n_degraded=len(rs), mean_PS40=round(np.mean([r["lat_PS40"][0] for r in rs]), 1), mean_Ext=round(np.mean([r["lat_Ext"][0] for r in rs]), 1),
                                                paired_mean=round(float(d.mean()), 2), paired_ci=C.boot(d, n=4000, seed=2026121722)[1] if len(rs) > 2 else None,
                                                direct_sum=int(sum(r["d_direct"] for r in rs)), recal_sum=int(sum(r["d_recal"] for r in rs)),
                                                improved_tied_worse=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())])
out["changed_scans"] = [r for r in rows if r["d_total"] != 0 or r["trig_Ext"] != r["trig_PS40"]]
out["non_analytic_flagged_scans"] = [dict(scan_id=r["scan_id"], source=r["source"], cls=r["cls"], pitch=r["pitch"], onset=r["onset"], first_flag_line=r["first_flag_line"])
                                     for r in rows if r["source"] != "analytic" and any(v >= 0 for v in r["first_flag_line"].values())]
print(json.dumps(out, indent=1, default=float))
(C.paths.RESULTS / "metrics" / "exp22_a16_diag18.json").write_text(json.dumps(out, indent=1, default=float))
