"""Added variants: certificate veto (D2c, D3) and D4 OR-ensemble with the official baseline."""
import json
import math

import numpy as np

from common import CFG, ENTRIES, baseline_p, cv_score, folds, line, load_bounds, paths, summarise
from src.models.tipbound_cusum import BoundCusum
from src.preprocessing.decode_cache import labels
from src.evaluation.cv_eval import fold_of

V = CFG["veto_variants"]; A = CFG["D1_D2_settings"]["A_perline"]; common = CFG["D1_D2_settings"]["common"]
pitch = {e["scan_id"]: e["pixel_size_nm"] for e in ENTRIES}
bounds = {e["scan_id"]: load_bounds(e["scan_id"])["combined"] for e in ENTRIES}
rveto = lambda sid: V["R_veto_nm"]["1" if pitch[sid] < 3 else "5"]
s0 = 5.0


def bound_veto(sid, shrink):
    det = BoundCusum(window=A["window"], q=A["q"], ref_q=A["ref_q"], margin=A["margin_log"], clip=A["clip"],
                     ref_end=common["ref_end"], k_min=common["k_min"])
    out = np.empty(1024)
    for y, b in enumerate(bounds[sid]):
        det.update(y, b)
        if y >= common["ref_end"] and np.isfinite(b) and b <= rveto(sid):
            det.S *= shrink
        out[y] = det.S
    return out / (out + s0)


def llr_veto(v, sid, k, shrink):
    S, out = 0.0, np.empty(v.size)
    b = bounds[sid]
    for y, x in enumerate(v):
        S = max(0.0, S + x - k)
        if y >= common["ref_end"] and np.isfinite(b[y]) and b[y] <= rveto(sid):
            S *= shrink
        out[y] = S
    return out / (out + s0)


def llr_plain(v, k):
    S, out = 0.0, np.empty(v.size)
    for y, x in enumerate(v):
        S = max(0.0, S + x - k); out[y] = S
    return out / (out + s0)


L = np.load(paths.DATA_PROCESSED / "exp03" / "d3_llr.npz")
LC = np.load(paths.DATA_PROCESSED / "exp03" / "d3_calib_llr.npz")
outer = {s: L[s].astype(float) for s in L.files}
calib = {(int(k.split("__")[0]), k.split("__")[1]): LC[k].astype(float) for k in LC.files}

results, P = {}, {}
for name, shrink in (("D2c_A_veto_reset", 0.0), ("D2c_A_veto_half", 0.5)):
    P[name] = {s: bound_veto(s, shrink) for s in bounds}
    results[name] = cv_score(lambda e, f, Q=P[name]: Q[e["scan_id"]])
P["D3_k3_veto_half"] = {s: llr_veto(v, s, 3.0, 0.5) for s, v in outer.items()}
Cv = {key: llr_veto(v, key[1], 3.0, 0.5) for key, v in calib.items()}
results["D3_k3_veto_half"] = cv_score(lambda e, f: P["D3_k3_veto_half"][e["scan_id"]], calib_pfun=lambda e, f: Cv[(f, e["scan_id"])])

# D4: OR-ensemble of D3 k=3 and the baseline, normalised per fold by each part's own tau
from evaluation import metrics
P3 = {s: llr_plain(v, 3.0) for s, v in outer.items()}
C3 = {key: llr_plain(v, 3.0) for key, v in calib.items()}
F = folds()
taus = {}
for f, (tr, te) in enumerate(F):
    clean = [ENTRIES[i]["scan_id"] for i in tr if ENTRIES[i]["degradation_class"] == 0]
    taus[f] = (metrics.calibrate_threshold([C3[(f, s)].max() for s in clean], 0.05),
               metrics.calibrate_threshold([baseline_p(s).max() for s in clean], 0.05))
def d4(sid, f, d3):
    t3, tb = taus[f]; x = np.maximum(d3 / t3, baseline_p(sid) / tb); return x / (1 + x)
fo = fold_of()
P["D4_D3k3_or_baseline"] = {s: d4(s, fo[s], P3[s]) for s in P3}
results["D4_D3k3_or_baseline"] = cv_score(lambda e, f: P["D4_D3k3_or_baseline"][e["scan_id"]],
                                          calib_pfun=lambda e, f: d4(e["scan_id"], f, C3[(f, e["scan_id"])]))
base = cv_score(lambda e, f: baseline_p(e["scan_id"]))
summary = {k: summarise(v, base) for k, v in results.items()}
for k, s in summary.items():
    print(line(k, s))
    print("   ", {c: (x["valid"], x["premature"], x["missed"], round(x["mean"])) for c, x in s["by_class"].items()},
          {p: (x["valid"], x["premature"], x["missed"], round(x["mean"]), round(x["FAR"], 2)) for p, x in s["by_pitch"].items()})
(paths.RESULTS / "metrics" / "exp03_cv_veto_ensemble.json").write_text(json.dumps(summary, indent=1))
np.savez_compressed(paths.DATA_PROCESSED / "exp03" / "veto_ensemble_trajectories.npz",
                    **{f"{n}__{s}": p.astype(np.float32) for n, d in P.items() for s, p in d.items()})
