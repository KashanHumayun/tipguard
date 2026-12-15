"""Register exp03 finalists in the shared harness (src/evaluation/cv_eval.py) and save per-line p_deg.
ms_per_line: measured on the M5 (single process, other agents running concurrently -> upper-ish values):
cert 2.52 (1 nm) / 16.12 (5 nm), flank 1.50 / 1.13, exp01 features 3.09 / 2.61; D3 streaming total from
train_final_and_audit.py. Averages over the two pitches are reported."""
import sys

import numpy as np

from common import paths
from src.evaluation.cv_eval import evaluate, build_leaderboard

D3_MS = float(sys.argv[1]) if len(sys.argv) > 1 else None
CERT, FLANK, FEAT = (2.52 + 16.12) / 2, (1.50 + 1.13) / 2, (3.09 + 2.61) / 2
CFGP = "experiments/exp03_tipbound/config.json"
OUT = paths.DATA_PROCESSED / "exp03"

T1 = np.load(OUT / "cv_bounds_trajectories.npz")
T2 = np.load(OUT / "veto_ensemble_trajectories.npz")
L = np.load(OUT / "d3_llr.npz")


def from_npz(T, name):
    return {k.split("__", 1)[1]: T[k].astype(np.float64) for k in T.files if k.split("__", 1)[0] == name}


def d3(k):
    out = {}
    for s in L.files:
        S, p = 0.0, np.empty(1024)
        for y, x in enumerate(L[s].astype(np.float64)):
            S = max(0.0, S + x - k); p[y] = S / (S + 5.0)
        out[s] = p
    return out


finalists = {
    "exp03_D1_cert_cusum": (from_npz(T1, "D1_cert_A_perline"), CERT, False, "official certificate, fixed 0-102 reference, per-line CUSUM (setting A)"),
    "exp03_D2_flank_cusum": (from_npz(T1, "D2_flank_A_perline"), FLANK, False, "flank (2D-apex drop) bound, fixed reference, per-line CUSUM (A)"),
    "exp03_D2c_combined_cusum": (from_npz(T1, "D2c_combined_A_perline"), CERT + FLANK, False, "min(cert, flank) bound, fixed reference, per-line CUSUM (A)"),
    "exp03_D2c_veto_reset": (from_npz(T2, "D2c_A_veto_reset"), CERT + FLANK, False, "D2c + certificate veto (reset when bound <= R_veto) -- added variant, negative"),
    "exp03_D3_hgb_k1": (d3(1.0), D3_MS, True, "HGB per-line evidence -> LLR CUSUM k=1 (OOF outer-fold predictions)"),
    "exp03_D3_hgb_k2": (d3(2.0), D3_MS, True, "HGB per-line evidence -> LLR CUSUM k=2"),
    "exp03_D3_hgb_k3": (d3(3.0), D3_MS, True, "HGB per-line evidence -> LLR CUSUM k=3 (best mean latency in exp03 nested-tau CV)"),
    "exp03_D3_k3_veto_half": (from_npz(T2, "D3_k3_veto_half"), D3_MS, True, "D3 k=3 + certificate veto shrink 0.5 -- added variant, negative"),
    "exp03_D4_D3k3_or_baseline": (from_npz(T2, "D4_D3k3_or_baseline"), (D3_MS or 0) + 3.0, True, "OR ensemble of D3 k=3 and official baseline, per-fold tau-normalised"),
}
for name, (P, ms, trained, notes) in finalists.items():
    assert len(P) == 150, (name, len(P))
    np.savez_compressed(OUT / f"pdeg_{name}.npz", **{s: p.astype(np.float32) for s, p in P.items()})
    rep = evaluate(name, P, None, ms_per_line=None if ms is None else round(ms, 2), notes=notes, config_path=CFGP, trained=trained)
    a = rep["all"]
    print(f"{name:30s} {a} d={rep.get('delta_mean_latency_vs_baseline'):+.1f} {rep.get('delta_95ci')}")
print(build_leaderboard())
