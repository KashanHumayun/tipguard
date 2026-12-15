"""Re-register D3 in the shared harness with NESTED tau (coordinator fix after exp08 audit).
Calibration peaks for outer fold f = max p_deg of each training-fold clean scan, computed from
d3_calib_llr.npz (inner 4-fold OOF LLRs, keys '<fold>__<scan_id>'), never from models that saw fold f."""
import json
import numpy as np

from src import paths
from src.evaluation.cv_eval import evaluate, build_leaderboard, fold_of
from src.preprocessing.decode_cache import labels

OUT = paths.DATA_PROCESSED / "exp03"
L, C = np.load(OUT / "d3_llr.npz"), np.load(OUT / "d3_calib_llr.npz")
CLEAN = {e["scan_id"] for e in labels("train") if e["degradation_class"] == 0}
MS = json.loads((paths.RESULTS / "metrics/leaderboard/exp03_D3_hgb_k2.json").read_text()).get("ms_per_line")


def cusum_p(llr, k, s0=5.0):
    S, p = 0.0, np.empty(llr.size)
    for y, x in enumerate(llr.astype(np.float64)):
        S = max(0.0, S + x - k); p[y] = S / (S + s0)
    return p


for k in (1.0, 2.0, 3.0):
    P = {s: cusum_p(L[s], k) for s in L.files}
    calib = {f: [] for f in range(5)}
    for key in C.files:
        f, sid = key.split("__", 1)
        if sid in CLEAN:
            calib[int(f)].append(float(cusum_p(C[key], k).max()))
    assert all(len(v) == 24 for v in calib.values()), {f: len(v) for f, v in calib.items()}
    rep = evaluate(f"exp03_D3_hgb_k{int(k)}", P, None, ms_per_line=MS, trained=True, calib_peaks_by_fold=calib,
                   config_path="experiments/exp03_tipbound/config.json",
                   notes=f"HGB per-line evidence -> LLR CUSUM k={k:g}; nested tau (inner 4-fold OOF calibration)")
    a = rep["all"]
    print(f"k={k:g}: FA {a['n_false_alarms']}/30 {a['valid']}/{a['premature']}/{a['missed']} "
          f"mean {a['latency_mean']:.1f} med {a['latency_median']:.1f} delta {rep['delta_mean_latency_vs_baseline']:+.1f} {rep['delta_95ci']}")
print(build_leaderboard())
