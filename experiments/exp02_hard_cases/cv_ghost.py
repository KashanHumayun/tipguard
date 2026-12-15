"""Exp02f: put the ghost scores through the shared CV harness (src/evaluation/cv_eval.py).

No training: the scores are untrained causal statistics (fixed config in config.json).
p_deg = 1 - exp(-max(s, 0) / 5), NaN (reference period) -> 0. The transform is monotone,
so per-fold tau outcomes equal thresholding s directly.
Saves per-line p_deg for all 150 train scans to data/processed/exp02/pdeg_<name>.npz.
"""
import time
import numpy as np
from src import paths
from src.preprocessing.decode_cache import labels, iter_lines
from src.evaluation.cv_eval import evaluate, build_leaderboard
from src.features.ghost_features import GhostCorrelationTracker, PeakDropTipTracker

TRAJ = paths.DATA_PROCESSED / "exp02_trajectories"
OUT = paths.DATA_PROCESSED / "exp02"
CFG = "experiments/exp02_hard_cases/config.json"
METHODS = {"exp02_ghost_corr_pos": "corr_s_pos", "exp02_ghost_corr_max": "corr_s_max",
           "exp02_peakdrop_tipbound_pos": "pd_s_pos"}


def to_p(s):
    s = np.nan_to_num(np.asarray(s, np.float64), nan=0.0, neginf=0.0, posinf=50.0)
    return 1.0 - np.exp(-np.clip(s, 0, None) / 5.0)


def time_tracker(cls, kwargs, n=2):
    out = {}
    for pitch in (1.0, 5.0):
        es = [e for e in labels("train") if e["pixel_size_nm"] == pitch][:n]
        tot = 0.0
        for e in es:
            t = cls(1024, pitch, **kwargs)
            t0 = time.perf_counter()
            for _, tr, re in iter_lines("train", e["scan_id"]):
                t.step(tr, re)
            tot += time.perf_counter() - t0
        out[pitch] = tot / (n * 1024) * 1e3
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    common = dict(max_offset_nm=65.0, ref_lines=103, ewma_lines=16.0)
    ms_corr = time_tracker(GhostCorrelationTracker, common)
    ms_pd = time_tracker(PeakDropTipTracker, {**common, "max_peaks": 8, "min_prominence_nm": 0.5,
                                              "noise_factor": 4.0, "scale_floor_nm": 0.5})
    print("ms/line corr", ms_corr, "peakdrop", ms_pd)
    L = labels("train")
    for method, key in METHODS.items():
        p = {e["scan_id"]: to_p(np.load(TRAJ / f"{e['scan_id']}.npz")[key]) for e in L}
        np.savez(OUT / f"pdeg_{method}.npz", **p)
        ms = ms_corr if key.startswith("corr") else ms_pd
        rep = evaluate(method, p, None, ms_per_line=float(np.mean(list(ms.values()))),
                       notes=(f"exp02 untrained causal ghost score '{key}' (self-referenced on lines 0-102, EWMA 16). "
                              f"SPECIALISED double-tip/debris signal; weak on blunting/fracture. ms/line by pitch {ms}. "
                              "No class output."), config_path=CFG, trained=False)
        a, bc = rep["all"], rep["by_class"]
        print(f"{method}: FA {a['n_false_alarms']}/{a['n_clean']} V/P/M {a['valid']}/{a['premature']}/{a['missed']} "
              f"mean {a['latency_mean']:.1f} med {a['latency_median']:.1f} | dt {bc['double_tip']['valid']}/{bc['double_tip']['premature']}/{bc['double_tip']['missed']} "
              f"mean {bc['double_tip']['latency_mean']:.0f} | debris {bc['debris']['valid']}/{bc['debris']['premature']}/{bc['debris']['missed']} "
              f"mean {bc['debris']['latency_mean']:.0f} | Δ {rep['delta_mean_latency_vs_baseline']:+.1f} {rep['delta_95ci']}")
    print(build_leaderboard())
