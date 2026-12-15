"""Exp02b: run causal ghost trackers on all TRAIN scans; save per-line trajectories.
Usage: .venv/bin/python -m experiments.exp02_hard_cases.run_trackers [--workers 3]"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src import paths
from src.preprocessing.decode_cache import labels, iter_lines
from src.features.ghost_features import GhostCorrelationTracker, PeakDropTipTracker

CONFIG = {"max_offset_nm": 65.0, "ref_lines": 103, "ewma_lines": 16.0,
          "peakdrop": {"max_peaks": 8, "min_prominence_nm": 0.5, "noise_factor": 4.0, "scale_floor_nm": 0.5}}
OUT = paths.DATA_PROCESSED / "exp02_trajectories"
KEYS = ("s_max", "s_top10", "s_pos")


def one(e):
    target = OUT / f"{e['scan_id']}.npz"
    if target.exists():
        return e["scan_id"], 0.0
    nx, p = 1024, e["pixel_size_nm"]
    corr = GhostCorrelationTracker(nx, p, max_offset_nm=CONFIG["max_offset_nm"], ref_lines=CONFIG["ref_lines"], ewma_lines=CONFIG["ewma_lines"])
    pd = PeakDropTipTracker(nx, p, max_offset_nm=CONFIG["max_offset_nm"], ref_lines=CONFIG["ref_lines"], ewma_lines=CONFIG["ewma_lines"], **CONFIG["peakdrop"])
    rec = {f"{n}_{k}": np.full(1024, np.nan) for n in ("corr", "pd") for k in KEYS}
    cell = {"corr": np.zeros((1024, 2), int), "pd": np.zeros((1024, 2), int)}
    t0 = time.perf_counter()
    for y, tr, re in iter_lines("train", e["scan_id"]):
        a, b = corr.step(tr, re), pd.step(tr, re)
        for k in KEYS:
            rec[f"corr_{k}"][y], rec[f"pd_{k}"][y] = a[k], b[k]
        cell["corr"][y] = a["m"], a["k"]
        cell["pd"][y] = b["v"], b["k"]
    sec = time.perf_counter() - t0
    np.savez(target, **rec, corr_cell=cell["corr"], pd_cell=cell["pd"], seconds=sec)
    return e["scan_id"], sec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (paths.PROJECT_ROOT / "experiments/exp02_hard_cases/config.json").write_text(json.dumps(CONFIG, indent=1))
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(one, labels("train")))
    secs = [s for _, s in res if s > 0]
    print(f"done {len(res)} scans; mean {np.mean(secs) if secs else 0:.1f} s/scan (both trackers)")
