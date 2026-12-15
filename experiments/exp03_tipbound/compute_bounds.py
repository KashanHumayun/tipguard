"""Step 1: cache per-line one-sided tip bounds for all TRAIN scans (val never read).

cert[y]  = exp(official apparent_log_radius(line y))  (nm; nan = uninformative)
flank[y] = FlankBoundStream bound attached to line y (certifies row y - delay; nm; nan = uninformative)
Both use rows <= y only.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp03" / "bounds_train"


def one(e):
    paths.use_official_code()
    from evaluation.baseline import apparent_log_radius
    from src.features.tip_bounds import FlankBoundStream
    target = OUT / f"{e['scan_id']}.npz"
    if target.exists():
        return e["scan_id"], 0.0
    t0 = time.perf_counter()
    tr, re = load_scan("train", e["scan_id"])
    pitch = e["pixel_size_nm"]
    stream = FlankBoundStream(pitch)
    cert = np.empty(tr.shape[0]); flank = np.empty(tr.shape[0])
    for y in range(tr.shape[0]):
        t, r = np.array(tr[y]), np.array(re[y])
        cert[y] = np.exp(apparent_log_radius(t, r, pitch))
        flank[y] = stream.update(t, r)
    np.savez_compressed(target, cert=cert, flank=flank)
    return e["scan_id"], time.perf_counter() - t0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(one, labels("train")))
    secs = [s for _, s in res if s > 0]
    print(f"{len(res)} scans; mean {np.mean(secs) if secs else 0:.2f} s/scan")
