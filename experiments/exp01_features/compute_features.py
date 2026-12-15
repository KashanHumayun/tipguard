"""Compute per-line features for every TRAIN scan and cache them (causal per row)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import paths
from src.preprocessing.decode_cache import labels, load_scan
from src.features.line_features import FEATURE_NAMES, image_features

OUT = paths.DATA_PROCESSED / "features" / "train"

def one(e):
    t, r = load_scan("train", e["scan_id"])
    F = image_features(np.asarray(t), np.asarray(r), e["pixel_size_nm"])
    np.savez(OUT / f"{e['scan_id']}.npz", F=F.astype(np.float32), names=np.array(FEATURE_NAMES))
    return e["scan_id"]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(3) as pool:
        n = len(list(pool.map(one, labels("train"))))
    print(f"{n} scans, {time.perf_counter()-t0:.1f}s")
