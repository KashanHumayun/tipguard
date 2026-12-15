"""Decode official *practice* .afmr containers (public key) into a local .npy cache.

The cache holds whole images for convenience. Detectors and features must still
consume them strictly line by line (use `iter_lines`) -- the cache is NOT a licence
to use future rows. Only the TRAIN split is cached by default; val stays untouched.

Usage:  .venv/bin/python -m src.preprocessing.decode_cache --split train --workers 4
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src import paths

CACHE = paths.DATA_PROCESSED / "decoded"


def cache_dir(split):
    return CACHE / split


def _decode(job):
    split, entry = job
    paths.use_official_code()
    from evaluation.row_container import open_rows

    target = cache_dir(split) / f"{entry['scan_id']}.npy"
    if target.exists():
        return entry["scan_id"]
    gated = paths.GATED_TRAIN if split == "train" else paths.GATED_VAL
    out = np.empty((2, entry["n_lines"], entry["n_columns"]), np.float32)
    dummy = np.array([1.0, 0, 0, 0, 0])
    with open_rows(gated / entry["file"], entry) as rows:
        for _ in range(entry["n_lines"]):
            y, tr, re = rows.next_line()
            out[0, y], out[1, y] = tr, re
            rows.submit(y, (0.0, dummy))
    tmp = target.with_suffix(".tmp.npy")
    np.save(tmp, out)
    tmp.rename(target)
    return entry["scan_id"]


def load_scan(split, scan_id):
    """Return (trace, retrace) float32 arrays of shape (Ny, Nx), memory-mapped."""
    arr = np.load(cache_dir(split) / f"{scan_id}.npy", mmap_mode="r")
    return arr[0], arr[1]


def iter_lines(split, scan_id):
    """Yield (y, trace_row, retrace_row) in scan order as read-only copies."""
    trace, retrace = load_scan(split, scan_id)
    for y in range(trace.shape[0]):
        t, r = np.array(trace[y]), np.array(retrace[y])
        t.flags.writeable = r.flags.writeable = False
        yield y, t, r


def labels(split):
    p = paths.LABELS_TRAIN if split == "train" else paths.LABELS_VAL
    return json.loads(p.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    gated = paths.GATED_TRAIN if a.split == "train" else paths.GATED_VAL
    entries = json.loads((gated / "manifest.json").read_text())
    cache_dir(a.split).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        done = list(pool.map(_decode, [(a.split, e) for e in entries]))
    print(f"decoded {len(done)} {a.split} scans into {cache_dir(a.split)}")


if __name__ == "__main__":
    main()
