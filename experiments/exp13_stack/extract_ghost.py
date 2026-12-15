"""Cache ghost per-line features -> data/processed/exp13/ghost/<set>/<scan_id>.npz (G, seconds).
  PYTHONPATH=. .venv/bin/python experiments/exp13_stack/extract_ghost.py train synthA synthTrain
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from src import paths  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp13" / "ghost"
SYNTH = paths.DATA_PROCESSED / "synth"
FEATS = paths.DATA_PROCESSED / "exp09" / "feats"


def one(job):
    import json
    from ghost_stack import ghost_features
    set_name, e = job
    target = OUT / set_name / f"{e['scan_id']}.npz"
    if target.exists():
        return 0.0
    if set_name == "train":
        from src.preprocessing.decode_cache import load_scan
        tr, re = load_scan("train", e["scan_id"])
    else:
        with np.load(SYNTH / set_name / f"{e['scan_id']}.npz") as a:
            tr, re = a["height_trace"], a["height_retrace"]
    t0 = time.perf_counter()
    G = ghost_features(np.array(tr), np.array(re), float(e["pixel_size_nm"]))
    dt = time.perf_counter() - t0
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, G=G.astype(np.float32), seconds=dt)
    tmp.rename(target)
    return dt


if __name__ == "__main__":
    import json
    for s in sys.argv[1:]:
        (OUT / s).mkdir(parents=True, exist_ok=True)
        es = json.loads((FEATS / s / "_entries.json").read_text())
        with ProcessPoolExecutor(3) as pool:
            secs = [x for x in pool.map(one, [(s, e) for e in es], chunksize=2) if x > 0]
        print(f"{s}: {len(es)} scans, new {len(secs)}, mean {np.mean(secs) if secs else 0:.1f} s/scan", flush=True)
