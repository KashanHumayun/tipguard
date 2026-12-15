"""Cache per-line EXP09 input matrices for a scan set (re-runnable; skips done scans).

  PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py train synthA synthTrain
Sets: 'train' = official train (decoded cache; labels from manifest_train.json),
      'synth*' = data/processed/synth/<set>/ (per-scan .json metadata written by exp04).
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp09" / "feats"
SYNTH = paths.DATA_PROCESSED / "synth"


def entries(set_name):
    if set_name == "train":
        from src.preprocessing.decode_cache import labels
        return labels("train")
    d = SYNTH / set_name
    out = []
    for j in sorted(d.glob("scan_*.json")):
        if (d / (j.stem + ".npz")).exists():
            out.append(json.loads(j.read_text()))
    return out


def one(job):
    set_name, e = job
    from src.models.learned_detector import feature_matrix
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
    X = feature_matrix(np.array(tr), np.array(re), float(e["pixel_size_nm"]))
    dt = time.perf_counter() - t0
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, X=X.astype(np.float32), seconds=dt)
    tmp.rename(target)
    return dt


if __name__ == "__main__":
    for s in sys.argv[1:]:
        (OUT / s).mkdir(parents=True, exist_ok=True)
        es = entries(s)
        (OUT / s / "_entries.json").write_text(json.dumps(es))
        with ProcessPoolExecutor(int(__import__("os").environ.get("EXTRACT_WORKERS", 3))) as pool:
            secs = [x for x in pool.map(one, [(s, e) for e in es]) if x > 0]
        print(f"{s}: {len(es)} scans, newly extracted {len(secs)}, mean {np.mean(secs) if secs else 0:.2f} s/scan", flush=True)
