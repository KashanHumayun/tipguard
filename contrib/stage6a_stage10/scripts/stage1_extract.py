"""Extract causal features of the 150 training scans into cache/features/train/.

Reads only the gated input manifest, which holds no labels. Rows come through
the prediction-gated reader, so later rows are still encrypted while a row's
features are computed.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, data, features

CACHE = ROOT / "cache/features/train"
WORKERS = 4


def extract(entry):
    started = time.perf_counter()
    extractor = features.CausalFeatureExtractor(entry["pixel_size_nm"], entry["n_columns"])
    vectors, base = [], []
    for trace, retrace in data.stream_rows(entry):
        vectors.append(extractor.step(trace, retrace))
        base.append(extractor.base)
    seconds = time.perf_counter() - started
    target = CACHE / f"{entry['scan_id']}.npz"
    partial = target.with_name(target.name + ".partial")
    with open(partial, "wb") as stream:
        np.savez_compressed(stream, features=np.stack(vectors),
                            base=np.stack(base).astype(np.float32),
                            scan_id=entry["scan_id"], input_sha256=entry["sha256"],
                            config_hash=features.config_hash())
    os.replace(partial, target)
    return {"scan_id": entry["scan_id"], "pixel_size_nm": entry["pixel_size_nm"],
            "seconds": seconds}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    entries = data.input_entries()
    started = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(extract, [entries[s] for s in sorted(entries)]))
    index = {
        "config_hash": features.config_hash(), "config": features.CONFIG,
        "feature_names": features.FEATURE_NAMES, "base_names": features.BASE_NAMES,
        "n_scans": len(done), "workers": WORKERS, "wall_seconds": time.perf_counter() - started,
        "python": platform.python_version(), "numpy": np.__version__,
        "load_average_at_end": os.getloadavg(), "scans": done,
    }
    (CACHE.parent / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    seconds = np.array([d["seconds"] for d in done])
    print(f"{len(done)} scans, {len(features.FEATURE_NAMES)} features, "
          f"wall {index['wall_seconds']:.1f} s, per scan mean {seconds.mean():.1f} s")


if __name__ == "__main__":
    main()
