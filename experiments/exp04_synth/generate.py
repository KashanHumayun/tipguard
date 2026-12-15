"""Generate a synthetic set. Usage:
    PYTHONPATH=. .venv/bin/python experiments/exp04_synth/generate.py synthA
"""
import collections
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src import paths
from src.preprocessing import synth
from src.preprocessing.decode_cache import labels


def main():
    name = sys.argv[1]
    cfg = json.loads((paths.PROJECT_ROOT / "experiments/exp04_synth/config.json").read_text())["sets"][name]
    train = labels("train")
    weights = collections.Counter(e["sample_category"] for e in train if e["sample_source"] == "analytic")
    plan = synth.plan_set(name, cfg["n_per_class_pitch"], cfg["master_seed"], dict(weights))
    used = {int(e[k]) for e in train + labels("val") for k in ("seed", "surface_seed", "tip_seed")}
    assert not any(p[k] in used for p in plan for k in ("seed", "surface_seed", "tip_seed")), "seed collision"
    out = synth.SYNTH_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with ProcessPoolExecutor(3) as pool:
        metas = list(pool.map(synth.generate_one, [(str(out), p) for p in plan]))
    (out / f"manifest_{name}.json").write_text(json.dumps(metas, indent=1))
    g = np.array([m["generation_seconds"] for m in metas])
    print(f"{name}: {len(metas)} scans in {time.perf_counter() - t:.0f}s wall; per scan mean {g.mean():.2f}s, max {g.max():.1f}s")
    print("classes x pitch:", collections.Counter((m["degradation_class"], m["pixel_size_nm"]) for m in metas))
    print("categories:", collections.Counter(m["sample_category"] for m in metas))
    print("unobservable:", [(m["scan_id"], m["degradation_class"]) for m in metas if m["degradation_class"] > 0 and m["first_observable_line"] < 0])


if __name__ == "__main__":
    main()
