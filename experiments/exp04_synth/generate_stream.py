"""Generate a large set incrementally: manifest_<name>.json is rewritten as scans finish
(sorted by scan_id), so downstream learners can start consuming early. Resumable.
    PYTHONPATH=. .venv/bin/python experiments/exp04_synth/generate_stream.py synthTrain
"""
import collections
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src import paths
from src.preprocessing import synth
from src.preprocessing.decode_cache import labels


def main():
    name = sys.argv[1]
    cfg = json.loads((paths.PROJECT_ROOT / "experiments/exp04_synth/config.json").read_text())["sets"][name]
    train = labels("train")
    weights = collections.Counter(e["sample_category"] for e in train if e["sample_source"] == "analytic")
    plan = synth.plan_set(name, cfg["n_per_class_pitch"], cfg["master_seed"], dict(weights),
                          interleave=cfg.get("interleave", False))
    # disjointness vs official seeds (val manifest SEEDS only; no val scans are read)
    used = {int(e[k]) for e in train + labels("val") for k in ("seed", "surface_seed", "tip_seed")}
    for other in ("synthA",):
        mf = synth.SYNTH_DIR / other / f"manifest_{other}.json"
        if mf.exists():
            used |= {int(m[k]) for m in json.loads(mf.read_text()) for k in ("seed", "surface_seed", "tip_seed")}
    assert not any(p[k] in used for p in plan for k in ("seed", "surface_seed", "tip_seed")), "seed collision"
    out = synth.SYNTH_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / f"manifest_{name}.json"
    metas, t0 = {}, time.perf_counter()
    with ProcessPoolExecutor(3) as pool:
        futs = [pool.submit(synth.generate_one, (str(out), p, cfg.get("keep"))) for p in plan]
        for k, f in enumerate(as_completed(futs), 1):
            m = f.result()
            metas[m["scan_id"]] = m
            if k % 10 == 0 or k == len(plan):
                tmp = manifest.with_suffix(".tmp")
                tmp.write_text(json.dumps([metas[s] for s in sorted(metas)], indent=0))
                tmp.replace(manifest)
            if k in (100, 300, 600) or k == len(plan):
                g = np.array([x["generation_seconds"] for x in metas.values()])
                print(f"{k} scans, wall {time.perf_counter() - t0:.0f}s, per-scan mean {g.mean():.2f}s", flush=True)


if __name__ == "__main__":
    main()
