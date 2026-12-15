"""EXP22 R9: clean calibration set synthCal (preregistration A7/A7.1).
600 clean analytic scans = 2 pitches x 6 categories x 50, master seed 2026121670.
Used only to fit stratified clean-peak calibration; never for scoring.

  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/generate_synthCal.py
"""
import collections
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.preprocessing import synth
from src.preprocessing.decode_cache import labels

NAME, N_PER_CELL, MASTER = "synthCal", 50, 2026121670
CATS = ["bacteria", "beads", "circular_fibers", "grating", "linear_fibers", "pores"]
KEEP = ["height_trace", "height_retrace", "max_abs_D_per_line", "tip_radius_per_line"]


def plan():
    rng = np.random.default_rng(np.random.SeedSequence(MASTER))
    cells = []
    for pitch in (1.0, 5.0):
        for cat in CATS:
            cells.append([])
            for _ in range(N_PER_CELL):
                s1, s2, s3 = (int(x) for x in rng.integers(0, 2**63 - 1, size=3, dtype=np.int64))
                cells[-1].append(dict(kind=synth.CLASSES[0], category=cat, pitch=pitch, split=NAME,
                                      surface_seed=s1, tip_seed=s2, seed=s3))
    out = [q for grp in zip(*cells) for q in grp]  # round-robin over cells
    for j, q in enumerate(out):
        q["scan_id"], q["file"] = f"scan_{NAME}_{j:04d}", f"scan_{NAME}_{j:04d}.npz"
    return out


def main():
    p = plan()
    train = labels("train")
    used = {int(e[k]) for e in train + labels("val") for k in ("seed", "surface_seed", "tip_seed")}
    for mf in synth.SYNTH_DIR.glob("*/manifest_*.json"):
        if mf.parent.name == NAME:
            continue
        for m in json.loads(mf.read_text()):
            used |= {int(m[k]) for k in ("seed", "surface_seed", "tip_seed", "surface_seed2", "mask_seed") if m.get(k) is not None}
    assert not any(q[k] in used for q in p for k in ("seed", "surface_seed", "tip_seed")), "seed collision"
    out = synth.SYNTH_DIR / NAME
    out.mkdir(parents=True, exist_ok=True)
    metas, t0 = {}, time.perf_counter()
    with ProcessPoolExecutor(int(os.environ.get("GEN_WORKERS", 6))) as pool:
        for f in as_completed([pool.submit(synth.generate_one, (str(out), q, KEEP)) for q in p]):
            m = f.result(); metas[m["scan_id"]] = m
    (out / f"manifest_{NAME}.json").write_text(json.dumps([metas[s] for s in sorted(metas)], indent=0))
    print(f"{len(metas)} scans in {time.perf_counter() - t0:.0f}s; cells",
          collections.Counter((m["sample_category"], m["pixel_size_nm"]) for m in metas.values()), flush=True)


if __name__ == "__main__":
    main()
