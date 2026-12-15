"""EXP20: a larger synthetic SELECTION set (synthB) for choosing CUSUM k, replacing synthA (100 scans, 20 clean),
whose k selection proved non-monotone/unreliable in exp18 (bagD synthA mean 174/194/154 at k = 0/1/2).
Pre-declared before looking at any synthB result: 500 scans, class x pitch balanced (50 per cell -> 100 clean),
standard analytic scenes (same generator and category weights as synthA/synthTrain), master seed 2026121520.

  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp20_selection/generate_synthB.py
  EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py synthB
"""
import collections
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from src import paths
from src.preprocessing import synth
from src.preprocessing.decode_cache import labels

NAME, N_PER_CELL, MASTER = "synthB", 50, 2026121520
KEEP = ["height_trace", "height_retrace", "max_abs_D_per_line", "tip_radius_per_line"]


def main():
    train = labels("train")
    weights = collections.Counter(e["sample_category"] for e in train if e["sample_source"] == "analytic")
    plan = synth.plan_set(NAME, N_PER_CELL, MASTER, dict(weights), interleave=True)
    used = {int(e[k]) for e in train + labels("val") for k in ("seed", "surface_seed", "tip_seed")}
    for mf in synth.SYNTH_DIR.glob("*/manifest_*.json"):
        if mf.parent.name == NAME:
            continue
        for m in json.loads(mf.read_text()):
            used |= {int(m[k]) for k in ("seed", "surface_seed", "tip_seed", "surface_seed2", "mask_seed") if m.get(k) is not None}
    plan12 = paths.DATA_PROCESSED / "exp12" / "plan.json"
    if plan12.exists():
        txt = plan12.read_text()
        assert not any(str(p[k]) in txt for p in plan for k in ("seed", "surface_seed", "tip_seed")), "collision with exp12 plan"
    assert not any(p[k] in used for p in plan for k in ("seed", "surface_seed", "tip_seed")), "seed collision"
    out = synth.SYNTH_DIR / NAME
    out.mkdir(parents=True, exist_ok=True)
    metas, t0 = {}, time.perf_counter()
    with ProcessPoolExecutor(7) as pool:
        futs = [pool.submit(synth.generate_one, (str(out), p, KEEP)) for p in plan]
        for f in as_completed(futs):
            m = f.result(); metas[m["scan_id"]] = m
    (out / f"manifest_{NAME}.json").write_text(json.dumps([metas[s] for s in sorted(metas)], indent=0))
    print(f"{len(metas)} scans in {time.perf_counter() - t0:.0f}s; classes",
          collections.Counter(m["degradation_class"] for m in metas.values()))


if __name__ == "__main__":
    main()
