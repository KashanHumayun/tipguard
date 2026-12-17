"""Simulate one split, run Stage 6A on it, store streams and classification features.
Usage: stage10_generate.py train|selection|audit   (audit only after the freeze)."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import stage10_common as K


def job(s):
    surface = K.make_surface(s)
    rows = []
    for scan in s["scans"]:
        scan_id = f"{s['surface_id']}_c{scan['class']}"
        trace, retrace, meta = K.simulate(s, scan, surface)
        p, q, ev = K.record(trace, retrace, K.info(s["pitch"], scan_id))
        target = K.RUNS / s["split"]
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / f"{scan_id}.npz", p=p, q=q, G=ev.G)
        rows.append({"scan_id": scan_id, "surface_id": s["surface_id"], "family": s["family"], "pitch": s["pitch"],
                     "class": scan["class"], "onset": meta["onset_line"], "tip_params": meta["tip_params"],
                     "alarm": K.C.first_alarm(p, K.TAU), "features": K.features_of(p, q, ev, K.TAU),
                     "final_mix": K.C.conditional_mix(q[-1:])[0].tolist(),
                     "surface_sha256": K.sha(surface), "trace_sha256": K.sha(trace), "retrace_sha256": K.sha(retrace),
                     "p_sha256": K.sha(p)})
    return rows


if __name__ == "__main__":
    split = sys.argv[1]
    if split == "audit" and not K.FROZEN.exists():
        raise SystemExit("the audit set is generated only after the classifier is frozen")
    specs = K.design(split)
    t0 = time.time()
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(job, specs) for r in part]
    K.dump(K.ROOT / f"reports/stage10_{split}.json", {"split": split, "seconds": time.time() - t0, "design": specs, "scans": rows})
    deg = [r for r in rows if r["class"]]
    print(split, len(rows), "scans", round(time.time() - t0), "s; degraded alarmed", sum(r["alarm"] >= 0 for r in deg), "/", len(deg),
          "; clean alarmed", sum(r["alarm"] >= 0 for r in rows if not r["class"]))
