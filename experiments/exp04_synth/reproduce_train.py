"""Regenerate every ANALYTIC train scan from its manifest; compare bit-for-bit with the
decoded official scan; save ground truth to data/processed/synth/train_truth/; validate
our first_observable_line / max_abs_D_nm definition against the manifest.
Run: PYTHONPATH=. .venv/bin/python experiments/exp04_synth/reproduce_train.py
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src import paths
from src.preprocessing import synth
from src.preprocessing.decode_cache import labels, load_scan

OUT = synth.SYNTH_DIR / "train_truth"


def job(e):
    t = time.perf_counter()
    arrays, meta = synth.reproduce_manifest_entry(e)
    sim_s = time.perf_counter() - t
    tr, re = load_scan("train", e["scan_id"])
    d_tr = float(np.abs(arrays["height_trace"] - tr).max())
    d_re = float(np.abs(arrays["height_retrace"] - re).max())
    keep = {k: arrays[k] for k in ("true_surface", "tip_radius_per_line", "ideal", "max_abs_D_per_line", "tip_kernel_pre", "tip_kernel_post")}
    synth.save(OUT, e["scan_id"], keep)
    return dict(scan_id=e["scan_id"], cls=e["degradation_class"], pitch=e["pixel_size_nm"], category=e["sample_category"],
                max_abs_diff_trace=d_tr, max_abs_diff_retrace=d_re, sim_seconds=sim_s,
                fo_manifest=e["first_observable_line"], fo_ours=meta["first_observable_line"],
                dmax_manifest=e["max_abs_D_nm"], dmax_ours=meta["max_abs_D_nm"],
                resample_count=e["resample_count"])


if __name__ == "__main__":
    ents = [e for e in labels("train") if e["sample_source"] == "analytic"]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(job, ents))
    exact = sum(r["max_abs_diff_trace"] == 0 and r["max_abs_diff_retrace"] == 0 for r in rows)
    fo_ok = sum(r["fo_manifest"] == r["fo_ours"] for r in rows)
    dm_ok = sum(abs(r["dmax_manifest"] - r["dmax_ours"]) < 1e-4 for r in rows)
    summ = dict(n_analytic=len(rows), bit_exact=exact, first_observable_match=fo_ok, max_abs_D_match=dm_ok,
                sim_seconds_mean=float(np.mean([r["sim_seconds"] for r in rows])),
                sim_seconds_max=float(np.max([r["sim_seconds"] for r in rows])), rows=rows)
    (paths.RESULTS / "metrics" / "exp04_reproduce_train.json").write_text(json.dumps(summ, indent=1))
    print({k: v for k, v in summ.items() if k != "rows"})
    for r in rows:
        if not (r["max_abs_diff_trace"] == 0 and r["fo_manifest"] == r["fo_ours"]):
            print("mismatch", r)
