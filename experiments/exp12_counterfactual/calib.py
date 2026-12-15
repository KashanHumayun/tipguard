"""tau_synth for exp09 and baseline from synthA clean scans (n=20, FAR target 5%)."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import *  # noqa

FE = paths.DATA_PROCESSED / "exp09" / "feats" / "synthA"


def one(e):
    sid = e["scan_id"]
    X = np.load(FE / f"{sid}.npz")["X"]
    with np.load(paths.DATA_PROCESSED / "synth" / "synthA" / f"{sid}.npz") as a:
        tr, re = a["height_trace"], a["height_retrace"]
    return float(exp09_p(X).max()), float(baseline_p(tr, re, float(e["pixel_size_nm"])).max())


if __name__ == "__main__":
    es = [e for e in json.loads((FE / "_entries.json").read_text()) if e["degradation_class"] == 0]
    with ProcessPoolExecutor(3) as pool:
        r = list(pool.map(one, es))
    pk9, pkb = [x[0] for x in r], [x[1] for x in r]
    out = dict(n_clean=len(es), tau_exp09=metrics.calibrate_threshold(pk9, 0.05),
               tau_base=metrics.calibrate_threshold(pkb, 0.05), peaks_exp09=pk9, peaks_base=pkb)
    (OUT / "tau.json").write_text(json.dumps(out, indent=1))
    print({k: out[k] for k in ("n_clean", "tau_exp09", "tau_base")})
