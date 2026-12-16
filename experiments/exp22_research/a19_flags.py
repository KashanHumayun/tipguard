"""A19 flags: old DT2, N1 (both per row, any of slow/fast) and E1 (batch replay) for one dev set, using ONLY the GPT package
modules (sys.path = package dirs) and numpy file reads. Row order = our a12_dev_<set>.npz ids.
Usage: python -I a19_flags.py <PKG_DIR> <set> [workers]"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
PKG = Path(sys.argv[1]); DP = Path("/Users/kashanhumayun/Documents/tipguard-research/data/processed")
sys.path[:0] = [str(PKG)]


def load(name, sid):
    if name == "train":
        a = np.load(DP / "decoded" / "train" / f"{sid}.npy"); return np.array(a[0]), np.array(a[1])
    with np.load(DP / "synth" / name / f"{sid}.npz") as a:
        return np.array(a["height_trace"]), np.array(a["height_retrace"])


def job(arg):
    sys.path[:0] = [str(Path(sys.argv[1]))]
    from inspect_addons import quick_check
    from stream_demo import flag_replay
    from e1 import E1Model
    name, sid, p = arg
    t, r = load(name, sid)
    old, new, _ = quick_check(t, r, int(p))
    return old.any(1), new.any(1), flag_replay(t, r, int(p), E1Model())


if __name__ == "__main__":
    name = sys.argv[2]; w = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    with np.load(DP / "exp22" / f"a12_dev_{name}.npz") as a:
        ids = [str(v) for v in a["ids"]]
    ents = {e["scan_id"]: e for e in json.loads((DP / "exp09" / "feats" / name / "_entries.json").read_text())}
    with ProcessPoolExecutor(w) as pool:
        R = list(pool.map(job, [(name, s, ents[s]["pixel_size_nm"]) for s in ids], chunksize=4))
    dt2, n1, e1 = (np.stack([x[k] for x in R]) for k in range(3))
    out = DP / "exp22" / f"a19_flags_{name}.npz"
    np.savez_compressed(out, ids=np.array(ids), dt2=dt2, n1=n1, e1=e1)
    cl = [i for i, s in enumerate(ids) if ents[s]["degradation_class"] == 0]
    print(name, "n", len(ids), "| scans with flag: dt2", int(dt2.any(1).sum()), "n1", int(n1.any(1).sum()), "e1", int(e1.any(1).sum()),
          "| CLEAN scans with flag: dt2", int(dt2[cl].any(1).sum()), "n1", int(n1[cl].any(1).sum()), "e1", int(e1[cl].any(1).sum()), "of", len(cl), flush=True)
