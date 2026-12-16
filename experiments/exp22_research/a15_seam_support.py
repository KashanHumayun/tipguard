"""A15 step 0: Seam40 raw support R(y) per scan line (own vectorised implementation of the frozen rule), for the dev
sets only, in the a12_dev_<set>.npz scan order. Streaming equality against the frozen Seam40 class is checked on the
first 3 scans of each set. Output data/processed/exp22/seam40_support_<set>.npz (ids, support). No synthC/F, obsF/Test, val."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "seam40")); sys.path.insert(0, str(HERE.parents[1]))
from src import paths  # noqa: E402
SETS = ("train", "synthB", "synthD", "synthE", "obsDev", "obsE", "obsTrain")


def raw(name, sid):
    if name == "train":
        from src.preprocessing.decode_cache import load_scan
        t, r = load_scan("train", sid)
        return np.array(t), np.array(r)
    with np.load(paths.DATA_PROCESSED / "synth" / name / f"{sid}.npz") as a:
        return np.array(a["height_trace"]), np.array(a["height_retrace"])


def support(t, r):
    t = np.asarray(t, np.float32); r = np.asarray(r, np.float32)
    off = np.median(t - r, axis=1, keepdims=True)
    h = np.minimum(t - 0.5 * off, r + 0.5 * off).astype(np.float64)
    d = np.diff(h, axis=0); d = d - np.median(d, axis=1, keepdims=True)      # d[i] = h[i+1] - h[i]
    out = np.zeros(t.shape[0])
    for y in range(105, t.shape[0]):                                          # slopes ending at rows y-4..y -> d[y-5..y-1]
        a, b, j, c, e = d[y - 5], d[y - 4], d[y - 3], d[y - 2], d[y - 1]
        bound = np.maximum.reduce([np.abs(a), np.abs(b), np.abs(c), np.abs(e)])
        out[y] = np.clip(j - 1.25 * bound - 0.2, 0.0, 1.0).sum()
    return out


def job(arg):
    name, sid, check = arg
    t, r = raw(name, sid)
    s = support(t, r)
    dev = None
    if check:
        from seam40 import Seam40
        g = Seam40(); ss = []
        for y in range(t.shape[0]):
            g.step(y, t[y], r[y], 0.0); ss.append(g.support)
        dev = float(np.max(np.abs(np.array(ss) - s)))
    return s, dev


def main():
    for name in (sys.argv[1:] or SETS):
        with np.load(paths.DATA_PROCESSED / "exp22" / f"a12_dev_{name}.npz") as a:
            ids = [str(v) for v in a["ids"]]
        with ProcessPoolExecutor(3) as pool:
            res = list(pool.map(job, [(name, s, i < 3) for i, s in enumerate(ids)], chunksize=4))
        S = np.stack([r[0] for r in res]); devs = [r[1] for r in res if r[1] is not None]
        assert max(devs) <= 1e-9, devs
        np.savez(paths.DATA_PROCESSED / "exp22" / f"seam40_support_{name}.npz", ids=np.array(ids), support=S)
        print(name, S.shape, "stream-vs-batch max", max(devs), "max R", float(S.max()), "frac scans R>=40", float((S.max(1) >= 40).mean()), flush=True)


if __name__ == "__main__":
    main()
