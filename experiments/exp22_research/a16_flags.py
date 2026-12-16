"""A16 step 0: RowExtension (frozen) flags per row for dev sets, one fresh instance per scan, streamed row by row
(parent score 0.0; the flags do not depend on it). Output data/processed/exp22/rowext_flags_<set>.npz (ids, flags N x 1024 x 3,
seconds per scan, error per scan). No synthC/F, obsF/Test or val."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "rowext"))
from a15_seam_support import raw  # noqa: E402
from src import paths  # noqa: E402
import json  # noqa: E402


def job(arg):
    name, sid, pitch = arg
    from row_extension import RowExtension
    t, r = raw(name, sid)
    F = np.zeros((t.shape[0], 3), bool)
    t0 = time.perf_counter()
    try:
        m = RowExtension(float(pitch))
        for y in range(t.shape[0]):
            m.step(y, t[y], r[y], 0.0); F[y] = m.flags
        err = ""
    except ValueError as e:
        err = str(e)
    return F, time.perf_counter() - t0, err


def main():
    for name in sys.argv[1:]:
        with np.load(paths.DATA_PROCESSED / "exp22" / f"a12_dev_{name}.npz") as a:
            ids = [str(v) for v in a["ids"]]
        ents = {e["scan_id"]: e for e in json.loads((paths.DATA_PROCESSED / "exp09" / "feats" / name / "_entries.json").read_text())}
        with ProcessPoolExecutor(3) as pool:
            res = list(pool.map(job, [(name, s, ents[s]["pixel_size_nm"]) for s in ids], chunksize=2))
        F = np.stack([x[0] for x in res]); sec = np.array([x[1] for x in res]); errs = [x[2] for x in res]
        np.savez_compressed(paths.DATA_PROCESSED / "exp22" / f"rowext_flags_{name}.npz", ids=np.array(ids), flags=F, seconds=sec, errors=np.array(errs))
        print(name, F.shape, "errors", sum(bool(e) for e in errs), "sec/scan median %.2f max %.2f" % (np.median(sec), sec.max()),
              "scans flagged (any row)", int(F.any((1, 2)).sum()), flush=True)


if __name__ == "__main__":
    main()
