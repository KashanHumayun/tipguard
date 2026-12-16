"""A18 step 0: DT2 (frozen, streaming dt2.DT2.step) flags per row for dev sets; one fresh instance per scan; parent score 0
(DT1 flags do not depend on it). Output data/processed/exp22/dt1_flags_<set>.npz (ids, flags N x 1024 x 2, seconds, errors)."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "dt2"))
from a15_seam_support import raw  # noqa: E402
from src import paths  # noqa: E402


def job(arg):
    name, sid, pitch = arg
    from dt2 import DT2 as DT1
    t, r = raw(name, sid)
    F = np.zeros((t.shape[0], 2), bool); ts = np.zeros(t.shape[0])
    err = ""
    try:
        m = DT1(float(pitch))
        for y in range(t.shape[0]):
            t0 = time.perf_counter(); m.step(y, t[y], r[y], 0.0); ts[y] = time.perf_counter() - t0; F[y] = m.flags
    except ValueError as e:
        err = str(e)
    return F, ts, err


def main():
    for name in sys.argv[1:]:
        with np.load(paths.DATA_PROCESSED / "exp22" / f"a12_dev_{name}.npz") as a:
            ids = [str(v) for v in a["ids"]]
        ents = {e["scan_id"]: e for e in json.loads((paths.DATA_PROCESSED / "exp09" / "feats" / name / "_entries.json").read_text())}
        with ProcessPoolExecutor(6) as pool:
            res = list(pool.map(job, [(name, s, ents[s]["pixel_size_nm"]) for s in ids], chunksize=2))
        F = np.stack([x[0] for x in res]); T = np.stack([x[1] for x in res]); errs = [x[2] for x in res]
        np.savez_compressed(paths.DATA_PROCESSED / "exp22" / f"dt2_flags_{name}.npz", ids=np.array(ids), flags=F, line_seconds=T, errors=np.array(errs))
        print(name, F.shape, "errors", sum(bool(e) for e in errs), "ms/line median %.2f p99 %.2f max %.1f" % (np.median(T) * 1e3, np.percentile(T, 99) * 1e3, T.max() * 1e3),
              "scans flagged", int(F.any((1, 2)).sum()), "by flag", F.any(1).sum(0).tolist(), flush=True)


if __name__ == "__main__":
    main()
