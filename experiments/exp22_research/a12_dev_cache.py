"""A12: per-line evidence cache on development sets only (frozen bagD LLR + frozen GRU LLR, A10/A11 path).
Writes data/processed/exp22/a12_dev_<set>.npz with Lb, Lg (n_scans, 1024) and ids; entries come from the feature caches.
Never run on synthC, synthF, obsF, obsTest or official val."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
from hybrid_far_analysis import llrs  # noqa: E402
from src import paths  # noqa: E402
DEV = ("synthB", "synthD", "synthE", "obsDev", "obsE", "obsTrain", "train")
if __name__ == "__main__":
    for name in sys.argv[1:] or DEV:
        assert name in DEV, name
        es, Lb, Lg = llrs(name)
        np.savez(paths.DATA_PROCESSED / "exp22" / f"a12_dev_{name}.npz", Lb=Lb, Lg=Lg, ids=np.array([e["scan_id"] for e in es]))
        print(name, Lb.shape, flush=True)
