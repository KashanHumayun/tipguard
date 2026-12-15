"""R2 step 1: cache the frozen bagD per-line evidence x_y (mean member LLR, before clip/CUSUM) per scan.

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r2_cache.py synthB train obsTrain obsTest
Writes data/processed/exp22/llr_<set>.npz (one array per scan_id). synthC is cached only at final evaluation.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
import obs_eval as O  # noqa: E402
from src import paths  # noqa: E402
from src.models.learned_detector import llr_from_proba  # noqa: E402
from src.models.tipguard import load_bundle  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp22"


def main(sets):
    B = load_bundle(paths.DATA_PROCESSED / "final" / "tipguard_bagD.pkl")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sets:
        assert name not in ("synthC", "synthF", "obsF") or "--final" in sys.argv, "sealed set: final evaluation only"
        es, X = O.load(name)
        L = {s: np.mean([llr_from_proba(m.predict_proba(x)[:, 1], prior) for m, prior in B["members"]], axis=0) for s, x in X.items()}
        np.savez(OUT / f"llr_{name}.npz", **L)
        print(name, len(L), flush=True)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
