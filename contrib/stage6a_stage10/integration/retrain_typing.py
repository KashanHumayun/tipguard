"""Retrain the descriptors-only typing model on the COMBINED detector's evidence streams.

PROPOSED, NOT EVALUATED. Needs the official package, scikit-learn and your bundle.
  PYTHONPATH=<tipguard root>:<this contribution> python integration/retrain_typing.py \
      --bundle data/processed/final/tipguard_bagD.pkl --tau <calibrated> --entropy <new integer> \
      --out typing_combined.json [--surfaces-per-cell 30] [--workers 4]
Full size is 30 surfaces per family x pitch, 4 scans each (1440 scans).
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integration.combined import CombinedDetector   # noqa: E402  (first: sets up the official code path)
from src.models.tipguard import load_bundle         # noqa: E402
import stage10_common as K                          # noqa: E402
import stage10_train as T                           # noqa: E402

METHOD = "geo_shift_bounded"


def job(args):
    surface_spec, bundle_path, tau = args
    surface, rows = K.make_surface(surface_spec), []
    bundle = load_bundle(bundle_path)
    for scan in surface_spec["scans"]:
        trace, retrace, _ = K.simulate(surface_spec, scan, surface)
        det = CombinedDetector(K.info(surface_spec["pitch"], surface_spec["surface_id"]), bundle)
        ev = K.C.RowEvidence(surface_spec["pitch"])
        p = np.empty(len(trace))
        for y, (a, b) in enumerate(zip(trace, retrace)):
            p[y] = det.step(y, a, b)[0]
            ev.step(a, b)
        k = K.C.change_point(p, ev.G, tau, METHOD)
        if k >= 0:
            rows.append({"class": scan["class"], "features": {METHOD: {"x": K.C.descriptors(ev, k).tolist(), "mix": {"1024": [0.25] * 4}}}})
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--bundle", required=True)
    a.add_argument("--tau", type=float, required=True)
    a.add_argument("--entropy", type=int, required=True, help="new seed; must differ from 6202612150010")
    a.add_argument("--out", required=True)
    a.add_argument("--surfaces-per-cell", type=int, default=30)
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    if args.entropy == K.SPEC["synthetic"]["entropy"]:
        raise SystemExit("use a new entropy value")
    K.SPEC["synthetic"]["entropy"] = args.entropy
    K.SPEC["synthetic"]["surfaces_per_cell"]["train"] = args.surfaces_per_cell
    jobs = [(s, args.bundle, args.tau) for s in K.design("train")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]
    counts = {c: sum(r["class"] == c for r in rows) for c in range(1, 5)}
    print("alarmed training scans per class:", counts)
    if min(counts.values()) == 0:
        raise SystemExit("a class has no alarmed scan; use more surfaces")
    spec = T.fit(rows, METHOD, "hgb_desc")
    Path(args.out).write_text(json.dumps({"change_point": METHOD, "model_name": "hgb_desc", "model": spec}) + "\n")
