"""EXP21: freeze the final TipGuard detector (bagD, EXP20) and verify the online implementation.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python experiments/exp21_freeze/freeze.py

1. Bundle the 9 variant-D members (data/processed/exp18/modelD_seed*.pkl) with k = 1 (selected on synthB in
   EXP20), clip = 5, s0 = 10 -> data/processed/final/tipguard_bagD.pkl (git-ignored; rebuild with this script).
2. Online vs offline: run TipGuardDetector line by line through the official harness on official-train scans
   (both pitches) and compare p_deg with the offline (cached-feature) computation.
3. Official causality audit (harness.audit_causality) on the same scans.
4. Wall time per line of the online detector on this machine.
Official val is not used.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
sys.path.insert(0, str(ROOT / "experiments" / "exp20_selection"))
from src import paths  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
import obs_eval as O  # noqa: E402
from select_and_compare import P_of, llr_stream  # noqa: E402

paths.use_official_code()
from evaluation import harness  # noqa: E402

FINAL = paths.DATA_PROCESSED / "final"
FINAL.mkdir(parents=True, exist_ok=True)


def main():
    mem, _ = O.members("bagD")
    assert len(mem) == 9
    k = float(json.loads((paths.RESULTS / "metrics" / "exp20_selection.json").read_text())["candidates"]["bagD"]["selected_k"])
    assert k == 1.0, k  # value selected on synthB in EXP20
    bundle = dict(members=mem, k=k, clip=5.0, s0=10.0, name="tipguard_bagD",
                  provenance="EXP18 variant D members (seeds 0-8), k selected on synthB (EXP20)")
    (FINAL / "tipguard_bagD.pkl").write_bytes(pickle.dumps(bundle))
    factory = TipGuardDetector.factory(bundle)
    ents = {e["scan_id"]: e for e in labels("train")}
    es_t, X_t = O.load("train")
    out = {}
    for sid in ("scan_train_010", "scan_train_038", "scan_train_005", "scan_train_032"):
        e = ents[sid]
        off = P_of(llr_stream(mem, {sid: X_t[sid]}), 1.0)[sid]
        tr, re = (np.array(a) for a in load_scan("train", sid))
        info = harness.public_info(e, tr.shape)
        t0 = time.perf_counter()
        res = harness.run_scan(factory, tr, re, info)
        secs = time.perf_counter() - t0
        diff = float(np.max(np.abs(res["p_deg"] - off)))
        cuts = [300, 600]
        harness.audit_causality(factory, tr, re, info, res, cuts, seed=20261215)
        out[sid] = dict(pitch=e["pixel_size_nm"], seconds=secs, ms_per_line=secs / 1024 * 1e3,
                        max_abs_diff_online_vs_offline=diff, audit_cuts=cuts, audit="passed")
        print(sid, out[sid], flush=True)
        assert diff < 1e-6, diff
    (paths.RESULTS / "metrics" / "exp21_freeze.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
