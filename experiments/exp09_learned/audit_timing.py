"""EXP09: official causality audit + online runtime of LearnedDetector on official train scans."""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
from src.models.learned_detector import LearnedDetector  # noqa: E402

paths.use_official_code()
from evaluation import harness  # noqa: E402

M = pickle.loads((paths.DATA_PROCESSED / "exp09" / "model_full.pkl").read_bytes())
factory = LearnedDetector.factory(M["model"], M["params"])
ents = {e["scan_id"]: e for e in labels("train")}
ref = np.load(paths.DATA_PROCESSED / "exp09" / "pdeg_exp09_synth_hgb.npz")
out = {}
for sid in ("scan_train_010", "scan_train_038", "scan_train_005"):
    e = ents[sid]
    tr, re = (np.array(a) for a in load_scan("train", sid))
    info = harness.public_info(e, tr.shape)
    t0 = time.perf_counter()
    res = harness.run_scan(factory, tr, re, info)
    secs = time.perf_counter() - t0
    same = float(np.max(np.abs(res["p_deg"] - ref[sid])))
    cuts = [300, 600]
    harness.audit_causality(factory, tr, re, info, res, cuts, seed=20261215)
    out[sid] = dict(pitch=e["pixel_size_nm"], seconds=secs, ms_per_line=secs / 1024 * 1e3,
                    max_abs_diff_vs_offline=same, audit_cuts=cuts, audit="passed")
    print(sid, out[sid], flush=True)
(paths.RESULTS / "metrics" / "exp09_audit_timing.json").write_text(json.dumps(out, indent=1))
