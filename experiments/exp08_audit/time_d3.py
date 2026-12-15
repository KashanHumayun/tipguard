"""Single-pass wall time of TipGuardD3 under the official harness (1 process)."""
import json, time
import numpy as np
from src import paths
from src.preprocessing.decode_cache import labels, load_scan
paths.use_official_code()
from evaluation import harness
from src.models.tipguard_d3 import TipGuardD3
out = {}
for sid in ("scan_train_010", "scan_train_017"):
    e = next(x for x in labels("train") if x["scan_id"] == sid)
    tr, re = load_scan("train", sid)
    info = {"scan_id": sid, "pixel_size_nm": e["pixel_size_nm"], "n_lines": 1024, "n_columns": 1024}
    t = time.perf_counter(); harness.run_scan(TipGuardD3, np.array(tr), np.array(re), info); dt = time.perf_counter() - t
    out[sid] = {"pitch": e["pixel_size_nm"], "seconds": round(dt, 1), "ms_per_line": round(dt / 1024 * 1e3, 1)}
    print(sid, out[sid])
(paths.RESULTS / "metrics/exp08_d3_timing.json").write_text(json.dumps(out, indent=1))
