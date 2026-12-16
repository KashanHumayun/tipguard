"""Stage 7, step 2: does the Stage 6A geometric alarm fire on the five clean calibration scans?

Only the five clean calibration scans (those Stage 6 already streamed) are read, through
the official prediction-gated reader. G is computed with the detector's own arithmetic
(spm.geometric.GeometricMonitor). The 6A detector is also streamed through the official
runner and its peaks are compared with the Stage 6 policy peaks.
Writes reports/stage7_geometric_check.json and runs/stage7/cal_geometric/.
PASS requires max G <= margin (2 nm) on every row of every scan and 6A peak == policy peak.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from stage2_stream import official
from spm import ROOT, data, geometric as GEO

K.verify_frozen()
manifest = K.RUNS / "manifests/inputs_cal_clean.json"
entries = json.loads(manifest.read_text())
assert [e["scan_id"] for e in entries] == ["scan_train_032", "scan_train_049", "scan_train_064",
                                           "scan_train_074", "scan_train_116"]
rows_out = {}
for e in entries:
    mon = GEO.GeometricMonitor(float(e["pixel_size_nm"]))
    g = np.array([mon.step(a, b) for a, b in data.stream_rows(e)])
    fin = g[np.isfinite(g)]
    rows_out[e["scan_id"]] = {"pitch_nm": e["pixel_size_nm"], "rows": int(g.size),
                              "max_G_nm": float(fin.max()), "argmax_row": int(np.argmax(g)),
                              "rows_above_margin": int((g > GEO.MARGIN_NM).sum()),
                              "margin_left_nm": float(GEO.MARGIN_NM - fin.max())}
target = ROOT / "runs/stage7/cal_geometric"
if target.exists():
    shutil.rmtree(target)
official("run", "--detector", "spm.geometric:GeometricFusionDetector", "--manifest", manifest,
         "--scans", data.GATED_TRAIN, "--out", target, "--workers", 4)
for s, r in rows_out.items():
    with np.load(target / f"{s}.npz") as z:
        p6a = float(z["p_deg"].max())
    with np.load(ROOT / f"runs/stage6/cal_clean/policy/{s}.npz") as z:
        p5b = float(z["p_deg"].max())
    r.update({"peak_6A": p6a, "peak_5B_stage6": p5b, "peaks_equal": p6a == p5b, "fired_0.999": p6a >= GEO.ALARM_SCORE})
passed = all(r["rows_above_margin"] == 0 and r["peaks_equal"] and not r["fired_0.999"] for r in rows_out.values())
tau = json.loads(K.THRESHOLDS.read_text())["tau"]["policy"]
out = {"margin_nm": GEO.MARGIN_NM, "scans": rows_out, "max_G_overall_nm": max(r["max_G_nm"] for r in rows_out.values()),
       "PASS": passed, "tau_policy_stage6": tau,
       "consequence": ("6A uses the Stage 6 policy threshold unchanged" if passed else
                       "FAIL: retain Stage 5B as primary; do not adopt 6A")}
K.dump(ROOT / "reports/stage7_geometric_check.json", out)
print(json.dumps(out, indent=1))
