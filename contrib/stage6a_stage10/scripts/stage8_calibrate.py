"""Stage 8: thresholds from CLEAN-SCAN PEAKS ONLY (official rule; degraded outcomes are never read).
Protocol A: 5 clean calibration scans (Stage 6).   Protocol B: pooled 30 train + 10 val clean scans.
Cross-checks: score.py calibrate (official CLI) == metrics.calibrate_threshold; protocol A equals the
Stage 6 thresholds for baseline / 5B / 6A; fresh runs reproduce the Stage 6 calibration peaks.
Writes configs/stage8_thresholds.json and reports/stage8_calibration.json.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from stage2_stream import official
from spm import ROOT, UPSTREAM
from evaluation import metrics

fz = json.loads((ROOT / "configs/stage8_frozen.json").read_text())
for f, d in fz["sha256"].items():
    assert K.sha256(f) == d, f
S8 = ROOT / "runs/stage8"; S7 = ROOT / "runs/stage7/validation"
VAL_LAB = UPSTREAM / "data/release/val/manifest_val.json"
splits = json.loads((ROOT / "configs/splits.json").read_text())["splits"]
split_of = {s: k for k, v in splits.items() for s in v}
train_clean = [e["scan_id"] for e in json.loads((S8 / "manifests/labels_train_clean30.json").read_text())]
val_clean = [e["scan_id"] for e in json.loads(VAL_LAB.read_text()) if e["degradation_class"] == 0]
cal_clean = [s for s in train_clean if split_of[s] == "cal"]
assert len(train_clean) == 30 and len(val_clean) == 10 and len(cal_clean) == 5
REUSE = {"baseline": "baseline", "policy": "policy", "geometric_6A": "geometric_6A"}
def val_dir(n): return S7 / REUSE[n] if n in REUSE else S8 / "val" / n
def peak(d, s):
    with np.load(d / f"{s}.npz") as z: return float(z["p_deg"].max())
stage6 = json.loads(K.THRESHOLDS.read_text())["tau"]
out, tau = {}, {"A": {}, "B": {}}
for n in fz["detectors"]:
    tr = {s: peak(S8 / "train_clean30" / n, s) for s in train_clean}
    va = {s: peak(val_dir(n), s) for s in val_clean}
    tA = metrics.calibrate_threshold([tr[s] for s in cal_clean], 0.05)
    tB = metrics.calibrate_threshold(list(tr.values()) + list(va.values()), 0.05)
    cli = json.loads(official("calibrate", "--pred", S8 / "train_clean30" / n, "--labels", S8 / "manifests/labels_train_clean30.json",
                              "--pred", val_dir(n), "--labels", VAL_LAB, "--target-far", 0.05))
    assert cli["tau"] == tB and cli["n_clean_scans"] == 40, (n, cli, tB)
    stage6_key = {"baseline": "baseline", "policy": "policy", "geometric_6A": "policy"}.get(n)
    if stage6_key:
        assert tA == stage6[stage6_key], (n, tA, stage6[stage6_key])   # fresh run reproduces Stage 6
    tau["A"][n], tau["B"][n] = tA, tB
    by = {k: sorted([(s, p) for s, p in {**tr, **va}.items() if (split_of.get(s) == k or (k == "val" and s in va))], key=lambda x: -x[1])
          for k in ("fit", "dev", "cal", "val")}
    out[n] = {"tau_A": tA, "tau_B": tB, "official_cli_tau_B": cli["tau"],
              "peaks": {s: p for s, p in {**tr, **va}.items()},
              "n_clean_at_or_above_tauB": int(sum(p >= tB for p in list(tr.values()) + list(va.values()))),
              "max_peak_by_split": {k: (v[0][1] if v else None) for k, v in by.items()},
              "top3_peaks": sorted([(s, p) for s, p in {**tr, **va}.items()], key=lambda x: -x[1])[:3]}
assert abs(tau["B"]["baseline"] - 0.5000257179162494) < 1e-15, tau["B"]["baseline"]   # README value
K.dump(ROOT / "configs/stage8_thresholds.json", {"stage": 8, "tau_A_stage6_5scans": tau["A"], "tau_B_pooled_40scans": tau["B"],
       "note": "from clean peaks only; B is the official pooled calibration (D-016)"})
K.dump(ROOT / "reports/stage8_calibration.json", out)
print(json.dumps({"A": tau["A"], "B": tau["B"]}, indent=1))
