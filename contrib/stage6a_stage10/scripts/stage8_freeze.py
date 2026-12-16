"""Stage 8: freeze protocol and code BEFORE any Stage 8 scan is streamed.
Protocol A = Stage 6 thresholds (5 clean calibration scans, 0 may alarm); the Stage 7 results.
Protocol B = official pooled calibration: 40 public clean scans (30 train + 10 val), floor(0.05*40)=2 may alarm.
Pooled-calibrated results and the ablations are post-validation and are labelled as such.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from spm import ROOT
K.verify_frozen()
files = ["spm/ablation.py", "configs/stage8_fixed6040.json", "spm/geometric.py", "spm/fusion.py",
         "configs/stage7_frozen.json", "configs/stage6_thresholds.json", "reports/stage7_results.json",
         "reports/stage7_raw.json", "configs/stage6a_geometric.json", "configs/stage5b_policy.json"]
d = {"stage": 8,
     "detectors": {"baseline": "evaluation.baseline:BaselineDetector",
                   "policy": "spm.fusion:FusionDetector",
                   "geometric_6A": "spm.geometric:GeometricFusionDetector",
                   "geometric_alone": "spm.ablation:GeometricAloneDetector",
                   "baseline_G": "spm.ablation:BaselineGeometricDetector",
                   "fixed6040": "spm.ablation:Fixed6040Detector",
                   "fixed6040_G": "spm.ablation:Fixed6040GeometricDetector"},
     "protocols": {"A": "Stage 6: official rule on the 5 clean calibration scans (0 may alarm)",
                   "B": "official pooled: official rule on 30 train + 10 val clean scans (2 may alarm), score.py calibrate"},
     "rules": ["no retraining; no weight, half-life or geometric-rule change",
               "thresholds from clean-scan peaks only (official rule); never from degraded outcomes",
               "val clean scans are inside protocol B's calibration set, so protocol B FAR on val is in-sample",
               "Stage 7 results are kept untouched; Stage 8 outputs live under runs/stage8 and reports/stage8_*"],
     "sha256": {f: K.sha256(f) for f in files}}
K.dump(ROOT / "configs/stage8_frozen.json", d)
print(json.dumps(d["detectors"], indent=1))
