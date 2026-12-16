"""Stage 7: freeze the evaluation protocol and thresholds BEFORE any validation scan is read.
Thresholds are the Stage 6 calibrated values (configs/stage6_thresholds.json); Stage 6A uses the
policy threshold unchanged, justified by reports/stage7_geometric_check.json (PASS).
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6_common as K
from spm import ROOT

K.verify_frozen()
chk = json.loads((ROOT / "reports/stage7_geometric_check.json").read_text())
assert chk["PASS"] is True
thr = json.loads(K.THRESHOLDS.read_text())
tau = dict(thr["tau"]); tau["geometric_6A"] = thr["tau"]["policy"]
specs = dict(thr["spec"]); specs["geometric_6A"] = "spm.geometric:GeometricFusionDetector"
files = ["configs/stage6_thresholds.json", "configs/stage6_frozen.json", "configs/stage6a_geometric.json",
         "configs/stage6a_spec.json", "configs/stage5b_policy.json", "spm/geometric.py", "spm/fusion.py",
         "reports/stage7_geometric_check.json", "scripts/stage7_geometric_check.py"]
out = {"stage": 7, "tau": tau, "spec": specs,
       "labels": {"null": "NullDetector (reference)", "baseline": "Official baseline", "cusum": "CUSUM",
                  "gbdt_A": "GBDT A", "gbdt_B": "GBDT B", "bayes_B": "Bayesian filter B",
                  "changeonly": "Change-only GBDT", "policy": "BO fusion (Stage 5B)",
                  "geometric_6A": "Physics-informed BO (Stage 6A)"},
       "primary": "geometric_6A", "fallback_if_check_failed": "policy",
       "geometric_check_pass": True,
       "rules": "no retraining, no parameter or threshold changes from validation outcomes; sweeps are plots only",
       "sha256": {f: K.sha256(f) for f in files}}
K.dump(ROOT / "configs/stage7_frozen.json", out)
print(json.dumps(out["tau"], indent=1))
