"""Shared by the Stage 6 scripts: the retained detectors, their frozen files and
provisional thresholds, and hash verification.
"""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, UPSTREAM

RUNS = ROOT / "runs/stage6"
FROZEN = ROOT / "configs/stage6_frozen.json"
THRESHOLDS = ROOT / "configs/stage6_thresholds.json"
TARGET_FAR = 0.05

# name: (label, official detector spec, role, frozen files, provisional threshold source)
DETECTORS = {
    "null": ("NullDetector", "evaluation.reference_detectors:NullDetector", "reference", [], "null"),
    "baseline": ("Official morphological baseline", "evaluation.baseline:BaselineDetector", "reference",
                 ["upstream/code/evaluation/baseline.py"], "baseline"),
    "cusum": ("CUSUM (Stage 2)", "spm.detector:StatisticalDetector", "comparator",
              ["configs/detector.json"], "cusum_oof"),
    "gbdt_A": ("GBDT A (Stage 3 standard)", "spm.frozen:StandardGBDTDetector", "comparator",
               ["configs/stage3_standard.json", "models/stage3_standard.npz"], "gbdt_A"),
    "gbdt_B": ("GBDT B (Stage 3 regularised)", "spm.supervised:SupervisedDetector", "comparator",
               ["configs/supervised.json", "models/stage3_regularised.npz"], "gbdt_B"),
    "changeonly": ("Change-only GBDT (fallback)", "spm.changeonly:ChangeOnlyDetector", "fallback",
                   ["configs/stage5_changeonly.json", "models/stage5_changeonly.npz"], "changeonly"),
    "bayes_B": ("Bayesian filter B", "spm.bayes:BayesDetector", "comparator", ["configs/bayes.json"], "bayes_B"),
    "policy": ("Decision-aware BO policy (primary)", "spm.fusion:FusionDetector", "primary",
               ["configs/stage5b_policy.json", "configs/stage5b_spec.json", "configs/detector_cusum.json",
                "configs/stage3_standard.json", "models/stage3_standard.npz",
                "configs/stage5_changeonly.json", "models/stage5_changeonly.npz"], "policy"),
}
SHARED = ["upstream/code/evaluation/metrics.py", "upstream/code/evaluation/harness.py",
          "upstream/code/evaluation/score.py", "upstream/code/evaluation/gated_run.py",
          "upstream/code/evaluation/row_container.py", "upstream/code/evaluation/reference_detectors.py",
          "FEATURES.md"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "spm").glob("*.py"))


def sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def provisional_thresholds():
    """Stage 5 / 5B thresholds: official rule on the 20 fitting-clean (OOF) peaks."""
    tau = json.loads((ROOT / "reports/stage5_oof.json").read_text())["tau"]
    out = {name: tau[source] for name, (_, _, _, _, source) in DETECTORS.items() if source in tau}
    out["policy"] = json.loads((ROOT / "configs/stage5b_policy.json").read_text())["tau"]
    out["cusum_stage2_in_sample"] = json.loads((ROOT / "configs/detector.json").read_text())["tau"]
    return out


def verify_frozen():
    """Raise if any frozen file changed since configs/stage6_frozen.json was written."""
    frozen = json.loads(FROZEN.read_text())
    changed = [rel for rel, digest in frozen["sha256"].items() if sha256(rel) != digest]
    if changed:
        raise RuntimeError(f"frozen files changed: {changed}")
    from spm import features
    if features.config_hash() != frozen["feature_config_hash"]:
        raise RuntimeError("feature definition changed")
    return frozen


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def official_score_py():
    return UPSTREAM / "code/evaluation/score.py"
