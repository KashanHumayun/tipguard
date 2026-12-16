"""Stage 6C: Stage 6A (fusion + geometric alarm) with the change-only component replaced by
the counterfactually augmented change-only GBDT.

Official interface: spm.augmented:AugmentedGeometricDetector. Same code as
spm.geometric:GeometricFusionDetector; configs/stage6c_policy.json differs from the Stage 5B
policy only in the change-only model file and its centre (fusion weights, half-life, GBDT A,
CUSUM and the geometric alarm unchanged).
"""

from . import ROOT
from .geometric import GeometricFusionDetector

POLICY_PATH = ROOT / "configs/stage6c_policy.json"


class AugmentedGeometricDetector(GeometricFusionDetector):
    path = POLICY_PATH
