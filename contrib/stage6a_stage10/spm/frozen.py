"""Stage 6: official entry points for the retained detectors that had none.

GBDT A (Stage 3 'standard') was only ever scored from cached features; this class
runs the unchanged spm.supervised detector with its own frozen configuration and
model file. No parameter is changed.
"""

from . import ROOT
from .supervised import SupervisedDetector


class StandardGBDTDetector(SupervisedDetector):
    """Official interface, spm.frozen:StandardGBDTDetector (GBDT A)."""

    path = ROOT / "configs/stage3_standard.json"
