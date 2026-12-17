"""Stage 8 ablation detectors (new file; no existing implementation is modified).

Everything reuses frozen components: the Stage 6A geometric monitor and rule
(spm.geometric: margin 2 nm, score 0.999, cot 15 deg) and the Stage 5B fusion code.

  GeometricAloneDetector      p = 0.999 on rows where G > 2 nm, else 0. No class evidence.
  BaselineGeometricDetector   official baseline + geometric rule
  Fixed6040Detector           Stage 5B fusion with weights (0, 0.6, 0.4) (Stage 6B comparator)
  Fixed6040GeometricDetector  fixed 60/40 fusion + geometric rule
"""

import numpy as np

from . import ROOT
from .fusion import FusionDetector, CLEAN_OUTPUT
from .geometric import GeometricFusionDetector, GeometricMonitor, apply

FIXED_PATH = ROOT / "configs/stage8_fixed6040.json"


class GeometricAloneDetector:
    """Official interface: spm.ablation:GeometricAloneDetector."""

    def __init__(self, scan_info, config=None):
        self.monitor = GeometricMonitor(float(scan_info["pixel_size_nm"]))
        self.rows = 0

    def step(self, y, row_trace, row_retrace):
        if y != self.rows:
            raise ValueError("rows must arrive in order, once each")
        self.rows += 1
        return apply(0.0, CLEAN_OUTPUT.copy(), self.monitor.step(row_trace, row_retrace))


class BaselineGeometricDetector:
    """Official interface: spm.ablation:BaselineGeometricDetector."""

    def __init__(self, scan_info, config=None):
        from evaluation.baseline import BaselineDetector
        self.base = BaselineDetector(scan_info)
        self.monitor = GeometricMonitor(float(scan_info["pixel_size_nm"]))

    def step(self, y, row_trace, row_retrace):
        p, q = self.base.step(y, row_trace, row_retrace)
        return apply(float(p), np.asarray(q, dtype=np.float64), self.monitor.step(row_trace, row_retrace))


class Fixed6040Detector(FusionDetector):
    path = FIXED_PATH


class Fixed6040GeometricDetector(GeometricFusionDetector):
    path = FIXED_PATH
