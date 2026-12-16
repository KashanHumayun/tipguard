"""TipGuard A18 arm C: PS40 + DT1 + Azza's geometric immediate alarm (src/models/geometric_guard.py).
p_deg = max(p_PS40+DT1, 0.999) on any row with G(t) > 2 nm, from row 1 on (including the 103-row warm-up, so the online detector
equals the pre-registered offline rule; G never exceeded 2 nm on any clean scan of the development sets). Uses the audited
PS40+DT1+SO-HGB bundle unchanged (the rule has no fitted parameters; tau_internal is unaffected because clean scans never fire).
Safeguard: if the monitor raises (e.g. a row of different width) it is disabled for the scan (`geom_disabled`)."""
import hashlib
from pathlib import Path

import numpy as np

from src.models.geometric_guard import ALARM_SCORE, MARGIN_NM, GeometricMonitor
from src.models.learned_detector import N_CLASSES, REF_END
from src.models.tipguard_ps40_dt1 import PS40DT1Detector

GEOM_SHA256 = hashlib.sha256((Path(__file__).parent / "geometric_guard.py").read_bytes()).hexdigest()


class PS40DT1GeomDetector(PS40DT1Detector):
    def __init__(self, scan_info, bundle):
        super().__init__(scan_info, bundle)
        self.geom_disabled, self.last_g = False, -np.inf
        self.geom = GeometricMonitor(float(scan_info["pixel_size_nm"]))

    def _guard(self, y, t, r, p0):
        p = super()._guard(y, t, r, p0)        # Seam40, then DT1
        self.last_g = -np.inf
        if not self.geom_disabled:
            try:
                self.last_g = self.geom.step(t, r)
            except ValueError:
                self.geom_disabled = True
        return max(p, ALARM_SCORE) if self.last_g > MARGIN_NM else p

    def step(self, y, row_trace, row_retrace):
        p, q = super().step(y, row_trace, row_retrace)
        if y < REF_END and self.last_g > MARGIN_NM:     # warm-up rows: honour the geometric alarm
            p = ALARM_SCORE
            if p > self.p_peak:
                self.p_peak, self.peak_line = p, y
            if self.trig_int < 0 and p >= self.tau_int:
                self.trig_int = y
            q = np.empty(N_CLASSES); q[0] = 1.0 - p; q[1:] = p / 4.0
        return p, q


_BUNDLE = None


def make_detector(scan_info):
    """Official-CLI factory: bundle from $TIPGUARD_BUNDLE or data/processed/final/tipguard_ps40_dt1_sohgb_full.pkl."""
    global _BUNDLE
    if _BUNDLE is None:
        import os
        import pickle
        from src import paths
        p = os.environ.get("TIPGUARD_BUNDLE", paths.DATA_PROCESSED / "final" / "tipguard_ps40_dt1_sohgb_full.pkl")
        _BUNDLE = pickle.loads(Path(p).read_bytes())
    return PS40DT1GeomDetector(scan_info, _BUNDLE)
