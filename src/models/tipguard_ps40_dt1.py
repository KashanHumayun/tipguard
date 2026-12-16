"""TipGuard PS40 + DT1 candidate (A17): Prime05 + Seam40 + the external, frozen DT1 v1 double-tip companion.

DT1 is a separate per-scan state fed every row from 0: p_deg = max(p_PS40, 0.90) on rows where any DT1 flag fires.
It never feeds back into Prime05/Seam40 and never backdates. Engineering safeguard (not part of the rule): if DT1
rejects the scan (pitch not 1 or 5 nm, width not 1024) or an input row, it is disabled for that scan and p_deg falls
back to p_PS40; `dt1_disabled` records this. Classification reads the combined p_deg; finalize() unchanged.
"""
import hashlib
from pathlib import Path

import numpy as np

from src.models.dt1_companion import DT1
from src.models.tipguard_prime05_seam40 import Prime05Seam40Detector

DT1_SHA256 = "3f206c0da6c37bd3ecaddabd9a551052ffbfe4e1388811c3717d0975994c6b8b"
assert hashlib.sha256((Path(__file__).parent / "dt1_companion.py").read_bytes()).hexdigest() == DT1_SHA256


class PS40DT1Detector(Prime05Seam40Detector):
    def __init__(self, scan_info, bundle):
        super().__init__(scan_info, bundle)
        self.dt1_disabled = False
        try:
            self.dt1 = DT1(float(scan_info["pixel_size_nm"]))
        except (ValueError, KeyError, TypeError):
            self.dt1, self.dt1_disabled = None, True

    def _guard(self, y, t, r, p0):
        p = super()._guard(y, t, r, p0)        # Seam40 (with its own safeguard)
        if self.dt1_disabled:
            return p
        try:
            return float(self.dt1.step(y, t, r, p))
        except ValueError:
            self.dt1_disabled = True
            return p


_BUNDLE = None


def make_detector(scan_info):
    """Official-CLI factory: bundle from $TIPGUARD_DT1_BUNDLE or data/processed/final/tipguard_ps40_dt1_full.pkl."""
    global _BUNDLE
    if _BUNDLE is None:
        import os
        import pickle
        from src import paths
        p = os.environ.get("TIPGUARD_DT1_BUNDLE", paths.DATA_PROCESSED / "final" / "tipguard_ps40_dt1_full.pkl")
        _BUNDLE = pickle.loads(Path(p).read_bytes())
    return PS40DT1Detector(scan_info, _BUNDLE)
