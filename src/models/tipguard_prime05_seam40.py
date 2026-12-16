"""TipGuard Prime05 + Seam40 candidate (both readouts external and frozen; A15 in docs/research/preregistration.md).

Prime05Detector (frozen Fusion evidence + Prime05 readout) plus a separate per-scan Seam40 raw-row guard, fed every
acquired row from 0 in order: p_deg = max(p_Prime05, R/(R+10)) when the row's spatial support R >= 40, else p_Prime05.
The guard never feeds back into the Prime05 state and never backdates (it reports at y using rows <= y).
Engineering safeguard (not part of the rule): if the guard rejects an input (non-finite heights, shape change), it is
disabled for the rest of that scan and p_deg falls back to p_Prime05; `guard_disabled` records this.
Classification uses the first crossing of the combined p_deg over tau_internal (recalibrated); finalize() unchanged.
"""
import hashlib
from pathlib import Path

import numpy as np

from src.models.learned_detector import N_CLASSES, REF_END
from src.models.seam40_guard import Seam40
from src.models.tipguard import _alr
from src.models.tipguard_prime05 import Prime05Detector

GUARD_SHA256 = "cdd7d479ea3c3faa1bf98ae99738d924f3f044e80e315a9ff73d5ae43e6d00d2"
assert hashlib.sha256((Path(__file__).parent / "seam40_guard.py").read_bytes()).hexdigest() == GUARD_SHA256


class Prime05Seam40Detector(Prime05Detector):
    def __init__(self, scan_info, bundle):
        super().__init__(scan_info, bundle)
        self.guard = Seam40()
        self.guard_disabled = False
        self.last_support = 0.0

    def _guard(self, y, t, r, p0):
        if self.guard_disabled:
            return p0
        try:
            p = self.guard.step(y, t, r, p0)
        except ValueError:
            self.guard_disabled = True
            return p0
        self.last_support = self.guard.support
        return float(p)

    def step(self, y, row_trace, row_retrace):
        t = np.asarray(row_trace, dtype=np.float32)
        r = np.asarray(row_retrace, dtype=np.float32)
        self.F.append(self._line_features(t, r))
        self.cert.append(float(np.exp(_alr(t, r, self.pitch))))
        self.flk.append(float(self.flank.update(t, r)))
        if self.clf is not None:
            self.acc.update(y, t, r)
        if self.lines is not None:
            self.lines.append((t, r))
        if y < REF_END:
            self._guard(y, t, r, 0.0)            # the guard sees every row; its output is 0 before row 105
            if y == REF_END - 1:
                self._init_reference()
            return 0.0, np.array([1.0, 0, 0, 0, 0])
        x = self._row(y)
        self.last_x = x
        self.evidence(x)
        B, G = self.last_parts
        self.last_llr = 0.5 * (B + G)
        p0 = float(self.readout.step(y, B, G))
        self.S = self.readout.state
        p_deg = self._guard(y, t, r, p0)
        if p_deg > self.p_peak:
            self.p_peak, self.peak_line = p_deg, y
        if self.trig_int < 0 and p_deg >= self.tau_int:
            self.trig_int = y
        if self.clf is not None and self._classify_now(y):
            return p_deg, self._typed_probs()
        probs = np.empty(N_CLASSES)
        probs[0] = 1.0 - p_deg
        probs[1:] = p_deg / 4.0
        return p_deg, probs


_BUNDLE = None


def make_detector(scan_info):
    """Official-CLI factory: bundle from $TIPGUARD_PS40_BUNDLE or data/processed/final/tipguard_prime05_seam40_full.pkl."""
    global _BUNDLE
    if _BUNDLE is None:
        import os
        import pickle
        from src import paths
        p = os.environ.get("TIPGUARD_PS40_BUNDLE", paths.DATA_PROCESSED / "final" / "tipguard_prime05_seam40_full.pkl")
        _BUNDLE = pickle.loads(Path(p).read_bytes())
    return Prime05Seam40Detector(scan_info, _BUNDLE)
