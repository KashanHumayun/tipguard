"""TipGuard-Prime05 candidate (externally proposed readout, frozen; experiments/exp22_research/prime05/FREEZE.json).

Same frozen evidence path as FusionDetector (bagD members + 3 numpy GRUs, warm-up over lines 0..102, called once per
active line); only the scalar CUSUM/probability is replaced by one fresh Prime05 readout per scan
(src/models/prime05_readout.py, byte-identical to the frozen prime05.py, SHA-256 checked at import).
Classification (LR_aug at the change line with a Prime05-recalibrated tau_internal) and finalize() are unchanged.
"""
import hashlib
from pathlib import Path

import numpy as np

from src.models.learned_detector import N_CLASSES, REF_END
from src.models.prime05_readout import Prime05
from src.models.tipguard import _alr
from src.models.tipguard_fusion import FusionDetector

READOUT_SHA256 = "d8905c71f137cf296748b3c34de3d3f35c1150f8c3b49945428bee2a8abf3419"
assert hashlib.sha256((Path(__file__).parent / "prime05_readout.py").read_bytes()).hexdigest() == READOUT_SHA256


class Prime05Detector(FusionDetector):
    def __init__(self, scan_info, bundle):
        super().__init__(scan_info, bundle)
        self.readout = Prime05()

    @classmethod
    def factory(cls, bundle):
        return lambda info: cls(info, bundle)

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
            if y == REF_END - 1:
                self._init_reference()
            return 0.0, np.array([1.0, 0, 0, 0, 0])
        x = self._row(y)
        self.last_x = x
        self.evidence(x)                      # frozen Fusion evidence path, once per line; sets last_parts = (B, G)
        B, G = self.last_parts
        self.last_llr = 0.5 * (B + G)
        p_deg = float(self.readout.step(y, B, G))
        self.S = self.readout.state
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


_PRIME = None


def make_detector(scan_info):
    """Official-CLI factory: bundle from $TIPGUARD_PRIME05_BUNDLE or data/processed/final/tipguard_prime05_full.pkl."""
    global _PRIME
    if _PRIME is None:
        import os
        import pickle
        from src import paths
        p = os.environ.get("TIPGUARD_PRIME05_BUNDLE", paths.DATA_PROCESSED / "final" / "tipguard_prime05_full.pkl")
        _PRIME = pickle.loads(Path(p).read_bytes())
    return Prime05Detector(scan_info, _PRIME)
