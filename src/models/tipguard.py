"""TipGuard final detector (frozen candidate from EXP20: "bagD").

Online, causal, official contract: TipGuardDetector(scan_info).step(y, row_trace, row_retrace) -> (p_deg, class_probs).

Per line y it builds exactly the exp09 input vector from lines <= y (see src/models/learned_detector.py), scores it
with each of the bag's members (HistGradientBoosting classifiers trained only on simulated scans), averages
their log-likelihood ratios into ONE evidence value, and runs one one-sided CUSUM:
    llr_y = mean_m [ logit p_m(x_y) - logit prior_m ],  S_y = max(0, S_{y-1} + clip(llr_y) - k),  p_deg = S / (S + s0).
Nothing is computed before line 103 (the guaranteed-clean reference block).

The bundle (members + k/clip/s0) is built by experiments/exp21_freeze/freeze.py and stored git-ignored under
data/processed/final/. Class probabilities here are uninformative placeholders; the classifier is attached later.
"""
import pickle
from pathlib import Path

import numpy as np

from src.models.learned_detector import N_CLASSES, REF_END, LearnedDetector, llr_from_proba, to_p


class TipGuardDetector(LearnedDetector):
    def __init__(self, scan_info, bundle=None):
        bundle = bundle or _DEFAULT
        if bundle is None:
            raise RuntimeError("no TipGuard bundle installed: call set_default_bundle() or pass bundle=")
        super().__init__(scan_info, model="bag", params=dict(prior=0.5, k=bundle["k"], clip=bundle["clip"], s0=bundle["s0"]))
        self.members = bundle["members"]  # list of (model, prior)

    @classmethod
    def factory(cls, bundle):
        return lambda info: cls(info, bundle)

    def evidence(self, x):
        return float(np.mean([llr_from_proba(np.array([m.predict_proba(x[None, :])[0, 1]]), prior)[0]
                              for m, prior in self.members]))

    def step(self, y, row_trace, row_retrace):
        t = np.asarray(row_trace, dtype=np.float32)
        r = np.asarray(row_retrace, dtype=np.float32)
        self.F.append(self._line_features(t, r))
        self.cert.append(float(np.exp(_alr(t, r, self.pitch))))
        self.flk.append(float(self.flank.update(t, r)))
        if y < REF_END:
            if y == REF_END - 1:
                self._init_reference()
            return 0.0, np.array([1.0, 0, 0, 0, 0])
        x = self._row(y)
        self.last_x = x
        llr = self.evidence(x)
        self.last_llr = llr
        self.S = max(0.0, self.S + float(np.clip(llr, -self.par["clip"], self.par["clip"])) - self.par["k"])
        p_deg = float(to_p(self.S, self.par["s0"]))
        probs = np.empty(N_CLASSES)
        probs[0] = 1.0 - p_deg
        probs[1:] = p_deg / 4.0
        return p_deg, probs


def _alr(t, r, pitch):
    from src.models import learned_detector as ld
    return ld.apparent_log_radius(t, r, pitch)


_DEFAULT = None


def load_bundle(path):
    return pickle.loads(Path(path).read_bytes())


def set_default_bundle(bundle):
    """Install the frozen bundle so `TipGuardDetector(scan_info)` works with the official CLI."""
    global _DEFAULT
    _DEFAULT = bundle
