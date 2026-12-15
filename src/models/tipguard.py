"""TipGuard final detector (frozen candidate from EXP20: "bagD").

Online, causal, official contract: TipGuardDetector(scan_info).step(y, row_trace, row_retrace) -> (p_deg, class_probs).

Per line y it builds exactly the exp09 input vector from lines <= y (see src/models/learned_detector.py), scores it
with each of the bag's members (HistGradientBoosting classifiers trained only on simulated scans), averages
their log-likelihood ratios into ONE evidence value, and runs one one-sided CUSUM:
    llr_y = mean_m [ logit p_m(x_y) - logit prior_m ],  S_y = max(0, S_{y-1} + clip(llr_y) - k),  p_deg = S / (S + s0).
Nothing is computed before line 103 (the guaranteed-clean reference block).

The bundle (members + k/clip/s0) is built by experiments/exp21_freeze/freeze.py and stored git-ignored under
data/processed/final/ (tipguard_bagD.pkl). Without extras the class probabilities are uninformative placeholders.

Optional extras (bundle keys, present in tipguard_full.pkl, built by experiments/exp22_integrate/build_full.py):
  "classifier" (exp05 TypeClassifier, LR) + "tau_internal": the type is decided from lines <= y only. The change line
      is the first line with p_deg >= tau_internal (else the line of the running p_deg peak); descriptors are taken
      from lines <= y and typed by the LR model. By default this is done once, at the last line (the only line the
      official scorer reads); "class_every" = n makes it run every n lines instead (used in the causality tests).
      The returned vector is [1 - q, q * probs4] with q = running peak of p_deg, so argmax over classes 1-4 is the
      LR decision even after the CUSUM has decayed. p_deg itself is never touched by this.
  "radius_model" (exp06 E5 regressor): finalize() returns {"tip_radius_per_line", "surface"} from the per-line tip
      bounds computed while streaming and the stored lines (whole scan, allowed after the last line).
"""
import pickle
from pathlib import Path

import numpy as np

from src.models.classifier import class_probs
from src.models.learned_detector import N_CLASSES, REF_END, LearnedDetector, llr_from_proba, to_p


class TipGuardDetector(LearnedDetector):
    def __init__(self, scan_info, bundle=None):
        bundle = bundle or _DEFAULT
        if bundle is None:
            raise RuntimeError("no TipGuard bundle installed: call set_default_bundle() or pass bundle=")
        super().__init__(scan_info, model="bag", params=dict(prior=0.5, k=bundle["k"], clip=bundle["clip"], s0=bundle["s0"]))
        self.members = bundle["members"]  # list of (model, prior)
        self.clf = bundle.get("classifier")
        self.radius_model = bundle.get("radius_model")
        self.tau_int = float(bundle.get("tau_internal", 0.7))
        self.class_every = bundle.get("class_every")
        self.n_lines = int(scan_info.get("n_lines", 1024))
        self.p_peak, self.peak_line, self.trig_int = 0.0, -1, -1
        if self.clf is not None:
            from src.models.classifier import ClassAccumulator
            self.acc = ClassAccumulator(self.pitch, n_lines=self.n_lines,
                                        n_columns=int(scan_info.get("n_columns", 1024)))
        self.lines = [] if self.radius_model is not None else None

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
        llr = self.evidence(x)
        self.last_llr = llr
        self.S = max(0.0, self.S + float(np.clip(llr, -self.par["clip"], self.par["clip"])) - self.par["k"])
        p_deg = float(to_p(self.S, self.par["s0"]))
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

    def _classify_now(self, y):
        if self.class_every:
            return y % int(self.class_every) == 0 and self.p_peak > 0
        return y == self.n_lines - 1 and self.p_peak > 0

    def _typed_probs(self):
        change = self.trig_int if self.trig_int >= 0 else self.peak_line
        probs4 = self.clf.predict_proba(self.acc.descriptors(change), self.pitch)
        return class_probs(self.p_peak, probs4)

    def finalize(self):
        """Whole-scan reconstruction (official contract: runs after the last line)."""
        if self.radius_model is None:
            return None
        from src.models.reconstruction import radius_from_bounds, surface_from_radius
        radius = radius_from_bounds(np.asarray(self.cert), np.asarray(self.flk), self.pitch, self.radius_model)
        trace = np.stack([a for a, _ in self.lines])
        retrace = np.stack([b for _, b in self.lines])
        surface = surface_from_radius(trace, retrace, radius, self.pitch)
        return {"tip_radius_per_line": radius.astype(np.float32), "surface": surface.astype(np.float32)}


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


_FULL = None


def make_detector(scan_info):
    """Factory for the official CLIs (`--detector src.models.tipguard:make_detector`): the full frozen bundle
    (data/processed/final/tipguard_full.pkl, or $TIPGUARD_BUNDLE) is loaded once per process."""
    global _FULL
    if _FULL is None:
        import os
        from src import paths
        _FULL = load_bundle(os.environ.get("TIPGUARD_BUNDLE", paths.DATA_PROCESSED / "final" / "tipguard_full.pkl"))
    return TipGuardDetector(scan_info, _FULL)
