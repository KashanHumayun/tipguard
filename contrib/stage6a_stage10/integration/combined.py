"""TipGuard bagD + geometric rule + end-of-scan typing. PROPOSED, NOT EVALUATED.

    p_tg, _ = TipGuard step (unchanged learned detector and CUSUM)
    p_deg   = max(p_tg, 0.999) if G(t) > 2 nm else p_tg          (spm.geometric.apply)
    last row of an alarmed scan: class_probs = (1 - p, p * typing model)

Import with both the TipGuard repository root and this contribution directory on sys.path.
"""
import json
import os
from pathlib import Path

import numpy as np

from src.models.tipguard import TipGuardDetector, load_bundle   # also makes the official code importable
from spm import classify as C, geometric as GEO

HERE = Path(__file__).resolve().parent
# TipGuard's CUSUM can fall back to p_deg = 0 after an alarm. p * mix would then be all zeros and the
# official argmax would always say class 1, so the class vector (only) uses at least this weight.
CLASS_WEIGHT_FLOOR = 1e-3


class CombinedDetector(TipGuardDetector):
    """typing: {"change_point": str, "model": TypeModel spec} or None; tau: calibrated threshold or None.

    Typing needs tau (it defines the alarm). p_deg does not depend on typing or tau, so calibrate
    first with typing=None, then pass both.
    """

    def __init__(self, scan_info, bundle=None, typing=None, tau=None):
        super().__init__(scan_info, bundle)
        if (typing is None) != (tau is None):
            raise ValueError("pass typing and tau together, or neither")
        self.monitor = GEO.GeometricMonitor(float(scan_info["pixel_size_nm"]))
        self.tau, self.typing = tau, typing
        if typing is None:
            return
        if typing["model"]["uses_mix"]:
            raise ValueError("use a descriptors-only model: TipGuard has no class mix")
        self.method, self.type_model = typing["change_point"], C.TypeModel(typing["model"])
        self.n_lines = int(scan_info.get("n_lines", C.N_ROWS))
        self.row_evidence = C.RowEvidence(scan_info["pixel_size_nm"], self.n_lines, int(scan_info.get("n_columns", 1024)))
        self.p_seen = np.zeros(self.n_lines)

    def step(self, y, row_trace, row_retrace):
        p, q = super().step(y, row_trace, row_retrace)
        p, q = GEO.apply(p, q, self.monitor.step(row_trace, row_retrace))
        if self.typing is None:
            return p, q
        self.row_evidence.step(row_trace, row_retrace)
        self.p_seen[y] = p
        if y == self.n_lines - 1:
            k = C.change_point(self.p_seen, self.row_evidence.G, self.tau, self.method)
            if k >= 0:
                probs = self.type_model.predict(C.descriptors(self.row_evidence, k))
                w = max(p, CLASS_WEIGHT_FLOOR)
                q = np.concatenate([[1.0 - w], w * probs])
        return p, q


class FromEnvironment(CombinedDetector):
    """For the official CLI: integration.combined:FromEnvironment.

    TIPGUARD_BUNDLE  path to tipguard_bagD.pkl (required; unpickle only your own file)
    TIPGUARD_TAU     calibrated threshold; unset = detection only, no typing
    TIPGUARD_TYPING  typing model JSON; default models/stage10_portable.json
    """

    _bundle = None

    def __init__(self, scan_info):
        cls = type(self)
        if cls._bundle is None:
            cls._bundle = load_bundle(os.environ["TIPGUARD_BUNDLE"])
        tau = os.environ.get("TIPGUARD_TAU")
        typing = None
        if tau is not None:
            path = os.environ.get("TIPGUARD_TYPING", HERE.parent / "models/stage10_portable.json")
            typing = json.loads(Path(path).read_text())
        super().__init__(scan_info, cls._bundle, typing, None if tau is None else float(tau))
