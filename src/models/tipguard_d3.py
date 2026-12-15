"""TipGuard D3: supervised per-line evidence on one-sided tip bounds + self-referenced
line features, accumulated by a log-likelihood-ratio CUSUM (EXP03).

Official contract:  det = TipGuardD3(scan_info); p_deg, class_probs = det.step(y, trace, retrace)

Per line y (strictly causal, deterministic):
  1. 17 line features (src/features/line_features, uses lines y-1, y), robust z vs lines 0..102
  2. one-sided tip-radius bounds: official certificate + flank bound (src/features/tip_bounds)
  3. 35-dim input (see experiments/exp03_tipbound/d3_features.py) -> HistGradientBoosting p(post-onset)
  4. llr = clip(logit p - logit prior, +-6) (0 before line 103);  S = max(0, S + llr - k);  p_deg = S/(S+s0)
class_probs: placeholder (p_deg split evenly over classes 1-4) until the classifier track lands.
The 0..102 reference relies on the challenge generator (y0 in [103, 921]).
"""

from collections import deque
from pathlib import Path

import joblib
import numpy as np

from src import paths
from src.features.line_features import LineFeatureStream
from src.features.reference import _robust_scale
from src.features.tip_bounds import FlankBoundStream

paths.use_official_code()
from evaluation.baseline import apparent_log_radius  # noqa: E402

MODEL_PATH = paths.DATA_PROCESSED / "exp03" / "d3_model_all_train.joblib"
REF_END, W_LOW, W_MEAN, Z_CLIP = 103, 16, 32, 5.0
MEAN_FEATS = (4, 3, 2, 10, 0)  # hf_frac_nm, hf_frac_px, slope_q99, ac_lag1, grad_energy (exp01 order)


class TipGuardD3:
    def __init__(self, scan_info, model_path=MODEL_PATH, k=3.0, s0=5.0, llr_clip=6.0):
        bundle = joblib.load(model_path)
        self.model, self.prior_logit = bundle["model"], bundle["prior_logit"]
        self.k, self.s0, self.clip = k, s0, llr_clip
        self.pitch = float(scan_info["pixel_size_nm"])
        self.feat = LineFeatureStream(self.pitch)
        self.flank = FlankBoundStream(self.pitch)
        self.F, self.Lref = [], {"cert": [], "flank": [], "combined": []}
        self.med = self.sig = None
        self.ref = {}
        self.low = {k_: deque(maxlen=W_LOW) for k_ in self.Lref}
        self.inf = {k_: deque(maxlen=W_LOW) for k_ in self.Lref}
        self.zhist = deque(maxlen=W_MEAN)
        self.S = 0.0
        self.y = 0

    def _bounds(self, trace, retrace):
        cert = float(np.exp(apparent_log_radius(trace, retrace, self.pitch)))
        flank = float(self.flank.update(trace, retrace))
        if np.isfinite(cert) and np.isfinite(flank):
            comb = min(cert, flank)
        else:
            comb = cert if np.isfinite(cert) else flank
        return {"cert": cert, "flank": flank, "combined": comb}

    def step(self, y, row_trace, row_retrace):
        if y != self.y:
            raise ValueError("lines must arrive in order")
        self.y += 1
        f = np.asarray(self.feat.step(row_trace, row_retrace), dtype=np.float64)
        b = self._bounds(row_trace, row_retrace)
        L = {k_: np.log(v) for k_, v in b.items()}
        if y < REF_END:
            self.F.append(f)
            for k_ in L:
                if np.isfinite(L[k_]):
                    self.Lref[k_].append(L[k_])
            z = np.zeros(f.size)
            if y == REF_END - 1:
                self.med, self.sig = _robust_scale(np.array(self.F))
                self.ref = {k_: (np.median(v) if len(v) >= 5 else np.nan) for k_, v in self.Lref.items()}
        else:
            z = np.clip(np.nan_to_num((f - self.med) / self.sig, nan=0.0), -Z_CLIP, Z_CLIP)
        self.zhist.append(z[list(MEAN_FEATS)])
        cols = [z]
        for k_ in ("cert", "flank", "combined"):
            if np.isfinite(L[k_]):
                self.low[k_].append(L[k_])
            self.inf[k_].append(float(np.isfinite(L[k_])))
            ref = self.ref.get(k_, np.nan)
            low = np.quantile(self.low[k_], 0.25) if self.low[k_] else np.nan
            cols.append([L[k_], L[k_] - ref, low - ref, np.mean(self.inf[k_])])
        cols.append(np.mean(self.zhist, axis=0))
        cols.append([1.0 if self.pitch > 3 else 0.0])
        x = np.concatenate([np.ravel(c) for c in cols])[None, :]
        if y >= REF_END:
            p = float(np.clip(self.model.predict_proba(x)[0, 1], 1e-6, 1 - 1e-6))
            llr = float(np.clip(np.log(p / (1 - p)) - self.prior_logit, -self.clip, self.clip))
            self.S = max(0.0, self.S + llr - self.k)
        p_deg = self.S / (self.S + self.s0)
        probs = np.full(5, p_deg / 4.0)
        probs[0] = 1.0 - p_deg
        return p_deg, probs
