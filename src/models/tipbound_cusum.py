"""Self-referenced CUSUM on one-sided tip-radius bounds (EXP03, detectors D1/D2).

Per line we receive an upper bound B(y) on the current tip radius (nan = the line
had nothing sharp enough to certify anything). Because a dilated image can never
look sharper than the tip, sharp scene content can only pull B down; a degraded
tip pushes the floor of B up on every informative line.

Statistic (all causal, deterministic):
  L(y)    = log B(y) on informative lines
  W(y)    = low quantile `q` of the last `window` informative L values (1 = per line)
  ref     = quantile `ref_q` of informative L in the clean reference period
            (lines < ref_end; if fewer than `k_min` informative lines were seen,
            the reference keeps accumulating until it has k_min — documented
            fallback that may admit a few post-onset lines on featureless scenes)
  e(y)    = clip(W(y) - ref - margin, -clip, clip)   on informative lines, else 0
  S(y)    = max(0, S(y-1) + e(y))                     (no forgetting)
  p(y)    = S / (S + s0)
The ONSET line ref_end = 103 is a property of the challenge generator (y0 in [103, 921]).
"""

from collections import deque
import math

import numpy as np

DEFAULT = dict(window=16, q=0.25, ref_q=0.25, margin=math.log(1.3), clip=1.0,
               ref_end=103, k_min=10, s0=5.0)


class BoundCusum:
    def __init__(self, **cfg):
        self.c = dict(DEFAULT, **cfg)
        self.ref_vals = []
        self.ref = math.nan
        self.recent = deque(maxlen=int(self.c["window"]))
        self.S = 0.0

    def update(self, y, bound):
        c = self.c
        informative = bound is not None and np.isfinite(bound) and bound > 0
        if informative:
            L = math.log(bound)
            self.recent.append(L)
            if not np.isfinite(self.ref):
                if y < c["ref_end"] or len(self.ref_vals) < c["k_min"]:
                    self.ref_vals.append(L)
        if not np.isfinite(self.ref) and y >= c["ref_end"] - 1 and len(self.ref_vals) >= c["k_min"]:
            self.ref = float(np.quantile(self.ref_vals, c["ref_q"]))
        if informative and np.isfinite(self.ref) and y >= c["ref_end"]:
            W = float(np.quantile(self.recent, c["q"])) if len(self.recent) > 1 else self.recent[-1]
            e = min(max(W - self.ref - c["margin"], -c["clip"]), c["clip"])
            self.S = max(0.0, self.S + e)
        return self.S

    def probability(self):
        return self.S / (self.S + self.c["s0"])


def run_bounds(bounds, **cfg):
    """Statistic S(y) for a whole cached bound sequence (same code path as streaming)."""
    det = BoundCusum(**cfg)
    return np.array([det.update(y, b) for y, b in enumerate(bounds)], dtype=np.float64)
