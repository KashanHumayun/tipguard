"""Geometric immediate-alarm rule by Azza Fadhel (Team MicroMind), branch contrib/stage6a-stage10, commit bc2f51d,
file C/spm/geometric.py (SHA-256 b51aeefa5d316e42fd646d1bbcc2ae085d3c32db77dcd8595f8b06c0cd786ca3). The constants and the
functions slope_bound, g_value and GeometricMonitor.step below are copied verbatim from that file (only the package-relative
imports were dropped); her file itself is not modified. Physical reasoning (hers): with a nominal cone tip of half-angle
15 deg, the noise-free image cannot rise by more than pitch * cot(15 deg) between consecutive rows; a larger rise in both
trace and retrace at the same position indicates a tip change. G(t) = max_x min(dH_trace, dH_retrace) - pitch*cot(15 deg);
alarm p = max(p, 0.999) if G > 2 nm. Causal: row t and t-1 only."""
import math

import numpy as np

HALF_ANGLE_DEG = 15.0
MARGIN_NM = 2.0
ALARM_SCORE = 0.999


def slope_bound(pixel_size_nm):
    """Largest rise of the noise-free nominal-tip image between consecutive rows (nm)."""
    return float(pixel_size_nm) / math.tan(math.radians(HALF_ANGLE_DEG))


def g_value(trace, retrace, prev_trace, prev_retrace, bound):
    """G for one row from the row and its predecessor (float32 rows, float64 arithmetic)."""
    d = np.minimum(np.asarray(trace, np.float64) - np.asarray(prev_trace, np.float64),
                   np.asarray(retrace, np.float64) - np.asarray(prev_retrace, np.float64))
    d = d[np.isfinite(d)]
    return float(d.max()) - bound if d.size else -math.inf


class GeometricMonitor:
    """Causal: step(trace row, retrace row) -> G(t), using only rows t and t-1."""

    def __init__(self, pixel_size_nm):
        self.bound = slope_bound(pixel_size_nm)
        self.prev = None

    def step(self, trace, retrace):
        rows = (np.array(trace, copy=True), np.array(retrace, copy=True))
        g = -math.inf if self.prev is None else g_value(*rows, *self.prev, self.bound)
        self.prev = rows
        return g
