"""Stage 6A: physics-informed immediate-alarm extension of the frozen Stage 5B policy.

Under the simulator's imaging model I = max_{u,v}[S(x-u, y-v) + T(u, v)] with a fixed
nominal tip (cone, half-angle 15 deg, spherical cap), every term is Lipschitz along the
slow axis with constant cot(15 deg), so the noise-free image cannot rise by more than
pitch * cot(15 deg) between consecutive rows. Feedback parachuting is a running max of
such terms and keeps the bound. A larger rise in both channels at the same position
indicates a tip change (or a confounder beyond the margin):

    G(t) = max_x min(dH_trace(t, x), dH_retrace(t, x)) - pitch * cot(15 deg)
    p_new(t) = max(p_BO(t), 0.999) if G(t) > 2 nm else p_BO(t)

The base policy is used unchanged; this module only post-processes its output.
"""

import json
import math

import numpy as np

from . import ROOT
from .fusion import FusionDetector, conditional

SPEC_PATH = ROOT / "configs/stage6a_spec.json"
CONFIG_PATH = ROOT / "configs/stage6a_geometric.json"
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


def g_series(trace, retrace, pixel_size_nm):
    """G(t) for a whole scan; G[0] = -inf (no predecessor). Same arithmetic as the monitor."""
    bound = slope_bound(pixel_size_nm)
    out = np.full(len(trace), -math.inf)
    for t in range(1, len(trace)):
        out[t] = g_value(trace[t], retrace[t], trace[t - 1], retrace[t - 1], bound)
    return out


def apply(p, q, g, margin=MARGIN_NM, score=ALARM_SCORE):
    """One row of the rule: (p_new, class_probs_new)."""
    if not g > margin:
        return p, q
    p_new = max(float(p), score)
    return p_new, np.concatenate([[1.0 - p_new], p_new * conditional(q)])


def run_cached(p, q, g, margin=MARGIN_NM, score=ALARM_SCORE):
    """Extension applied to stored base outputs p (rows,), q (rows, 5) and G (rows,)."""
    p_new, q_new = np.array(p, dtype=np.float64), np.array(q, dtype=np.float64)
    for t in np.flatnonzero(np.asarray(g) > margin):
        p_new[t], q_new[t] = apply(p[t], q[t], g[t], margin, score)
    return p_new, q_new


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


class GeometricFusionDetector(FusionDetector):
    """Official interface: spm.geometric:GeometricFusionDetector (Stage 5B + geometric alarm)."""

    def __init__(self, scan_info, config=None):
        cfg = json.loads(CONFIG_PATH.read_text()) if config is None else config
        if (cfg["margin_nm"], cfg["alarm_score"], cfg["half_angle_deg"]) != (MARGIN_NM, ALARM_SCORE, HALF_ANGLE_DEG):
            raise RuntimeError("geometric constants differ from the frozen specification")
        super().__init__(scan_info)
        self.monitor = GeometricMonitor(float(scan_info["pixel_size_nm"]))

    def step(self, y, row_trace, row_retrace):
        p, q = super().step(y, row_trace, row_retrace)
        return apply(p, q, self.monitor.step(row_trace, row_retrace))
