"""TipGuard candidate Prime05 v1. A causal readout of the two frozen Fusion evidence channels.

Numbers passed to step are the raw pre-clip, prior-corrected logits B and G
at the current row. The original models manage their own prefix and warm-up.
Use one fresh instance per scan. Requires no calibration data at inference.
"""
import math
import numpy as np

class Prime05:
    """Evidence-level readout. Integrate before the classifier's trigger logic."""
    def __init__(self):
        self.bag = 0.0
        self.state = 0.0
        self.next_line = 103

    def step(self, y, bag_llr, gru_llr):
        if 0 <= y < 103 and self.next_line == 103:
            return 0.0
        if y != self.next_line or y >= 1024:
            raise ValueError(f'Expected the next active line {self.next_line}, got {y}')
        b = float(bag_llr)
        g = float(gru_llr)
        if not (math.isfinite(b) and math.isfinite(g)):
            raise ValueError('Non-finite model evidence')
        x = 0.5 * (b + g)
        self.bag = max(0.0, self.bag + min(5.0, max(-5.0, b)) - 1.0)
        high = max(0.0, x - 2.0)
        inc = min(5.0, max(-5.0, x)) + 0.5 * (high * high)
        self.state = max(0.25 * self.bag, self.state + inc - 1.0)
        self.next_line += 1
        return self.state / (self.state + 10.0)

def predict(bag_llr, gru_llr):
    """Vectorized over scans, causal over time. Accept (n,t) or (t,), including partial prefixes."""
    b, g = (np.asarray(z, dtype=np.float64) for z in (bag_llr, gru_llr))
    if b.ndim not in (1, 2) or b.shape != g.shape or b.shape[-1] > 1024:
        raise ValueError('Expect equal shapes (..., n_lines) with at most 1024 lines')
    if not np.isfinite(b[...,103:]).all() or not np.isfinite(g[...,103:]).all():
        raise ValueError('Non-finite model evidence')
    bb = np.atleast_2d(b)
    gg = np.atleast_2d(g)
    out = np.zeros_like(bb)
    bag = np.zeros(len(bb))
    state = np.zeros(len(bb))
    for y in range(103, bb.shape[1]):
        x = 0.5 * (bb[:,y] + gg[:,y])
        bag = np.maximum(0.0, bag + np.clip(bb[:,y], -5., 5.) - 1.)
        high = np.maximum(0., x - 2.)
        inc = np.clip(x, -5., 5.) + .5 * (high * high)
        state = np.maximum(.25 * bag, state + inc - 1.)
        out[:,y] = state / (state + 10.)
    return out.reshape(b.shape)
