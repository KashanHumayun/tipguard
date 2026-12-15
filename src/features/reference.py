"""Causal scan-specific normalisation and CUSUM statistics.

All functions take a feature matrix F (n_lines, n_features) in scan order and
return arrays whose row y depends only on rows <= y of F.

Reference period: the challenge generator draws onset y0 in [103, 921], so lines
0..102 of every scan are clean. Before line `ref_end` the z-score is defined as 0
(the detector stays silent). This prior is specific to the challenge data.
"""

import numpy as np

MAD_TO_SIGMA = 1.4826


def _robust_scale(block):
    med = np.nanmedian(block, axis=0)
    mad = np.nanmedian(np.abs(block - med), axis=0) * MAD_TO_SIGMA
    # floor: a fraction of |median| guards near-constant features
    floor = 1e-3 * np.abs(med) + 1e-9
    return med, np.maximum(mad, floor)


def static_z(F, ref_end=103, clip=5.0):
    """z_y = (F_y - median(F[0:ref_end])) / MAD-sigma, for y >= ref_end; else 0."""
    F = np.asarray(F, dtype=np.float64)
    z = np.zeros_like(F)
    if F.shape[0] <= ref_end:
        return z
    med, sig = _robust_scale(F[:ref_end])
    z[ref_end:] = (F[ref_end:] - med) / sig
    z = np.nan_to_num(z, nan=0.0)
    return np.clip(z, -clip, clip)


def rolling_z(F, window=200, gap=20, ref_end=103, clip=5.0):
    """Reference = lines [y-gap-window, y-gap) (at least lines 0..ref_end-1 early on)."""
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[0]
    z = np.zeros_like(F)
    for y in range(ref_end, n):
        hi = max(ref_end, y - gap)
        lo = max(0, hi - window)
        med, sig = _robust_scale(F[lo:hi])
        z[y] = (F[y] - med) / sig
    z = np.nan_to_num(z, nan=0.0)
    return np.clip(z, -clip, clip)


def no_ref_z(F, ref_end=103, clip=5.0, center=None, scale=None):
    """'No self-reference': standardise with global constants (e.g. training-set
    median/MAD of each feature) supplied by the caller."""
    F = np.asarray(F, dtype=np.float64)
    z = np.zeros_like(F)
    z[ref_end:] = (F[ref_end:] - center) / scale
    return np.clip(np.nan_to_num(z, nan=0.0), -clip, clip)


def cusum(z, k=1.0, sign=1.0):
    """One-sided CUSUM per column: S_y = max(0, S_{y-1} + sign*z_y - k)."""
    z = np.asarray(z, dtype=np.float64)
    one_d = z.ndim == 1
    if one_d:
        z = z[:, None]
    sign = np.broadcast_to(np.asarray(sign, dtype=np.float64), (z.shape[1],))
    S = np.zeros_like(z)
    s = np.zeros(z.shape[1])
    for y in range(z.shape[0]):
        s = np.maximum(0.0, s + sign * z[y] - k)
        S[y] = s
    return S[:, 0] if one_d else S


def cusum_drift(z, k=0.5, sign=1.0, alpha=0.05):
    """Drift-tuned variant: CUSUM on an EWMA-smoothed z (slow changes, e.g. blunting)."""
    z = np.asarray(z, dtype=np.float64)
    zs = np.zeros_like(z)
    acc = np.zeros(z.shape[1:])
    for y in range(z.shape[0]):
        acc = (1 - alpha) * acc + alpha * z[y]
        zs[y] = acc
    return cusum(zs / np.sqrt(alpha / (2 - alpha)), k=k, sign=sign)


def to_probability(S, s0=10.0):
    """Monotone map of a non-negative statistic to [0, 1): S / (S + s0)."""
    S = np.asarray(S, dtype=np.float64)
    return S / (S + s0)   # avoids saturating to exactly 1.0 for large S
