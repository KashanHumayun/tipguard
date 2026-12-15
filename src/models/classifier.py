"""Degradation-type classifier (classes 1-4) for TipGuard — exp05.

Scoring context: the official predicted class is 0 when the detector never
triggered, else 1 + argmax(class_probs[last line][1:5]). The class decision is
therefore taken at the LAST line and may use every line up to it. Clean vs
degraded is the detector's job; this module only types a detected change.

Physics behind the descriptors (all computed from lines <= `upto`):
* blunting  : the tip radius ramps up after onset -> sharpness features
              (hf fraction, max slope, apparent radius) drift gradually
              (low "rise fraction" early after the change line).
* fracture  : a step in radius and/or a flattened apex at onset -> the same
              features jump immediately (rise fraction ~ 1).
* double tip: a second apex at a lab-frame offset (du, dv) copies every
              feature -> new off-centre peaks in the 2D autocorrelation of
              the slope image, little change in apparent apex radius.
* debris    : one of 10 fixed, mostly asymmetric shapes -> lobes / ghosts and
              left/right slope asymmetry, often a strong hf loss.

API
---
ClassAccumulator(pixel_size_nm)         # one per scan, fed every line
    .update(y, row_trace, row_retrace)  # state uses lines <= y only
    .descriptors(change_line)           # vector from stored lines
TypeClassifier.load(path) / .predict_proba(desc) -> 4 probabilities (classes 1..4)
class_probs(p_deg, probs4) -> 5-vector for a Detector.step return value
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import paths
from src.features.line_features import FEATURE_NAMES, LineFeatureStream, level_rows

paths.use_official_code()
from evaluation.baseline import apparent_log_radius  # noqa: E402

KEY_FEATURES = ("hf_frac_nm", "hf_frac_px", "slope_q99", "grad_energy", "ac_lag1",
                "peak_width_q10_nm", "ac_secondary", "rough_local", "adj_corr")
SHAPE_FEATURES = ("hf_frac_nm", "slope_q99")
PRE_MAX = 300          # lines before the change line used as the "pre" window
POST_MAX = 400         # lines after the change line used for the ghost block
EARLY = 40             # lines after the change line used for the rise fraction
LATE = 150             # last lines used as the "settled" post level
CLIP = 20.0

DESCRIPTOR_NAMES = (
    tuple(f"dz_{f}" for f in KEY_FEATURES)
    + ("cert_delta", "cert_inform_delta", "cert_rise")
    + tuple(f"rise_{f}" for f in SHAPE_FEATURES)
    + ("trend_hf_frac_nm",)
    + ("ghost_ac_gain", "ghost_offset_nm")
    + ("asym_x_delta", "dz_slope_y_q99")
)
_COL = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _robust(pre):
    pre = pre[np.isfinite(pre)]
    if pre.size < 5:
        return np.nan, np.nan
    med = np.median(pre)
    return med, 1.4826 * np.median(np.abs(pre - med)) + 1e-9


def _dz(pre, post):
    med, sc = _robust(pre)
    post = post[np.isfinite(post)]
    if not np.isfinite(med) or post.size < 3:
        return 0.0
    return float(np.clip((np.median(post) - med) / sc, -CLIP, CLIP))


def _rise_fraction(pre, post):
    """(early post level - pre) / (late post level - pre): ~1 for a step, small for a ramp."""
    pre, post = pre[np.isfinite(pre)], post
    if pre.size < 5 or np.isfinite(post).sum() < EARLY + 10:
        return 0.5
    base = np.median(pre)
    early = np.nanmedian(post[:EARLY])
    late = np.nanmedian(post[-LATE:]) if post.size >= EARLY + LATE else np.nanmedian(post[EARLY:])
    den = late - base
    _, sc = _robust(pre)
    if not np.isfinite(den) or abs(den) < 2 * sc:
        return 0.5          # no settled change: uninformative
    return float(np.clip((early - base) / den, -1.0, 2.0))


def _trend(post):
    """Normalised linear trend of a post window (fraction of range per 100 lines)."""
    v = np.isfinite(post)
    if v.sum() < 30:
        return 0.0
    y = np.arange(post.size)[v]
    z = post[v]
    rng = np.percentile(z, 95) - np.percentile(z, 5) + 1e-12
    return float(np.clip(np.polyfit(y, z, 1)[0] * 100.0 / rng, -5, 5))


def _slope_ac(block, max_lag):
    """2D autocorrelation (normalised) of the x-slope image, central (2L+1)^2 window."""
    s = np.diff(block, axis=1)
    s = s - s.mean()
    ny, nx = s.shape
    f = np.fft.rfft2(s, s=(2 * ny, 2 * nx))
    ac = np.fft.irfft2(np.abs(f) ** 2, s=(2 * ny, 2 * nx))
    ac = np.fft.fftshift(ac)
    cy, cx = ny, nx
    if ac[cy, cx] <= 0:
        return None
    win = ac[cy - max_lag:cy + max_lag + 1, cx - max_lag:cx + max_lag + 1] / ac[cy, cx]
    return win


def _ghost(main, c, end, pitch):
    """Largest new off-centre autocorrelation peak (post - pre) and its offset (nm)."""
    pre = main[max(0, c - PRE_MAX):c]
    post = main[c:min(end + 1, c + POST_MAX)]
    if pre.shape[0] < 30 or post.shape[0] < 30:
        return 0.0, 0.0
    L = min(max(4, int(round(64.0 / pitch))), pre.shape[0] - 1, post.shape[0] - 1, main.shape[1] - 2)
    a, b = _slope_ac(pre, L), _slope_ac(post, L)
    if a is None or b is None:
        return 0.0, 0.0
    d = b - a
    yy, xx = np.mgrid[-L:L + 1, -L:L + 1]
    d[(np.abs(yy) <= 1) & (np.abs(xx) <= 1)] = -np.inf
    i = np.unravel_index(np.argmax(d), d.shape)
    return float(d[i]), float(np.hypot(yy[i], xx[i]) * pitch)


def _asym_rows(rows):
    """Per-row log ratio of steepest rising vs steepest falling x-slope."""
    s = np.diff(rows, axis=1)
    up = np.quantile(np.maximum(s, 0), 0.99, axis=1) + 1e-9
    dn = np.quantile(np.maximum(-s, 0), 0.99, axis=1) + 1e-9
    return np.log(up / dn)


def _slope_y_rows(rows, pitch):
    if rows.shape[0] < 2:
        return np.full(rows.shape[0], np.nan)
    d = np.abs(np.diff(rows, axis=0)) / pitch
    return np.concatenate([[np.nan], np.quantile(d, 0.99, axis=1)])


def descriptors_from_arrays(main, F, cert, change_line, upto, pitch):
    """Descriptor vector from per-line arrays restricted to lines <= upto.

    main : (n, Nx) levelled min(trace, retrace) rows; F : (n, 17) exp01 features;
    cert : (n,) official apparent log radius (nan = uninformative line).
    """
    end = int(upto)
    c = int(np.clip(change_line, 1, end))
    lo = max(0, c - PRE_MAX)
    out = []
    for f in KEY_FEATURES:
        col = F[:end + 1, _COL[f]]
        out.append(_dz(col[lo:c], col[c:]))
    cr = cert[:end + 1]
    pre_c, post_c = cr[lo:c], cr[c:]
    out.append(float(np.nanmedian(post_c) - np.nanmedian(pre_c))
               if np.isfinite(pre_c).sum() >= 5 and np.isfinite(post_c).sum() >= 5 else 0.0)
    out.append(float(np.mean(~np.isfinite(post_c)) - np.mean(~np.isfinite(pre_c))))
    out.append(_rise_fraction(pre_c, post_c))
    for f in SHAPE_FEATURES:
        col = F[:end + 1, _COL[f]]
        out.append(_rise_fraction(col[lo:c], col[c:]))
    out.append(_trend(F[c:end + 1, _COL["hf_frac_nm"]]))
    out.extend(_ghost(main[:end + 1], c, end, pitch))
    asym = _asym_rows(main[lo:end + 1])
    k = c - lo
    out.append(float(np.median(asym[k:]) - np.median(asym[:k])) if k >= 5 else 0.0)
    sy = _slope_y_rows(main[lo:end + 1], pitch)
    out.append(_dz(sy[:k], sy[k:]))
    v = np.asarray(out, dtype=np.float64)
    return np.where(np.isfinite(v), v, 0.0)


def main_rows(trace, retrace):
    """Same channel as exp01 image_features: levelled min of levelled trace/retrace."""
    return level_rows(np.minimum(level_rows(trace), level_rows(retrace)))


class ClassAccumulator:
    """Per-scan streaming state. Everything stored comes from lines <= current y."""

    def __init__(self, pixel_size_nm, n_lines=1024, n_columns=1024):
        self.pitch = float(pixel_size_nm)
        self.main = np.empty((n_lines, n_columns), np.float64)
        self.F = np.empty((n_lines, len(FEATURE_NAMES)), np.float64)
        self.cert = np.empty(n_lines, np.float64)
        self._feat = LineFeatureStream(self.pitch)
        self.y = -1

    def update(self, y, row_trace, row_retrace):
        if y != self.y + 1:
            raise ValueError("lines must arrive in order")
        t = np.asarray(row_trace, dtype=np.float64)[None]
        r = np.asarray(row_retrace, dtype=np.float64)[None]
        self.main[y] = main_rows(t, r)[0]
        self.F[y] = self._feat.step(row_trace, row_retrace)
        self.cert[y] = apparent_log_radius(row_trace, row_retrace, self.pitch)
        self.y = y

    def descriptors(self, change_line):
        if self.y < 0:
            return np.zeros(len(DESCRIPTOR_NAMES))
        return descriptors_from_arrays(self.main, self.F, self.cert, change_line, self.y, self.pitch)


class TypeClassifier:
    """Standardised multinomial logistic regression over DESCRIPTOR_NAMES (+ pitch flag)."""

    def __init__(self, mean, scale, coef, intercept, names=DESCRIPTOR_NAMES):
        self.mean, self.scale = np.asarray(mean), np.asarray(scale)
        self.coef, self.intercept = np.asarray(coef), np.asarray(intercept)
        self.names = tuple(names)

    @staticmethod
    def design(desc, pitch):
        return np.concatenate([np.atleast_2d(desc), np.full((np.atleast_2d(desc).shape[0], 1),
                                                            float(pitch == 5.0))], axis=1)

    def predict_proba(self, desc, pitch):
        x = (self.design(desc, pitch) - self.mean) / self.scale
        logit = x @ self.coef.T + self.intercept
        logit -= logit.max(axis=1, keepdims=True)
        p = np.exp(logit)
        return (p / p.sum(axis=1, keepdims=True))[0]

    def save(self, path):
        Path(path).write_text(json.dumps({k: np.asarray(getattr(self, k)).tolist()
                                          for k in ("mean", "scale", "coef", "intercept")}
                                         | {"names": list(self.names)}, indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"], d["names"])


def class_probs(p_deg, probs4):
    """Detector step() class vector: p(clean) = 1 - p_deg, rest split by the type model."""
    probs4 = np.asarray(probs4, dtype=np.float64)
    probs4 = probs4 / probs4.sum()
    out = np.empty(5)
    out[0] = 1.0 - float(p_deg)
    out[1:] = float(p_deg) * probs4
    return out
