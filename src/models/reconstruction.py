"""Post-scan tip-radius and surface reconstruction for Challenge 3.10 (finalize-compatible).

Radius is scored only on true classes 1-2 (blunting, fracture) over rows y >= y0, and
finalize() runs after the last line, so reconstruction may use the WHOLE scan. It does not
need to follow the causal trigger or the predicted class.

Inputs are per-line one-sided tip bounds (nm, nan = uninformative line):
  cert[y]  = exp(official evaluation.baseline.apparent_log_radius(line y))
  flank[y] = src.features.tip_bounds.FlankBoundStream bound attached to line y
A detector that already computes them while streaming can pass them in. Otherwise they are
computed here from the stored lines.

Surface: Villarrubia erosion of the levelled image by a sphere-capped cone with the estimated
radius per line (the official baseline's `erode_rows`, with our radius).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src import paths

R0_NM = 2.0
WINDOWS = (31, 101, 301)


def isotonic_up(values):
    """Least-squares non-decreasing fit; nan-safe (nan filled forward/backward, then R0)."""
    v = pd.Series(np.asarray(values, dtype=float)).ffill().bfill().fillna(R0_NM).to_numpy()
    return IsotonicRegression(increasing=True).fit_transform(np.arange(v.size), v)


def _rq(logv, q, w, center=True):
    return pd.Series(logv).rolling(w, center=center, min_periods=max(3, w // 10)).quantile(q).to_numpy()


def offline_line_features(cert, flank, pitch_nm):
    """Per-line feature matrix (N, d) from the whole scan's bound sequences (offline)."""
    n = len(cert)
    lc, lf = np.log(np.asarray(cert, float)), np.log(np.asarray(flank, float))
    cols = []
    for logv in (lc, lf):
        fin = np.isfinite(logv).astype(float)
        for w in WINDOWS:
            for q in (0.1, 0.25, 0.5):
                cols.append(_rq(logv, q, w))
            cols.append(pd.Series(fin).rolling(w, center=True, min_periods=1).mean().to_numpy())
        # trailing (past) and leading (future) windows around each line
        cols.append(_rq(logv, 0.25, 101, center=False))
        cols.append(_rq(logv[::-1], 0.25, 101, center=False)[::-1])
        ref = logv[:103][np.isfinite(logv[:103])]
        allf = logv[np.isfinite(logv)]
        cols.append(np.full(n, np.median(ref) if ref.size else np.nan))
        cols.append(np.full(n, np.quantile(allf, 0.1) if allf.size else np.nan))
        cols.append(np.full(n, np.quantile(allf, 0.9) if allf.size else np.nan))
        tail = logv[-200:][np.isfinite(logv[-200:])]
        cols.append(np.full(n, np.quantile(tail, 0.25) if tail.size else np.nan))
    cols.append(np.full(n, float(pitch_nm)))
    cols.append(np.arange(n) / n)
    return np.column_stack(cols)


def compute_bounds(trace_lines, retrace_lines, pitch_nm):
    """Per-line cert and flank bounds (nm) using the official certificate and exp03's flank stream."""
    paths.use_official_code()
    from evaluation.baseline import apparent_log_radius
    from src.features.tip_bounds import FlankBoundStream

    stream = FlankBoundStream(pitch_nm)
    n = len(trace_lines)
    cert, flank = np.empty(n), np.empty(n)
    for y, (t, r) in enumerate(zip(trace_lines, retrace_lines)):
        cert[y] = np.exp(apparent_log_radius(t, r, pitch_nm))
        flank[y] = stream.update(t, r)
    return cert, flank


def radius_from_bounds(cert, flank, pitch_nm, model=None, *, trigger_line=-1, gain=1.0):
    """Estimated effective radius per line (nm).

    With a fitted regressor (`model`, E5): per-line prediction -> isotonic non-decreasing.
    Without one: R0 before the trigger, then gain * rolling low quantile of cert,
    made non-decreasing (E3 fallback); R0 everywhere if there is no trigger.
    """
    n = len(cert)
    if model is not None:
        pred = model.predict(offline_line_features(cert, flank, pitch_nm))
        return np.clip(isotonic_up(pred), R0_NM, 45.0)
    est = np.full(n, R0_NM)
    if trigger_line >= 0:
        track = gain * np.exp(_rq(np.log(np.asarray(cert, float)), 0.25, 101))[trigger_line:]
        est[trigger_line:] = np.maximum(isotonic_up(track), R0_NM)
    return est


def surface_from_radius(trace_lines, retrace_lines, radius_per_line, pitch_nm, *, depth_nm=12.0,
                        alpha_deg=15.0, quantise=1.25):
    """Levelled image eroded by the estimated per-line sphere-capped cone (official helpers)."""
    paths.use_official_code()
    from evaluation.baseline import erode_rows, level_image

    image = level_image(np.asarray(trace_lines), np.asarray(retrace_lines))
    r = np.asarray(radius_per_line, float)
    if quantise:
        r = R0_NM * quantise ** np.round(np.log(r / R0_NM) / np.log(quantise))
    depth = min(depth_nm, float(np.ptp(image)))
    return erode_rows(image, r, pitch_nm, depth, alpha_deg) if depth > 0 else image


def reconstruct(trace_lines, retrace_lines, pitch_nm, trigger_line=-1, class_id=0, *, bounds=None,
                model=None, gain=1.0, surface=True):
    """finalize()-compatible output: {"tip_radius_per_line": (N,), "surface": (N, Nx)} float32.

    class_id is accepted for interface stability. The radius estimate does not depend on it,
    because radius is scored on true classes 1-2 whatever the prediction.
    """
    t0 = time.perf_counter()
    cert, flank = bounds if bounds is not None else compute_bounds(trace_lines, retrace_lines, pitch_nm)
    radius = radius_from_bounds(cert, flank, pitch_nm, model, trigger_line=trigger_line, gain=gain)
    out = {"tip_radius_per_line": radius.astype(np.float32)}
    if surface:
        out["surface"] = surface_from_radius(trace_lines, retrace_lines, radius, pitch_nm).astype(np.float32)
    out["_seconds"] = time.perf_counter() - t0
    return out
