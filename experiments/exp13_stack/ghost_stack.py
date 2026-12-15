"""EXP13 per-line ghost features: two causal trackers (corr, pd) + causal running summaries.

Row y uses only rows <= y (trackers are streaming; summaries are running max / EWMA).
Columns: for tracker t in (corr, pd) and s in (s_max, s_top10, s_pos): raw, runmax, ewma16.
NaN before the trackers' reference period ends (HGB handles NaN natively).
"""
import numpy as np

from src.features.ghost_features import GhostCorrelationTracker, PeakDropTipTracker

KEYS = ("s_max", "s_top10", "s_pos")
TRACKERS = ("corr", "pd")  # envelope tracker dropped: ~300 ms/line at 1 nm/px (infeasible), flagged negative in exp02
RAW_COLS = [f"{t}_{k}" for t in TRACKERS for k in KEYS]
GHOST_COLUMNS = RAW_COLS + [f"runmax_{c}" for c in RAW_COLS] + [f"ewma16_{c}" for c in RAW_COLS]
PD_KW = dict(max_peaks=8, min_prominence_nm=0.5, noise_factor=4.0, scale_floor_nm=0.5)
COMMON = dict(max_offset_nm=65.0, ref_lines=103, ewma_lines=16.0)


def make_trackers(nx, pitch):
    return (GhostCorrelationTracker(nx, pitch, **COMMON),
            PeakDropTipTracker(nx, pitch, **COMMON, **PD_KW))


def summaries(raw, alpha=1 / 16.0):
    """Causal running max and EWMA over finite values; raw (n, 9) -> (n, 27)."""
    n, c = raw.shape
    rmax = np.full((n, c), np.nan)
    ew = np.full((n, c), np.nan)
    cm = np.full(c, np.nan)
    ce = np.full(c, np.nan)
    for y in range(n):
        r = raw[y]
        ok = np.isfinite(r)
        cm = np.where(ok, np.where(np.isfinite(cm), np.maximum(cm, r), r), cm)
        ce = np.where(ok, np.where(np.isfinite(ce), (1 - alpha) * ce + alpha * r, r), ce)
        rmax[y], ew[y] = cm, ce
    return np.hstack([raw, rmax, ew])


def ghost_features(trace, retrace, pitch):
    trace, retrace = np.asarray(trace), np.asarray(retrace)
    trs = make_trackers(trace.shape[1], pitch)
    raw = np.full((trace.shape[0], len(RAW_COLS)), np.nan)
    for y in range(trace.shape[0]):
        for i, t in enumerate(trs):
            out = t.step(trace[y], retrace[y])
            for j, k in enumerate(KEYS):
                raw[y, i * 3 + j] = out[k]
    return summaries(raw)
