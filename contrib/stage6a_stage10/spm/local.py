"""Stage 5 candidate B: local multiscale change detector.

For six per-row channels, the robust median of the most recent W rows is compared
with the median of the W rows just before them (W = 16 and 64). Only rows already
measured enter either window. Differences are standardised with clean fitting
statistics of the same pitch, compressed with asinh, averaged within feature
families, and the two strongest families give a per-window score. The score is
the mean of the per-row maximum over windows across the last 8 rows, so nothing
older than 2 x 64 + 8 rows can influence it: no accumulation against the start of
the scan, and no absorbing state.

LocalCore is the only scoring code; cached inference and the streaming detector
both call it. It never receives a row index, label or scan identity.
"""

from collections import deque
import json

import numpy as np

from . import ROOT, features

# (channel, family, rise only)
CHANNELS = (
    ("app_log_radius", "radius", True),
    ("rough", "morphology", False),
    ("curv10_peak", "morphology", False),
    ("band_high", "spectral", False),
    ("acf_len", "spectral", False),
    ("tr_decorr", "trace_retrace", False),
)
NAMES = tuple(c[0] for c in CHANNELS)
FAMILIES = ("radius", "morphology", "spectral", "trace_retrace")
_FAMILY = np.array([FAMILIES.index(c[1]) for c in CHANNELS])
_UP = np.array([c[2] for c in CHANNELS])
_AT = np.array([features.BASE_NAMES.index(n) for n in NAMES])

# Fixed before any Stage 5 evaluation (configs/stage5_candidates.json).
WINDOWS = (16, 64)
MIN_FRACTION = 0.25
WARMUP_ROWS = 96
PERSISTENCE_ROWS = 8
TOP_FAMILIES = 2
NORM_QUANTILE = 0.95
SCALE_FLOOR = 1e-3
TEMPLATE_ROWS = (0, 128)
SHARPNESS = 4.0
HISTORY = 2 * max(WINDOWS)
CLEAN_OUTPUT = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
SELECTED_PATH = ROOT / "configs/stage5_local.json"


def pitch_key(pixel_size_nm):
    return f"{float(pixel_size_nm):g}"


def channel_values(base_row):
    """The six channels of one row of (float32) Stage 1 base values."""
    return np.asarray(base_row, dtype=np.float64)[_AT]


def window_scores(z):
    """[window] score before normalisation: mean of the two strongest families.
    z is [window, channel]; missing entries are NaN. NaN if a window has none."""
    evidence = np.where(_UP, np.maximum(z, 0.0), np.abs(z))
    out = np.full(len(WINDOWS), np.nan)
    for i in range(len(WINDOWS)):
        row = evidence[i]
        family = [row[(_FAMILY == f) & np.isfinite(row)].mean()
                  for f in range(len(FAMILIES)) if ((_FAMILY == f) & np.isfinite(row)).any()]
        if family:
            out[i] = np.mean(sorted(family)[-TOP_FAMILIES:])
    return out


class LocalCore:
    """step(values) -> (score >= 0, signed vector). One per scan.

    params["pitch"][key] holds center and scale [window][channel], norm [window]
    and optionally templates [class 1-4][window * channel].
    """

    def __init__(self, params, pixel_size_nm):
        key = pitch_key(pixel_size_nm)
        if key not in params["pitch"]:
            raise ValueError(f"no fitted statistics for {key} nm/px")
        stats = params["pitch"][key]
        self.center = np.asarray(stats["center"], dtype=np.float64)
        self.scale = np.asarray(stats["scale"], dtype=np.float64)
        self.norm = np.asarray(stats["norm"], dtype=np.float64)
        templates = stats.get("templates")
        self.templates = None if templates is None else np.asarray(templates, dtype=np.float64)
        self.buffer = np.full((HISTORY, len(NAMES)), np.nan)
        self.rows = 0
        self.recent = deque(maxlen=PERSISTENCE_ROWS)
        self.best = -np.inf
        self.latched = np.zeros(len(WINDOWS) * len(NAMES))
        self.contrast = np.full((len(WINDOWS), len(NAMES)), np.nan)  # last raw differences
        self.window_x = np.full(len(WINDOWS), np.nan)                 # last normalised window scores

    def _contrasts(self):
        out = np.full((len(WINDOWS), len(NAMES)), np.nan)
        for i, w in enumerate(WINDOWS):
            if self.rows < 2 * w:
                continue
            recent, before = self.buffer[-w:], self.buffer[-2 * w:-w]
            need = int(w * MIN_FRACTION)
            ok = (np.isfinite(recent).sum(axis=0) >= need) & (np.isfinite(before).sum(axis=0) >= need)
            if ok.any():
                out[i, ok] = np.nanmedian(recent[:, ok], axis=0) - np.nanmedian(before[:, ok], axis=0)
        return out

    def step(self, values):
        t = self.rows
        self.buffer[:-1] = self.buffer[1:]
        self.buffer[-1] = np.asarray(values, dtype=np.float64)
        self.rows += 1
        if t < WARMUP_ROWS:
            return 0.0, np.zeros(len(WINDOWS) * len(NAMES))
        self.contrast = self._contrasts()
        z = np.arcsinh((self.contrast - self.center) / self.scale)
        self.window_x = window_scores(z) / self.norm
        x = float(np.nanmax(self.window_x)) if np.isfinite(self.window_x).any() else 0.0
        self.recent.append(x)
        score = float(np.mean(self.recent))
        signed = np.nan_to_num(z, nan=0.0).ravel()
        if score > self.best:
            self.best, self.latched = score, signed
        return score, signed

    def outputs(self, score):
        """p_deg = score / (1 + score): monotone, NOT a probability of degradation.
        Classes split p_deg by similarity of the strongest-evidence vector so far."""
        p_deg = score / (1.0 + score)
        weights = np.full(4, 0.25)
        length = np.linalg.norm(self.latched)
        if self.templates is not None and length > 0:
            size = np.linalg.norm(self.templates, axis=1) * length
            similarity = np.divide(self.templates @ self.latched, size, out=np.zeros(4), where=size > 0)
            logits = SHARPNESS * similarity
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
        return p_deg, np.concatenate([[1.0 - p_deg], p_deg * weights])


def run_cached(params, pixel_size_nm, base):
    """p_deg (rows,), class_probs (rows, 5) from cached Stage 1 base values."""
    core = LocalCore(params, pixel_size_nm)
    p_deg = np.empty(len(base))
    probs = np.empty((len(base), 5))
    for t, row in enumerate(base):
        score, _ = core.step(channel_values(row))
        p_deg[t], probs[t] = core.outputs(score) if t >= WARMUP_ROWS else (0.0, CLEAN_OUTPUT)
    return p_deg, probs


def load_params(path=SELECTED_PATH):
    params = json.loads(path.read_text())
    if params["feature_config_hash"] != features.config_hash():
        raise RuntimeError("statistics were fitted on a different feature configuration")
    return params


class LocalDetector:
    """Official interface: detector.step(y, row_trace, row_retrace).

    Uses only pixel_size_nm and n_columns from scan_info. Rows 0-95 return clean.
    """

    path = SELECTED_PATH

    def __init__(self, scan_info, params=None):
        params = load_params(self.path) if params is None else params
        pitch = scan_info["pixel_size_nm"]
        self.core = LocalCore(params, pitch)
        self.extractor = features.CausalFeatureExtractor(pitch, scan_info.get("n_columns", 1024))

    def step(self, y, row_trace, row_retrace):
        if y != self.core.rows:
            raise ValueError("lines must arrive in order, starting at 0")
        self.extractor.step(row_trace, row_retrace)
        score, _ = self.core.step(channel_values(self.extractor.base.astype(np.float32)))
        if y < WARMUP_ROWS:
            return 0.0, CLEAN_OUTPUT.copy()
        return self.core.outputs(score)
