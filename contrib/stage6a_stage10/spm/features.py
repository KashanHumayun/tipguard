"""Causal row-streaming features for tip-degradation detection.

One implementation serves online use and caching: the extractor receives one
trace/retrace row pair at a time and returns one feature vector. It is never
given a row index, a label or a scan identity, and it keeps only past rows.
Definitions are in FEATURES.md. Lengths are in nm.
"""

from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from . import UPSTREAM
from evaluation import baseline
from evaluation.baseline import apparent_log_radius

CONFIG = {
    "windows": (8, 32, 96),
    "level_window": 32,
    "persist_window": 96,
    "persist_threshold": 2.0,
    "reference_rows": 96,        # rows 0..95; change features exist from row 95 on
    "min_valid_fraction": 0.25,  # of a window, for a median to be defined
    "change_clip": 50.0,
    "coarse_step_nm": 10.0,
    "bands_nm": {"fine": (2.0, 10.0), "high": (10.0, 40.0),
                 "mid": (40.0, 160.0), "low": (160.0, 1e9)},
    "acf_lags_nm": (10.0, 40.0),
    "lag_search_nm": 20.0,
    "lag_min_correlation": 0.2,
    "ghost_min_nm": 5.0,
    "ghost_max_nm": 45.0,
    "ghost_windows": (32, 96),
}

# name: smallest reference scale used to normalise a change in that feature.
# Rows of a stationary reference (grating, bare substrate) can be nearly
# identical, so the observed spread alone would make any later change huge.
# 0.05 decade is about 12 %. Set on fitting data to keep clipping below 1 %.
BASE_FLOORS = {
    # A. morphology
    "rough": 0.05, "range": 0.05, "asym": 0.05, "grad_med": 0.05, "grad_p95": 0.05,
    "grad10_p95": 0.05, "curv_peak": 0.05, "curv_pit": 0.05, "curv10_peak": 0.05,
    # B. spatial frequency
    "band_fine": 0.05, "band_high": 0.05, "band_mid": 0.05, "band_low": 0.05,
    "acf_len": 0.05, "acf_10nm": 0.05, "acf_40nm": 0.05,
    # C. trace-retrace
    "tr_resid_mad": 0.05, "tr_resid_p99": 0.05, "tr_decorr": 0.1, "tr_lag": 0.25,
    # D. physical
    "app_log_radius": 0.05,
}
BASE_NAMES = tuple(BASE_FLOORS)
TEMPORAL = ("lvl32", "d8", "d32", "d96", "persist96")
GHOST_NAMES = ("ghost_excess32", "ghost_excess96", "ghost_peak96", "ghost_lag96")
INDICATOR_NAMES = ("radius_missing32", "pitch_is_5nm")
FEATURE_NAMES = (tuple(f"{b}__{s}" for b in BASE_NAMES for s in TEMPORAL)
                 + GHOST_NAMES + INDICATOR_NAMES)

_FLOOR_ARRAY = np.array([BASE_FLOORS[n] for n in BASE_NAMES])
_FLAT_NM = 1e-6
_GHOST_FFT = 2048


def config_hash():
    """Identifies the configuration and every source that determines a value."""
    digest = hashlib.sha256()
    digest.update(json.dumps(CONFIG, sort_keys=True).encode())
    for path in (Path(__file__), Path(baseline.__file__)):
        digest.update(path.read_bytes())
    digest.update(np.__version__.encode())
    return digest.hexdigest()


def _robust_std(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def _nan_median(values, need):
    """Column medians ignoring nan; nan where fewer than `need` values exist."""
    ordered = np.sort(values, axis=0)  # nan sorts last
    n = np.isfinite(values).sum(axis=0)
    columns = np.arange(values.shape[1])
    median = 0.5 * (ordered[np.maximum(n - 1, 0) // 2, columns] + ordered[n // 2, columns])
    return np.where(n >= need, median, np.nan)


class CausalFeatureExtractor:
    """extractor.step(row_trace, row_retrace) -> float32 array of FEATURE_NAMES.

    Rows must be fed in acquisition order. After step, .base holds the per-row
    values (BASE_NAMES) of that row. The only scan property used is the pitch.
    """

    def __init__(self, pixel_size_nm, n_columns=1024):
        self.pitch = p = float(pixel_size_nm)
        self.n = n = int(n_columns)
        self.rows = 0
        self.base = None

        x = np.linspace(-1.0, 1.0, n)
        self._basis = np.linalg.qr(np.stack([np.ones(n), x, x * x], axis=1))[0]
        self._coarse = max(1, int(round(CONFIG["coarse_step_nm"] / p)))
        self._window = np.hanning(n)
        k = np.arange(n // 2 + 1)
        wavelength = np.full(k.size, np.inf)
        wavelength[1:] = n * p / k[1:]
        self._bands = {name: (wavelength >= lo) & (wavelength < hi) & (k > 0)
                       for name, (lo, hi) in CONFIG["bands_nm"].items()}
        self._lag_px = int(np.ceil(CONFIG["lag_search_nm"] / p))

        depth = CONFIG["windows"][-1]
        self._history = np.full((depth, len(BASE_NAMES)), np.nan)
        self._reference = self._scale = None

        reach = int(np.ceil(CONFIG["ghost_max_nm"] / p))
        self._reach = reach
        self._spectra = deque(maxlen=reach + 1)  # newest first
        self._ghost = np.zeros((max(CONFIG["ghost_windows"]), reach + 1, 2 * reach + 1))
        self._ghost_reference_sum = np.zeros((reach + 1, 2 * reach + 1))
        self._ghost_reference = None
        d = np.arange(reach + 1)[:, None]
        dx = np.arange(-reach, reach + 1)[None, :]
        distance = p * np.hypot(dx, d)
        self._distance = distance
        self._annulus = ((distance >= CONFIG["ghost_min_nm"]) & (distance <= CONFIG["ghost_max_nm"])
                         & ((d > 0) | (dx > 0)))

    # -- per-row values ------------------------------------------------------
    def _detrend(self, line):
        """Remove offset, tilt and bow of this line alone."""
        z = line - self._basis @ (self._basis.T @ line)
        return z if np.ptp(z) > _FLAT_NM else np.zeros_like(z)

    def _row_features(self, a, b):
        p, out = self.pitch, {}
        difference = a - b
        offset = np.median(difference)
        z = self._detrend(np.minimum(a, b + offset))

        # A. morphology
        low, middle, high = np.percentile(z, (2, 50, 98))
        out["rough"] = np.log10(_robust_std(z) + 1e-3)
        out["range"] = np.log10(high - low + 1e-3)
        out["asym"] = (high + low - 2 * middle) / (high - low) if high - low > _FLAT_NM else np.nan
        slope = np.abs(np.diff(z)) / p
        out["grad_med"] = np.log10(np.median(slope) + 1e-4)
        out["grad_p95"] = np.log10(np.percentile(slope, 95) + 1e-4)
        k = self._coarse
        out["grad10_p95"] = np.log10(np.percentile(np.abs(z[k:] - z[:-k]) / (k * p), 95) + 1e-4)
        curvature = (z[2:] - 2 * z[1:-1] + z[:-2]) / p ** 2
        out["curv_peak"] = np.log10(np.percentile(np.maximum(-curvature, 0), 98) + 1e-5)
        out["curv_pit"] = np.log10(np.percentile(np.maximum(curvature, 0), 98) + 1e-5)
        coarse = (z[2 * k:] - 2 * z[k:-k] + z[:-2 * k]) / (k * p) ** 2
        out["curv10_peak"] = np.log10(np.percentile(np.maximum(-coarse, 0), 98) + 1e-5)

        # B. spatial frequency
        w = self._window
        power = np.abs(np.fft.rfft(z * w)) ** 2 / (self.n * np.sum(w * w))
        power[1:-1] *= 2  # one-sided
        for name, mask in self._bands.items():
            out[f"band_{name}"] = np.log10(power[mask].sum() + 1e-8) if mask.any() else np.nan
        spectrum = np.fft.rfft(z, 2 * self.n)
        acf = np.fft.irfft(np.abs(spectrum) ** 2)[:self.n // 2]
        out["acf_len"] = out["acf_10nm"] = out["acf_40nm"] = np.nan
        if acf[0] > 0:
            acf = acf / acf[0]
            below = np.flatnonzero(acf < np.exp(-1))
            if below.size:
                i = below[0]
                length = i - 1 + (acf[i - 1] - np.exp(-1)) / (acf[i - 1] - acf[i])
                out["acf_len"] = np.log10(length * p)
            for lag in CONFIG["acf_lags_nm"]:
                out[f"acf_{lag:g}nm"] = acf[int(round(lag / p))]

        # C. trace-retrace
        residual = np.abs(difference - offset)
        out["tr_resid_mad"] = np.log10(1.4826 * np.median(residual) + 1e-3)
        out["tr_resid_p99"] = np.log10(np.percentile(residual, 99) + 1e-3)
        za, zb = self._detrend(a), self._detrend(b)
        norm = np.sqrt(np.dot(za, za) * np.dot(zb, zb))
        out["tr_decorr"] = np.log10(max(1 - np.dot(za, zb) / norm, 0) + 1e-6) if norm > 0 else np.nan
        out["tr_lag"] = self._lag(np.diff(za), np.diff(zb))

        # D. physical (official baseline implementation)
        out["app_log_radius"] = apparent_log_radius(a, b, p)
        return np.array([out[name] for name in BASE_NAMES], dtype=np.float64), z

    def _lag(self, ga, gb):
        """Shift of retrace relative to trace in nm (+: retrace features at larger x)."""
        norm = np.sqrt(np.dot(ga, ga) * np.dot(gb, gb))
        if norm <= 0:
            return np.nan
        m, K = ga.size, self._lag_px
        c = np.array([np.dot(ga[max(0, -k):m - max(0, k)], gb[max(0, k):m - max(0, -k)])
                      for k in range(-K, K + 1)]) / norm
        i = int(np.argmax(c))
        if i in (0, 2 * K) or c[i] < CONFIG["lag_min_correlation"]:
            return np.nan
        curve = c[i - 1] - 2 * c[i] + c[i + 1]
        delta = 0.5 * (c[i - 1] - c[i + 1]) / curve if curve < 0 else 0.0
        return (i - K + delta) * self.pitch

    # -- ghost evidence ------------------------------------------------------
    def _ghost_counts(self, t, window):
        """Rows of the window ending at t that have a partner d rows earlier."""
        start = max(0, t - window + 1)
        d = np.arange(self._reach + 1)
        return np.maximum(0, t - np.maximum(start, d) + 1)[:, None]

    def _ghost_features(self, t, z):
        """2-D autocorrelation of the fast-axis gradient over causal windows."""
        u = np.diff(z)
        u = u - u.mean()
        self._spectra.appendleft((np.fft.rfft(u, _GHOST_FFT), float(np.dot(u, u))))
        current, energy = self._spectra[0]
        earlier = np.array([s for s, _ in self._spectra])
        energies = np.array([e for _, e in self._spectra])
        cross = np.fft.irfft(np.conj(earlier) * current, _GHOST_FFT)
        cross = np.concatenate([cross[:, -self._reach:], cross[:, :self._reach + 1]], axis=1)
        norm = np.sqrt(energy * energies)
        cross = np.divide(cross, norm[:, None], out=np.zeros_like(cross), where=norm[:, None] > 0)
        depth = len(self._ghost)
        frame = self._ghost[t % depth]
        frame[:] = 0
        frame[:len(cross)] = cross

        rows = CONFIG["reference_rows"]
        if t < rows:
            self._ghost_reference_sum += frame
        if t < rows - 1:
            return np.full(4, np.nan)
        if t == rows - 1:
            self._ghost_reference = self._ghost_reference_sum / self._ghost_counts(t, rows)

        def window_mean(window):
            index = np.arange(max(0, t - window + 1), t + 1) % depth
            total = self._ghost.sum(axis=0) if window == depth else self._ghost[index].sum(axis=0)
            return total / self._ghost_counts(t, window)

        short, long = (window_mean(w) for w in CONFIG["ghost_windows"])
        excess = [float((c - self._ghost_reference)[self._annulus].max()) for c in (short, long)]
        # where the new correlation appeared; the sample's own periodicity cancels
        rise = np.where(self._annulus, long - self._ghost_reference, -np.inf)
        lag = self._distance.flat[np.argmax(rise)]
        # local maxima; row d = -1 follows from the symmetry C(-d, dx) = C(d, -dx)
        extended = np.vstack([long[1, ::-1], long])
        peaks = (long == maximum_filter(extended, size=3, mode="nearest")[1:]) & self._annulus & (long > 0)
        height = long[peaks].max() if peaks.any() else 0.0
        return np.array(excess + [height, lag])

    # -- streaming interface -------------------------------------------------
    def step(self, row_trace, row_retrace):
        a = np.array(row_trace, dtype=np.float64)
        b = np.array(row_retrace, dtype=np.float64)
        if a.shape != (self.n,) or b.shape != (self.n,):
            raise ValueError(f"each row must hold {self.n} samples")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("row holds non-finite heights")
        t = self.rows
        self.rows += 1
        base, z = self._row_features(a, b)
        self.base = base
        depth = len(self._history)
        self._history[t % depth] = base
        radius_at = BASE_NAMES.index("app_log_radius")

        def recent(window):
            return np.arange(max(0, t - window + 1), t + 1) % depth

        def need(window):
            return max(2, int(np.ceil(window * CONFIG["min_valid_fraction"])))

        rows = CONFIG["reference_rows"]
        if t == rows - 1:  # rows 0..95 are all still in the ring buffer
            first = self._history[np.arange(rows) % depth]
            self._reference = _nan_median(first, need(rows))
            spread = 1.4826 * _nan_median(np.abs(first - self._reference), need(rows))
            self._scale = np.fmax(spread, _FLOOR_ARRAY)

        medians = {w: _nan_median(self._history[recent(w)], need(w)) for w in CONFIG["windows"]}
        temporal = np.full((len(BASE_NAMES), len(TEMPORAL)), np.nan)
        temporal[:, TEMPORAL.index("lvl32")] = medians[CONFIG["level_window"]]
        if self._reference is not None:
            clip = CONFIG["change_clip"]
            for w in CONFIG["windows"]:
                temporal[:, TEMPORAL.index(f"d{w}")] = np.clip(
                    (medians[w] - self._reference) / self._scale, -clip, clip)
            window = self._history[recent(CONFIG["persist_window"])]
            z_rows = (window - self._reference) / self._scale  # nan compares False
            valid = np.isfinite(z_rows).sum(axis=0)
            threshold = CONFIG["persist_threshold"]
            balance = (z_rows > threshold).sum(axis=0) - (z_rows < -threshold).sum(axis=0)
            temporal[:, TEMPORAL.index("persist96")] = np.where(
                valid >= need(CONFIG["persist_window"]), balance / np.maximum(valid, 1), np.nan)

        index = recent(CONFIG["level_window"])
        indicators = (np.mean(~np.isfinite(self._history[index, radius_at])),
                      float(self.pitch >= 5))
        vector = np.concatenate([temporal.ravel(), self._ghost_features(t, z), indicators])
        return vector.astype(np.float32)


def extract_scan(trace, retrace, pixel_size_nm):
    """Stream the rows of (n_rows, n_columns) arrays; return (features, base)."""
    extractor = CausalFeatureExtractor(pixel_size_nm, np.shape(trace)[1])
    features, base = [], []
    for a, b in zip(trace, retrace):
        features.append(extractor.step(a, b))
        base.append(extractor.base)
    return np.stack(features), np.stack(base).astype(np.float32)
