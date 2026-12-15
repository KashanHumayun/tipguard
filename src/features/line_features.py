"""Causal per-line features for SPM tip-degradation detection.

Every feature of scan line y depends only on line y (trace + retrace) and, for
adjacent-line features, on line y-1. Nothing is normalised over the image.
`image_features` evaluates the same per-line functions on a stack of rows for
speed; row y of its output depends only on rows <= y (tested in
tests/test_line_features.py).

Physical units: heights in nm, lateral positions converted with the pixel pitch
so 1 nm/px and 5 nm/px scans give comparable numbers where that makes sense.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, peak_widths

FEATURE_NAMES = (
    # gradient energy / slopes (main channel = min of levelled trace, retrace)
    "grad_energy", "slope_q50", "slope_q99",
    # spectral
    "hf_frac_px", "hf_frac_nm",
    # roughness
    "rough_local", "row_std",
    # peaks (narrowest features, apex sharpness)
    "peak_width_q10_nm", "peak_curv_q90", "n_peaks",
    # autocorrelation of the slope profile
    "ac_lag1", "ac_secondary",
    # adjacent-line similarity (uses line y-1)
    "adj_corr", "adj_resid",
    # trace - retrace family
    "tr_absdiff", "tr_std", "tr_slope_corr",
)

TRACE_RETRACE = ("tr_absdiff", "tr_std", "tr_slope_corr")


def level_rows(rows, degree=2):
    """Subtract a per-row polynomial in x (rows: (n, Nx)). Row-wise only."""
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    x = np.linspace(-1.0, 1.0, rows.shape[1])
    V = np.vander(x, degree + 1)
    coef, *_ = np.linalg.lstsq(V, rows.T, rcond=None)
    return rows - (V @ coef).T


def _rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.divide((a * b).sum(1), den, out=np.full(a.shape[0], np.nan), where=den > 0)


def _odd(n):
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def _peak_stats(row, pitch, noise):
    """Narrowest-peak width (nm), apex curvature quantile (1/nm), peak count."""
    prom = max(4.0 * noise, 0.3)
    peaks, props = find_peaks(row, prominence=prom)
    if peaks.size < 3:
        return np.nan, np.nan, float(peaks.size)
    widths = peak_widths(row, peaks, rel_height=0.5, prominence_data=(
        props["prominences"], props["left_bases"], props["right_bases"]))[0]
    inner = peaks[(peaks > 0) & (peaks < row.size - 1)]
    curv = -(row[inner - 1] - 2 * row[inner] + row[inner + 1]) / pitch ** 2
    return (float(np.quantile(widths * pitch, 0.10)),
            float(np.quantile(curv, 0.90)) if curv.size else np.nan,
            float(peaks.size))


def image_features(trace, retrace, pixel_size_nm):
    """Features for every row of a (partial) scan. Returns (n_rows, n_features).

    Row y uses rows y (and y-1 for adjacent-line features) only.
    """
    pitch = float(pixel_size_nm)
    t = level_rows(trace)
    r = level_rows(retrace)
    main = level_rows(np.minimum(t, r))           # removes parachuting tails
    n, nx = main.shape
    out = np.full((n, len(FEATURE_NAMES)), np.nan)
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    slope = np.diff(main, axis=1) / pitch          # dimensionless dz/dx
    a = np.abs(slope)
    out[:, col["grad_energy"]] = np.mean(slope ** 2, axis=1)
    out[:, col["slope_q50"]] = np.quantile(a, 0.5, axis=1)
    out[:, col["slope_q99"]] = np.quantile(a, 0.99, axis=1)

    # spectrum of the Hann-windowed levelled line
    spec = np.abs(np.fft.rfft(main * np.hanning(nx), axis=1)) ** 2
    k = np.fft.rfftfreq(nx, d=pitch)               # cycles / nm
    total = spec[:, 1:].sum(1)
    hf_px = k > (0.5 / pitch) / 4                  # wavelength < 8 px
    hf_nm = k > 1.0 / 30.0                         # wavelength < 30 nm
    out[:, col["hf_frac_px"]] = np.divide(spec[:, hf_px].sum(1), total, where=total > 0,
                                          out=np.full(n, np.nan))
    out[:, col["hf_frac_nm"]] = np.divide(spec[:, hf_nm].sum(1), total, where=total > 0,
                                          out=np.full(n, np.nan))

    w = _odd(9.0 / pitch)
    smooth = median_filter(main, size=(1, w), mode="nearest")
    out[:, col["rough_local"]] = np.std(main - smooth, axis=1)
    out[:, col["row_std"]] = np.std(main, axis=1)

    # autocorrelation of the slope profile
    s = slope - slope.mean(1, keepdims=True)
    f = np.fft.rfft(s, n=2 * s.shape[1], axis=1)
    ac = np.fft.irfft(np.abs(f) ** 2, axis=1)[:, : s.shape[1]]
    ac = np.divide(ac, ac[:, :1], out=np.zeros_like(ac), where=ac[:, :1] > 0)
    out[:, col["ac_lag1"]] = ac[:, 1]
    lo, hi = max(3, int(np.ceil(5.0 / pitch))), max(6, int(80.0 / pitch))
    out[:, col["ac_secondary"]] = ac[:, lo:hi].max(1)

    # adjacent-line similarity (row 0 has no predecessor)
    if n > 1:
        out[1:, col["adj_corr"]] = _rowcorr(slope[1:], slope[:-1])
        d = main[1:] - main[:-1]
        sd = np.std(main[1:], axis=1)
        out[1:, col["adj_resid"]] = np.divide(np.std(d, axis=1), sd, where=sd > 0,
                                              out=np.full(n - 1, np.nan))

    # trace - retrace
    diff = t - r
    out[:, col["tr_absdiff"]] = np.mean(np.abs(diff - diff.mean(1, keepdims=True)), axis=1)
    out[:, col["tr_std"]] = np.std(diff, axis=1)
    out[:, col["tr_slope_corr"]] = _rowcorr(np.diff(t, axis=1), np.diff(r, axis=1))

    # peaks: per-row loop
    noise = np.median(np.abs(np.diff(main, axis=1)), axis=1) / 0.6745 / np.sqrt(2)
    for y in range(n):
        out[y, col["peak_width_q10_nm"]], out[y, col["peak_curv_q90"]], out[y, col["n_peaks"]] = \
            _peak_stats(main[y], pitch, noise[y])
    return out


class LineFeatureStream:
    """Streaming wrapper: feed one line at a time, get that line's features."""

    def __init__(self, pixel_size_nm):
        self.pitch = float(pixel_size_nm)
        self._prev = None

    def step(self, row_trace, row_retrace):
        rows_t = np.vstack([self._prev[0], row_trace]) if self._prev is not None else np.atleast_2d(row_trace)
        rows_r = np.vstack([self._prev[1], row_retrace]) if self._prev is not None else np.atleast_2d(row_retrace)
        feats = image_features(rows_t, rows_r, self.pitch)[-1]
        self._prev = (np.array(row_trace, dtype=np.float64), np.array(row_retrace, dtype=np.float64))
        return feats
