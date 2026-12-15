"""Causal 'ghost' (repeated-feature) features for double-tip / debris detection.

Physics: under the dilation model I(x, y) = max_{u,v}[S(x-u, y-v) + T_y(u, v)], a
secondary apex (or debris lobe) at kernel offset (du, dv), recessed by dz, draws a
lowered copy of every sufficiently tall feature at (+du, +dv). In scan terms, line y
then contains a copy of line y - dv shifted by +du (dv > 0), or line y - |dv| contains
a copy of line y shifted by +du (dv < 0). Both appear as a correlation peak between
the derivative of the current line and the derivative of a PAST line:

    C_y(m, k) = sum_x d_y(x) d_{y-m}(x + k) / (|d_y| |d_{y-m}|),  m = 0..M,  k = -K..K
    expected peak at m = |dv|/pitch, k = -sign(dv) * du/pitch   (k = +-du for dv = 0)

The tracker only ever uses the current and earlier lines. Each line's C map is
z-scored against robust statistics (median / MAD) of the same scan's reference lines
(the first `ref_lines` lines, guaranteed clean in this challenge), and smoothed with
an EWMA. Scores:
    s_max(y) = max over (m, k) of the smoothed z map (excluding the trivial m=0,|k|<=1)
    s_pos(y) = mean of the positive part of the smoothed z map (diffuse excess)
"""

from collections import deque

import numpy as np


def level_line(row):
    """Remove a quadratic fit along the line (causal: uses this line only)."""
    x = np.linspace(-1.0, 1.0, row.size)
    coef = np.polynomial.polynomial.polyfit(x, row, 2)
    return row - np.polynomial.polynomial.polyval(x, coef)


class GhostCorrelationTracker:
    def __init__(self, n_columns, pixel_size_nm, *, max_offset_nm=65.0, ref_lines=103,
                 ewma_lines=16.0, eps=1e-9):
        self.nx = int(n_columns)
        self.K = int(np.ceil(max_offset_nm / pixel_size_nm)) + 1
        self.M = self.K
        self.nfft = 1 << int(np.ceil(np.log2(2 * self.nx)))
        self.ref_lines = int(ref_lines)
        self.alpha = 1.0 / float(ewma_lines)
        self.eps = eps
        self.past = deque(maxlen=self.M + 1)       # spectra of d_{y}, d_{y-1}, ...
        self.past_norm = deque(maxlen=self.M + 1)
        self.ref_maps = []
        self.med = self.scale = None
        self.smooth = None
        self.y = -1
        ks = np.arange(-self.K, self.K + 1)
        self.k_values = ks
        mask = np.ones((self.M + 1, ks.size), bool)
        mask[0, np.abs(ks) <= 1] = False          # self-correlation peak
        self.mask = mask

    def _cmap(self):
        """C(m, k) for m = 0..M (rows), k = -K..K (cols); NaN where no past line."""
        out = np.full((self.M + 1, 2 * self.K + 1), np.nan)
        cur, ncur = self.past[0], self.past_norm[0]
        specs = np.array(self.past)                # (m+1, nfft//2+1)
        corr = np.fft.irfft(cur[None, :].conj() * specs, n=self.nfft, axis=1)
        # corr[m, k] = sum_x d_y(x) d_{y-m}(x + k)
        idx = np.r_[np.arange(self.nfft - self.K, self.nfft), np.arange(0, self.K + 1)]
        norms = ncur * np.array(self.past_norm) + self.eps
        out[:len(specs)] = corr[:, idx] / norms[:, None]
        return out

    def step(self, row_trace, row_retrace):
        """Consume one line; return dict of scores (NaN during the reference period)."""
        self.y += 1
        line = np.minimum(np.asarray(row_trace, np.float64), np.asarray(row_retrace, np.float64))
        d = np.diff(level_line(line))
        d = d - d.mean()
        self.past.appendleft(np.fft.rfft(d, n=self.nfft))
        self.past_norm.appendleft(np.linalg.norm(d))
        c = self._cmap()
        nan = {"s_max": np.nan, "s_top10": np.nan, "s_pos": np.nan, "m": -1, "k": 0}
        if self.y < self.ref_lines:
            if self.y >= self.M:                   # full map available
                self.ref_maps.append(c)
            if self.y == self.ref_lines - 1:
                ref = np.array(self.ref_maps)
                self.med = np.median(ref, axis=0)
                mad = np.median(np.abs(ref - self.med), axis=0)
                self.scale = 1.4826 * mad + 1e-3
                self.ref_maps = None
            return nan
        z = (c - self.med) / self.scale
        self.smooth = z if self.smooth is None else (1 - self.alpha) * self.smooth + self.alpha * z
        zm = np.where(self.mask, self.smooth, -np.inf)
        i, j = np.unravel_index(int(np.argmax(zm)), zm.shape)
        pos = np.clip(np.where(self.mask, self.smooth, 0.0), 0, None)
        flat = zm[np.isfinite(zm)]
        return {"s_max": float(zm[i, j]), "s_top10": float(np.sort(flat)[-10:].mean()), "s_pos": float(pos.mean()),
                "m": int(i), "k": int(self.k_values[j])}


def expected_peak(du_nm, dv_nm, pixel_size_nm):
    """(m, k) where a ghost at kernel offset (du, dv) should peak in C_y(m, k)."""
    m = int(round(abs(dv_nm) / pixel_size_nm))
    k = int(round(du_nm / pixel_size_nm))
    if dv_nm > 0:
        k = -k
    return m, k


class PeakDropTipTracker:
    """Online 2-D blind-tip bound from line maxima (Villarrubia-style, causal).

    Wherever the apex touches the sample at image point (x0, y0),
        I(x0 + k, y0 + v) - I(x0, y0) >= T(k, v)     (kernel convention of NOTATION.md).
    Line maxima are taken as apex-contact points. For each new line y we collect
        v = +m: peaks of line y - m, values of line y      (m = 0..M)
        v = -m: peaks of line y,     values of line y - m  (m = 1..M)
    and reduce them to a per-line map D_y(v, k) = median over peaks of the drop.
    A secondary apex / debris lobe at (du, dv), recessed dz, makes the drop at
    (k, v) = (du, dv) collapse to about -dz; blunting raises drops near the centre.
    D_y is z-scored against the same scan's reference lines and EWMA-smoothed (NaN
    aware). score = max z over cells outside the centre. Only lines <= y are used.
    Map indices: row = v + M (v = -M..M, slow axis), col = k + K (fast axis).
    """

    def __init__(self, n_columns, pixel_size_nm, *, max_offset_nm=65.0, ref_lines=103,
                 ewma_lines=16.0, max_peaks=8, min_prominence_nm=0.5, noise_factor=4.0,
                 centre_exclusion_px=1, scale_floor_nm=0.5):
        from scipy.signal import find_peaks
        self.scale_floor = float(scale_floor_nm)
        self._find_peaks = find_peaks
        self.nx = int(n_columns)
        self.K = int(np.ceil(max_offset_nm / pixel_size_nm)) + 1
        self.M = self.K
        self.ref_lines = int(ref_lines)
        self.alpha = 1.0 / float(ewma_lines)
        self.max_peaks = int(max_peaks)
        self.min_prom = float(min_prominence_nm)
        self.noise_factor = float(noise_factor)
        self.lines = deque(maxlen=self.M + 1)   # padded levelled lines, newest first
        self.peaks = deque(maxlen=self.M + 1)   # (x0 array, h0 array) per line
        self.ks = np.arange(-self.K, self.K + 1)
        shape = (2 * self.M + 1, 2 * self.K + 1)
        self.ref = []
        self.med = self.scale = None
        self.sum = np.zeros(shape)
        self.wt = np.zeros(shape)
        vv, kk = np.meshgrid(np.arange(-self.M, self.M + 1), self.ks, indexing="ij")
        self.mask = (np.abs(vv) > centre_exclusion_px) | (np.abs(kk) > centre_exclusion_px)
        self.y = -1

    def _prep(self, row_trace, row_retrace):
        line = np.minimum(np.asarray(row_trace, np.float64), np.asarray(row_retrace, np.float64))
        line = level_line(line)
        line -= np.median(line)
        noise = 1.4826 * np.median(np.abs(np.diff(line) - np.median(np.diff(line)))) / np.sqrt(2)
        prom = max(self.min_prom, self.noise_factor * noise)
        idx, props = self._find_peaks(line, prominence=prom)
        if idx.size > self.max_peaks:
            keep = np.argsort(props["prominences"])[::-1][:self.max_peaks]
            idx = np.sort(idx[keep])
        padded = np.pad(line, self.K, constant_values=np.nan)
        return padded, (idx, line[idx])

    def _drops(self, padded_values, peaks):
        x0, h0 = peaks
        if x0.size == 0:
            return np.full(self.ks.size, np.nan)
        cols = x0[:, None] + self.K + self.ks[None, :]
        return np.nanmedian(padded_values[cols] - h0[:, None], axis=0)

    def line_map(self):
        """D_y(v, k) for the newest line (NaN where undefined)."""
        out = np.full((2 * self.M + 1, self.ks.size), np.nan)
        cur_line, cur_peaks = self.lines[0], self.peaks[0]
        for m in range(len(self.lines)):
            out[self.M + m] = self._drops(cur_line, self.peaks[m])          # v = +m
            if m:
                out[self.M - m] = self._drops(self.lines[m], cur_peaks)      # v = -m
        return out

    def step(self, row_trace, row_retrace):
        import warnings
        self.y += 1
        padded, peaks = self._prep(row_trace, row_retrace)
        self.lines.appendleft(padded)
        self.peaks.appendleft(peaks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d = self.line_map()
            nan = {"s_max": np.nan, "s_top10": np.nan, "s_pos": np.nan, "v": 0, "k": 0, "n_peaks": int(peaks[0].size)}
            if self.y < self.ref_lines:
                if self.y >= self.M:
                    self.ref.append(d)
                if self.y == self.ref_lines - 1:
                    ref = np.array(self.ref)
                    self.med = np.nanmedian(ref, axis=0)
                    mad = np.nanmedian(np.abs(ref - self.med), axis=0)
                    self.scale = 1.4826 * mad + self.scale_floor
                    # cells never observed in the reference stay NaN and are ignored
                    self.ref = None
                return nan
            z = (d - self.med) / self.scale
            z = np.clip(z, -10.0, 10.0)
            ok = np.isfinite(z)
            # per-cell EWMA over observations only (cells without data keep their state)
            self.sum = np.where(ok, (1 - self.alpha) * self.sum + self.alpha * np.where(ok, z, 0.0), self.sum)
            self.wt = np.where(ok, (1 - self.alpha) * self.wt + self.alpha, self.wt)
            sm = np.where(self.wt > 0.2, self.sum / np.maximum(self.wt, 1e-12), np.nan)
            zm = np.where(self.mask & np.isfinite(sm), sm, -np.inf)
            i, j = np.unravel_index(int(np.argmax(zm)), zm.shape)
            pos = np.clip(np.where(self.mask & np.isfinite(sm), sm, 0.0), 0, None)
            flat = zm[np.isfinite(zm)]
            top = float(np.sort(flat)[-10:].mean()) if flat.size >= 10 else np.nan
            return {"s_max": float(zm[i, j]), "s_top10": top, "s_pos": float(pos.mean()),
                    "v": int(i - self.M), "k": int(self.ks[j]), "n_peaks": int(peaks[0].size)}


def expected_cell(du_nm, dv_nm, pixel_size_nm):
    """(v, k) cell of PeakDropTipTracker where a lobe at kernel offset (du, dv) appears."""
    return int(round(dv_nm / pixel_size_nm)), int(round(du_nm / pixel_size_nm))


class EnvelopeAsymmetryTracker(PeakDropTipTracker):
    """Asymmetry of the recent blind-tip envelope (lobe-specific, causal).

    EXPERIMENTAL / NEGATIVE: failed a synthetic probe (exp02, 2026-12-15); not evaluated on data.

    Per line: d_y(v, k) = MIN over peaks of the drop (envelope contribution).
    Window envelope E_y(v, k) = q-quantile of d over the last `window` lines.
    Asymmetry A_y(v, k) = E_y(v, k) - E_y(-v, -k): a secondary apex / debris lobe at
    (du, dv) raises the envelope at (dv, du) but not at (-dv, -du); scene-induced
    looseness and blunting are roughly symmetric. score = max over cells of
    (A_y - A_ref) / scale, with A_ref, scale from the reference period's windows.
    """

    def __init__(self, n_columns, pixel_size_nm, *, window=32, quantile=0.2, **kw):
        super().__init__(n_columns, pixel_size_nm, **kw)
        self.window = int(window)
        self.quantile = float(quantile)
        self.hist = deque(maxlen=self.window)
        self.ref_asym = []
        self.a_med = self.a_scale = None

    def _drops(self, padded_values, peaks):
        x0, h0 = peaks
        if x0.size == 0:
            return np.full(self.ks.size, np.nan)
        cols = x0[:, None] + self.K + self.ks[None, :]
        return np.nanmin(padded_values[cols] - h0[:, None], axis=0)

    def step(self, row_trace, row_retrace):
        import warnings
        self.y += 1
        padded, peaks = self._prep(row_trace, row_retrace)
        self.lines.appendleft(padded)
        self.peaks.appendleft(peaks)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.hist.append(self.line_map())
            nan = {"s_max": np.nan, "s_top10": np.nan, "s_pos": np.nan, "v": 0, "k": 0,
                   "n_peaks": int(peaks[0].size)}
            if len(self.hist) < self.window or self.y < self.M:
                return nan
            E = np.nanquantile(np.array(self.hist), self.quantile, axis=0)
            A = E - E[::-1, ::-1]
            if self.y < self.ref_lines:
                self.ref_asym.append(A)
                if self.y == self.ref_lines - 1:
                    ref = np.array(self.ref_asym)
                    self.a_med = np.nanmedian(ref, axis=0)
                    self.a_scale = 1.4826 * np.nanmedian(np.abs(ref - self.a_med), axis=0) + self.scale_floor
                    self.ref_asym = None
                return nan
            z = (A - self.a_med) / self.a_scale
            zm = np.where(self.mask & np.isfinite(z), z, -np.inf)
            i, j = np.unravel_index(int(np.argmax(zm)), zm.shape)
            flat = zm[np.isfinite(zm)]
            top = float(np.sort(flat)[-10:].mean()) if flat.size >= 10 else np.nan
            pos = np.clip(np.where(self.mask & np.isfinite(z), z, 0.0), 0, None)
            return {"s_max": float(zm[i, j]), "s_top10": top, "s_pos": float(pos.mean()),
                    "v": int(i - self.M), "k": int(self.ks[j]), "n_peaks": int(peaks[0].size)}
