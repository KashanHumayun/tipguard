"""Stage 10: retrospective end-of-scan degradation typing.

The official class is 0 without an alarm, else 1 + argmax(class_probs[last row][1:5]).
This module changes only those four numbers, only on the last row, only when the
scan has alarmed. p_deg is passed through untouched.

Interface (detector-agnostic, so it can sit behind any detector, e.g. TipGuard):

    ev = RowEvidence(pixel_size_nm)          # one per scan
    ev.step(row_trace, row_retrace)          # rows in order, causal
    k  = change_point(p_deg, G, tau, method) # G = ev.G
    x  = descriptors(ev, k)
    probs4 = TypeModel.load(path).predict(x, mix)   # classes 1..4
"""

import json
import math

import numpy as np

from . import ROOT, fusion as F, geometric as GEO
from evaluation.baseline import apparent_log_radius

N_ROWS = 1024
WARMUP = F.WARMUP_ROWS
PRE, EARLY, LATE, TREND, GHOST_POST = 256, 48, 256, 200, 400
CLIP = 20.0
STATS = ("rough", "range", "grad", "curv_peak", "curv_pit", "radius", "asym", "tr_resid", "hf", "acf_len")
# smallest pre-onset spread used to scale a shift (log10 units, except radius: ln-like, asym, acf)
FLOOR = np.array([0.02, 0.02, 0.02, 0.03, 0.03, 0.03, 0.03, 0.02, 0.05, 0.05])
CANDIDATES = ("first_alarm", "shift_free", "shift_bounded", "geo_shift_free", "geo_shift_bounded")
DESCRIPTORS = (tuple(f"late_{s}" for s in STATS) + tuple(f"early_{s}" for s in STATS)
               + ("rise_radius", "rise_grad", "rise_curv_peak", "trend_radius", "radius_shift_raw",
                  "radius_invalid_change", "geo_fired", "geo_max_g", "geo_rows_after", "geo_at_k",
                  "ghost_gain", "ghost_offset_nm", "post_rows", "pitch_is_5nm"))


class RowEvidence:
    """Ten per-row statistics, the geometric G and the levelled rows of one scan."""

    def __init__(self, pixel_size_nm, n_rows=N_ROWS, n_columns=1024):
        self.pitch = float(pixel_size_nm)
        x = np.linspace(-1.0, 1.0, n_columns)
        self._basis = np.linalg.qr(np.stack([np.ones(n_columns), x, x * x], axis=1))[0]
        self._window = np.hanning(n_columns)
        self.stats = np.full((n_rows, len(STATS)), np.nan)
        self.z = np.zeros((n_rows, n_columns), dtype=np.float32)
        self.G = np.full(n_rows, -math.inf)
        self._monitor = GEO.GeometricMonitor(self.pitch)
        self.rows = 0

    def step(self, row_trace, row_retrace):
        t, p = self.rows, self.pitch
        self.G[t] = self._monitor.step(row_trace, row_retrace)
        a, b = np.asarray(row_trace, np.float64), np.asarray(row_retrace, np.float64)
        diff = a - b
        offset = np.median(diff)
        m = np.minimum(a, b + offset)
        z = m - self._basis @ (self._basis.T @ m)
        self.z[t] = z
        low, high = np.percentile(z, (2, 98))
        d = np.diff(z)
        slope = np.abs(d) / p
        curv = (z[2:] - 2 * z[1:-1] + z[:-2]) / p ** 2
        up, down = np.percentile(np.maximum(d, 0), 99) + 1e-6, np.percentile(np.maximum(-d, 0), 99) + 1e-6
        n = z.size
        power = np.abs(np.fft.rfft(z * self._window)) ** 2 / n
        wavelength = n * p / np.maximum(np.arange(power.size), 1)
        acf = np.fft.irfft(np.abs(np.fft.rfft(z, 2 * n)) ** 2)[:n // 2]
        below = np.flatnonzero(acf < acf[0] * math.exp(-1))
        self.stats[t] = (
            np.log10(1.4826 * np.median(np.abs(z - np.median(z))) + 1e-3),
            np.log10(high - low + 1e-3),
            np.log10(np.percentile(slope, 95) + 1e-4),
            np.log10(np.percentile(np.maximum(-curv, 0), 98) + 1e-5),
            np.log10(np.percentile(np.maximum(curv, 0), 98) + 1e-5),
            apparent_log_radius(a, b, p),
            math.log(up / down),
            np.log10(np.percentile(np.abs(diff - offset), 99) + 1e-3),
            np.log10(power[(wavelength < 40.0) & (np.arange(power.size) > 0)].sum() + 1e-8),
            np.log10(below[0] * p) if below.size and below[0] > 0 else np.nan)
        self.rows += 1


def first_alarm(p, tau):
    hit = np.flatnonzero(np.asarray(p) >= tau)
    return int(hit[0]) if hit.size else -1


def _mean_shift(e, upper):
    """Row k in (WARMUP, upper] maximising the standardised upward shift of the mean."""
    x = e[WARMUP:]
    n = x.size
    left = np.cumsum(x)[:-1]
    n1 = np.arange(1, n)
    stat = np.sqrt(n1 * (n - n1) / n) * ((x.sum() - left) / (n - n1) - left / n1)
    last = min(max(upper - WARMUP, 1), n - 8)
    return WARMUP + 1 + int(np.argmax(stat[:last]))


def change_point(p_deg, G, tau, method):
    """Retrospective change row from the completed streams; -1 if the scan never alarmed."""
    a = first_alarm(p_deg, tau)
    if a < 0:
        return -1
    if method == "first_alarm":
        return a
    if method.startswith("geo_"):
        fired = np.flatnonzero(np.asarray(G) > GEO.MARGIN_NM)
        if fired.size:
            return int(fired[0])
        method = method[4:]
    p = np.clip(np.asarray(p_deg, np.float64), 1e-12, 1 - 1e-12)
    e = np.clip(np.log(p) - np.log1p(-p), -8.0, 8.0)
    return _mean_shift(e, a if method == "shift_bounded" else len(e))


def _slope_ac(block, lag):
    s = np.diff(block.astype(np.float64), axis=1)
    s -= s.mean()
    ny, nx = s.shape
    f = np.fft.rfft2(s, s=(2 * ny, 2 * nx))
    ac = np.fft.fftshift(np.fft.irfft2(np.abs(f) ** 2, s=(2 * ny, 2 * nx)))
    if ac[ny, nx] <= 0:
        return None
    return ac[ny - lag:ny + lag + 1, nx - lag:nx + lag + 1] / ac[ny, nx]


def _ghost(z, k, pitch):
    """Largest new off-centre slope-autocorrelation peak (after - before k) and its distance."""
    pre, post = z[max(0, k - PRE):k], z[k:k + GHOST_POST]
    if len(pre) < 24 or len(post) < 24:
        return 0.0, 0.0
    lag = min(max(4, int(round(64.0 / pitch))), len(pre) - 1, len(post) - 1)
    a, b = _slope_ac(pre, lag), _slope_ac(post, lag)
    if a is None or b is None:
        return 0.0, 0.0
    d = b - a
    yy, xx = np.mgrid[-lag:lag + 1, -lag:lag + 1]
    d[(np.abs(yy) <= 1) & (np.abs(xx) <= 1)] = -np.inf
    i = np.unravel_index(np.argmax(d), d.shape)
    return float(d[i]), float(np.hypot(yy[i], xx[i]) * pitch)


def _med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size >= 3 else math.nan


def descriptors(ev, k):
    """Vector DESCRIPTORS for change row k, from the rows of the completed scan."""
    n = ev.rows
    k = int(min(max(k, WARMUP + 8), n - 8))
    S = ev.stats[:n]
    pre = S[max(0, k - PRE):k]
    early, late, rise = [], [], []
    med = {}
    for j, name in enumerate(STATS):
        col = pre[:, j][np.isfinite(pre[:, j])]
        base = float(np.median(col)) if col.size >= 3 else math.nan
        scale = max(1.4826 * float(np.median(np.abs(col - base))), FLOOR[j]) if col.size >= 3 else math.nan
        e, l = _med(S[k:k + EARLY, j]), _med(S[max(k, n - LATE):n, j])
        med[name] = (base, e, l, scale)
        early.append(np.clip((e - base) / scale, -CLIP, CLIP))
        late.append(np.clip((l - base) / scale, -CLIP, CLIP))
    for name in ("radius", "grad", "curv_peak"):
        base, e, l, scale = med[name]
        den = l - base
        rise.append(float(np.clip((e - base) / den, -1, 2)) if np.isfinite(den) and abs(den) >= 2 * scale else 0.5)
    r = S[k:k + TREND, STATS.index("radius")]
    ok = np.isfinite(r)
    trend = (float(np.polyfit(np.flatnonzero(ok), r[ok], 1)[0]) * 100 / med["radius"][3]
             if ok.sum() >= 30 and np.isfinite(med["radius"][3]) else 0.0)
    j = STATS.index("radius")
    invalid = float(np.mean(~np.isfinite(S[k:, j])) - np.mean(~np.isfinite(pre[:, j])))
    G = ev.G[:n]
    geo = [float((G > GEO.MARGIN_NM).any()), float(np.clip(G[1:].max(), -5, 30)),
           math.log1p(int((G[k:] > GEO.MARGIN_NM).sum())), float((G[max(k - 8, 0):k + 9] > GEO.MARGIN_NM).any())]
    out = (late + early + rise + [np.clip(trend, -10, 10), med["radius"][2] - med["radius"][0], invalid]
           + geo + list(_ghost(ev.z[:n], k, ev.pitch)) + [(n - k) / n, float(ev.pitch >= 5)])
    out = np.asarray(out, np.float64)
    return np.where(np.isfinite(out), out, 0.0)


def conditional_mix(q):
    """Per-row damage-class distribution of a detector stream (rows, 5) -> (rows, 4)."""
    d = np.asarray(q, np.float64)[:, 1:]
    s = d.sum(axis=1, keepdims=True)
    return np.where(s > 0, d / np.where(s > 0, s, 1), 0.25)


def mix_after(q, k, window=N_ROWS):
    return conditional_mix(q[k:k + window]).mean(axis=0)


class TypeModel:
    """Four-class typing model stored as plain JSON; numpy only."""

    def __init__(self, spec):
        self.spec = spec
        self.uses_mix = bool(spec["uses_mix"])

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))

    def predict(self, x, mix=None):
        x = np.asarray(x, np.float64)
        if self.uses_mix:
            x = np.concatenate([x, mix])
        s = self.spec
        if s["kind"] == "lr":
            raw = np.asarray(s["coef"]) @ ((x - np.asarray(s["mean"])) / np.asarray(s["scale"])) + np.asarray(s["intercept"])
        else:
            raw = np.array(s["baseline"], dtype=np.float64)
            for i, tree in enumerate(s["trees"]):
                node = 0
                while not tree[node][5]:
                    f, thr, left, right = tree[node][:4]
                    node = left if x[f] <= thr else right
                raw[i % 4] += tree[node][4]
        e = np.exp(raw - raw.max())
        return e / e.sum()


MODEL_PATH = ROOT / "configs/stage10_classifier.json"


class RetrospectiveClassifierDetector(GEO.GeometricFusionDetector):
    """Official interface: spm.classify:RetrospectiveClassifierDetector (Stage 6A + Stage 10 typing)."""

    def __init__(self, scan_info):
        super().__init__(scan_info)
        cfg = json.loads(MODEL_PATH.read_text())
        self.tau, self.method = float(cfg["tau"]), cfg["change_point"]
        self.model = TypeModel(cfg["model"])
        self.n_lines = int(scan_info.get("n_lines", N_ROWS))
        self.evidence = RowEvidence(scan_info["pixel_size_nm"], self.n_lines, int(scan_info.get("n_columns", 1024)))
        self.p_seen = np.zeros(self.n_lines)
        self.q_seen = np.zeros((self.n_lines, 5))

    def step(self, y, row_trace, row_retrace):
        p, q = super().step(y, row_trace, row_retrace)
        self.evidence.step(row_trace, row_retrace)
        self.p_seen[y], self.q_seen[y] = p, q
        if y == self.n_lines - 1:
            k = change_point(self.p_seen, self.evidence.G, self.tau, self.method)
            if k >= 0:
                probs = self.model.predict(descriptors(self.evidence, k), mix_after(self.q_seen, k))
                q = np.concatenate([[1.0 - p], p * probs])
        return p, q
