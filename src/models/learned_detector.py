"""EXP09 learned per-line evidence detector (trained on simulator scans only).

Per line y the detector builds an input vector from lines <= y only:
  A  17 exp01 per-line features, z-scored against the scan's own lines 0..102 (clip +-5)
  B  raw scene descriptors of line y (row_std, grad_energy, hf_frac_nm, n_peaks)
  C  one-sided tip bounds (official certificate, flank bound, their min): log value,
     deviation from the scan's reference median, 16-line low-quantile deviation, informative fraction
  D  32-line causal means of 5 key z-features
  E  reference context (fraction of informative certificate lines and median log row_std in 0..102)
     and a pitch flag
A HistGradientBoostingClassifier turns it into P(visibly degraded line). Its log-odds minus the
training prior log-odds feed a one-sided CUSUM  S_y = max(0, S_{y-1} + clip(llr_y) - k)  for y >= 103,
and p_deg = S / (S + s0). Nothing is computed before line 103 (the guaranteed-clean reference).

`feature_matrix` (offline, whole cached scan) and `LearnedDetector.step` (online) produce identical
rows; this is unit-tested in tests/test_learned_detector.py.
"""

from collections import deque

import numpy as np

from src import paths
from src.features.line_features import FEATURE_NAMES, image_features
from src.features.reference import static_z
from src.features.tip_bounds import FlankBoundStream

paths.use_official_code()
from evaluation.baseline import apparent_log_radius  # noqa: E402

N_CLASSES = 5
REF_END = 103
W_LOW, W_MEAN = 16, 32
Z_CLIP = 5.0
KEY_Z = ("hf_frac_nm", "hf_frac_px", "slope_q99", "ac_lag1", "grad_energy")
RAW = ("row_std", "grad_energy", "hf_frac_nm", "n_peaks")
_FI = {n: i for i, n in enumerate(FEATURE_NAMES)}

FEATURE_COLUMNS = (
    [f"z_{n}" for n in FEATURE_NAMES]
    + [f"raw_{n}" for n in RAW]
    + [f"{s}_{k}" for k in ("cert", "flank", "comb") for s in ("log", "dev", "lowdev", "inf")]
    + [f"mean32_{n}" for n in KEY_Z]
    + ["ref_inf_cert", "ref_log_rowstd", "pitch5"]
)


def _raw_transform(F):
    """Scene descriptors (log for scale-like quantities)."""
    out = np.empty((F.shape[0], len(RAW)))
    out[:, 0] = np.log(np.maximum(F[:, _FI["row_std"]], 1e-6))
    out[:, 1] = np.log(np.maximum(F[:, _FI["grad_energy"]], 1e-12))
    out[:, 2] = F[:, _FI["hf_frac_nm"]]
    out[:, 3] = F[:, _FI["n_peaks"]]
    return out


def tip_bounds(trace, retrace, pitch):
    """(cert, flank) per line in nm; nan = uninformative. Row y uses rows <= y."""
    stream = FlankBoundStream(pitch)
    cert = np.empty(trace.shape[0])
    flank = np.empty(trace.shape[0])
    for y in range(trace.shape[0]):
        t, r = np.asarray(trace[y]), np.asarray(retrace[y])
        cert[y] = np.exp(apparent_log_radius(t, r, pitch))
        flank[y] = stream.update(t, r)
    return cert, flank


def _comb(cert, flank):
    return np.where(np.isfinite(cert) & np.isfinite(flank), np.minimum(cert, flank),
                    np.where(np.isfinite(cert), cert, flank))


def _ref_median(L):
    v = L[:REF_END][np.isfinite(L[:REF_END])]
    return float(np.median(v)) if v.size >= 5 else np.nan


class _LowQ:
    """Low quantile of the last W_LOW finite values + informative fraction over last W_LOW lines."""

    def __init__(self):
        self.vals = deque(maxlen=W_LOW)
        self.flags = deque(maxlen=W_LOW)

    def update(self, v):
        fin = bool(np.isfinite(v))
        self.flags.append(1.0 if fin else 0.0)
        if fin:
            self.vals.append(v)
        low = float(np.quantile(list(self.vals), 0.25)) if self.vals else np.nan
        return low, float(np.mean(self.flags))


def assemble(F, cert, flank, pitch):
    """Offline input matrix (n_lines, len(FEATURE_COLUMNS)); rows < REF_END are not used."""
    n = F.shape[0]
    Z = static_z(F, ref_end=REF_END, clip=Z_CLIP)
    cols = [Z, _raw_transform(F)]
    for L in (np.log(cert), np.log(flank), np.log(_comb(cert, flank))):
        ref = _ref_median(L)
        lq = _LowQ()
        low, frac = np.empty(n), np.empty(n)
        for y in range(n):
            low[y], frac[y] = lq.update(L[y])
        cols += [L[:, None], (L - ref)[:, None], (low - ref)[:, None], frac[:, None]]
    kz = Z[:, [_FI[k] for k in KEY_Z]]
    c = np.cumsum(np.vstack([np.zeros((1, kz.shape[1])), kz]), axis=0)
    idx = np.arange(1, n + 1)
    lo = np.maximum(0, idx - W_MEAN)
    cols.append((c[idx] - c[lo]) / (idx - lo)[:, None])
    Lc = np.log(cert)
    ref_inf = float(np.mean(np.isfinite(Lc[:REF_END])))
    ref_rs = float(np.median(np.log(np.maximum(F[:REF_END, _FI["row_std"]], 1e-6))))
    cols.append(np.tile([ref_inf, ref_rs, 1.0 if pitch > 3 else 0.0], (n, 1)))
    return np.hstack(cols)


def feature_matrix(trace, retrace, pitch):
    trace = np.asarray(trace, dtype=np.float32)
    retrace = np.asarray(retrace, dtype=np.float32)
    F = image_features(trace, retrace, pitch)
    cert, flank = tip_bounds(trace, retrace, pitch)
    return assemble(F, cert, flank, pitch)


def line_labels(entry, n=1024):
    """+1 visibly degraded, 0 negative, -1 excluded (before REF_END; invisible post-onset lines)."""
    y = np.arange(n)
    lab = np.zeros(n, dtype=np.int8)
    lab[:REF_END] = -1
    y0, fo = entry["onset_line"], entry.get("first_observable_line", entry["onset_line"])
    if entry["degradation_class"] > 0:
        if fo is None or fo < 0:
            lab[y >= y0] = -1
        else:
            lab[(y >= y0) & (y < fo)] = -1
            lab[(y >= fo) & (y >= REF_END)] = 1
    return lab


def llr_from_proba(p, prior, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p)) - np.log(prior / (1 - prior))


def cusum_scores(llr, k, clip=5.0):
    """One-sided CUSUM over lines >= REF_END; S = 0 before."""
    S = np.zeros(llr.size)
    s = 0.0
    for y in range(REF_END, llr.size):
        s = max(0.0, s + float(np.clip(llr[y], -clip, clip)) - k)
        S[y] = s
    return S


def to_p(S, s0):
    return S / (S + s0)


class LearnedDetector:
    """Official-contract detector. `model` = fitted classifier with predict_proba; `params` holds
    prior, k, clip, s0. Use `LearnedDetector.factory(model, params)` for the harness."""

    def __init__(self, scan_info, model=None, params=None):
        if model is None:
            model, params = _DEFAULT
        self.model, self.par = model, params
        self.pitch = float(scan_info["pixel_size_nm"])
        self.flank = FlankBoundStream(self.pitch)
        self.F, self.cert, self.flk = [], [], []
        self.prev = None
        self.S = 0.0
        self.ref = None

    @classmethod
    def factory(cls, model, params):
        return lambda info: cls(info, model, params)

    def _line_features(self, t, r):
        if self.prev is None:
            f = image_features(t[None, :], r[None, :], self.pitch)[0]
        else:
            f = image_features(np.vstack([self.prev[0], t]), np.vstack([self.prev[1], r]), self.pitch)[1]
        self.prev = (t, r)
        return f

    def _init_reference(self):
        from src.features.reference import _robust_scale
        F = np.asarray(self.F, dtype=np.float64)
        med, sig = _robust_scale(F[:REF_END])
        Ls = [np.log(np.asarray(self.cert)), np.log(np.asarray(self.flk)),
              np.log(_comb(np.asarray(self.cert), np.asarray(self.flk)))]
        self.ref = dict(med=med, sig=sig, Lref=[_ref_median(L) for L in Ls],
                        ref_inf=float(np.mean(np.isfinite(Ls[0][:REF_END]))),
                        ref_rs=float(np.median(np.log(np.maximum(F[:REF_END, _FI["row_std"]], 1e-6)))))
        self.lowq = [_LowQ() for _ in range(3)]
        # warm the low-quantile buffers with lines 0..102, exactly as the offline pass does
        for y in range(REF_END):
            for j, L in enumerate(Ls):
                self.lowq[j].update(L[y])
        self.zbuf = deque(maxlen=W_MEAN)
        for _ in range(REF_END):
            self.zbuf.append(np.zeros(len(KEY_Z)))

    def step(self, y, row_trace, row_retrace):
        t = np.asarray(row_trace, dtype=np.float32)
        r = np.asarray(row_retrace, dtype=np.float32)
        self.F.append(self._line_features(t, r))
        self.cert.append(float(np.exp(apparent_log_radius(t, r, self.pitch))))
        self.flk.append(float(self.flank.update(t, r)))
        if y < REF_END:
            if y == REF_END - 1:
                self._init_reference()
            return 0.0, np.array([1.0, 0, 0, 0, 0])
        x = self._row(y)
        self.last_x = x
        p = self.model.predict_proba(x[None, :])[0, 1]
        llr = float(llr_from_proba(np.array([p]), self.par["prior"])[0])
        self.S = max(0.0, self.S + float(np.clip(llr, -self.par["clip"], self.par["clip"])) - self.par["k"])
        p_deg = float(to_p(self.S, self.par["s0"]))
        probs = np.empty(N_CLASSES)
        probs[0] = 1.0 - p_deg
        probs[1:] = p_deg / 4.0
        return p_deg, probs

    def _row(self, y):
        R = self.ref
        f = np.asarray(self.F[-1], dtype=np.float64)
        z = np.nan_to_num((f - R["med"]) / R["sig"], nan=0.0)
        z = np.clip(z, -Z_CLIP, Z_CLIP)
        cols = [z, _raw_transform(f[None, :])[0]]
        c, fl = self.cert[-1], self.flk[-1]
        for j, v in enumerate((c, fl, float(_comb(np.array([c]), np.array([fl]))[0]))):
            L = np.log(v)
            low, frac = self.lowq[j].update(L)
            cols.append(np.array([L, L - R["Lref"][j], low - R["Lref"][j], frac]))
        self.zbuf.append(z[[_FI[k] for k in KEY_Z]])
        cols.append(np.mean(np.asarray(self.zbuf), axis=0))
        cols.append(np.array([R["ref_inf"], R["ref_rs"], 1.0 if self.pitch > 3 else 0.0]))
        return np.concatenate(cols)


_DEFAULT = (None, None)


def set_default_model(model, params):
    """Install the trained model so `LearnedDetector(scan_info)` works with the official CLI."""
    global _DEFAULT
    _DEFAULT = (model, params)
