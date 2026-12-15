"""Per-line input matrix for D3 (all causal: row y uses rows <= y only)."""
import numpy as np
from common import load_bounds, paths

ZFILE = np.load(paths.DATA_PROCESSED / "features" / "exp01_z.npz")
REF_END, W_LOW, W_MEAN = 103, 16, 32
ZNAMES = ['grad_energy', 'slope_q50', 'slope_q99', 'hf_frac_px', 'hf_frac_nm', 'rough_local', 'row_std',
          'peak_width_q10_nm', 'peak_curv_q90', 'n_peaks', 'ac_lag1', 'ac_secondary', 'adj_corr', 'adj_resid',
          'tr_absdiff', 'tr_std', 'tr_slope_corr']
MEAN_FEATS = [ZNAMES.index(n) for n in ('hf_frac_nm', 'hf_frac_px', 'slope_q99', 'ac_lag1', 'grad_energy')]


def _causal_low_quantile(L, w, q=0.25):
    """Low quantile of the last w informative values (nan-aware), per line."""
    out = np.full(L.size, np.nan)
    buf = []
    for y, v in enumerate(L):
        if np.isfinite(v):
            buf.append(v)
            if len(buf) > w:
                buf.pop(0)
        if buf:
            out[y] = np.quantile(buf, q)
    return out


def _causal_mean(Z, w):
    c = np.cumsum(np.vstack([np.zeros((1, Z.shape[1])), Z]), axis=0)
    idx = np.arange(1, Z.shape[0] + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


def scan_matrix(entry):
    sid = entry["scan_id"]
    z = ZFILE[f"static__{sid}"].astype(np.float64)              # (1024, 17), 0 before line 103
    b = load_bounds(sid)
    cols, names = [z], list(ZNAMES)
    for k in ("cert", "flank", "combined"):
        L = np.log(b[k])
        ref_vals = L[:REF_END][np.isfinite(L[:REF_END])]
        ref = np.median(ref_vals) if ref_vals.size >= 5 else np.nan
        low = _causal_low_quantile(L, W_LOW)
        inf = np.isfinite(L).astype(float)
        frac = _causal_mean(inf[:, None], W_LOW)[:, 0]
        cols += [L[:, None], (L - ref)[:, None], (low - ref)[:, None], frac[:, None]]
        names += [f"log_{k}", f"dev_{k}", f"lowdev_{k}", f"inf_{k}"]
    m = _causal_mean(z[:, MEAN_FEATS], W_MEAN)
    cols.append(m); names += [f"mean32_{ZNAMES[i]}" for i in MEAN_FEATS]
    cols.append(np.full((z.shape[0], 1), 1.0 if entry["pixel_size_nm"] > 3 else 0.0)); names.append("pitch5")
    return np.hstack(cols), names


def line_labels(entry, n=1024):
    """+1 positive, 0 negative, -1 excluded."""
    y = np.arange(n)
    lab = np.zeros(n, dtype=int)
    lab[:REF_END] = -1
    y0, fo = entry["onset_line"], entry["first_observable_line"]
    if entry["degradation_class"] > 0:
        if fo < 0:
            lab[y >= y0] = -1
        else:
            lab[(y >= y0) & (y < fo)] = -1
            lab[(y >= fo) & (y >= REF_END)] = 1
    return lab
