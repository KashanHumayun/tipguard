"""Stage 9 shared code: max-type (two-point) double-tip residual, offline feasibility study.

Scope: official TRAIN scans and scans simulated here with the official digital twin.
Nothing in this file reads validation or hidden-test data, and nothing in spm/ is changed.
The oracle tip parameters (offset, recess, second-apex radius, onset) come from the label
manifest or from the simulator call and are used for offline analysis only.

Conventions (identical to upstream/code/simulator/tips.py, D-004):
    image I(x, y) = max_{u,v} [S(x-u, y-v) + T_y(u, v)], arrays indexed [row y, column x];
    a second apex at kernel offset d = (du, dv) draws its ghost at +d from each feature.
A lag is given in pixels as (du, dv): X(q + d) = X[y + dv, x + du].
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spm import UPSTREAM, data  # noqa: E402  (appends upstream/code to sys.path)
from simulator import surfaces as SF, tips as TP, twin as TW  # noqa: E402

RUNS = ROOT / "runs/stage9"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
PROTOCOL = ROOT / "configs/stage9_protocol.json"
N = 1024
REF_ROWS = 100            # rows used for the noise scale and the x background (onset >= 103)
R0_NM, R_SEC_MAX_NM = 2.0, 6.0


def protocol():
    return json.loads(PROTOCOL.read_text())


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_json) + "\n")


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ----------------------------------------------------------------------------- data
def train_double_tips():
    """Label entries of the 30 official TRAIN double-tip scans (class 3), sorted by id."""
    lab = data.label_entries("train")
    out = [e for e in lab.values() if e["degradation_class"] == 3]
    assert len(out) == 30 and all(e["split"] == "train" for e in out)
    return sorted(out, key=lambda e: e["scan_id"])


def load_train(entry):
    """Released trace/retrace of one TRAIN scan through the official gated reader."""
    assert entry["scan_id"].startswith("scan_train_")
    return data.load_scan(data.input_entries()[entry["scan_id"]])


def lag_px(entry_or_params, pitch):
    p = entry_or_params.get("tip_params", entry_or_params)
    du, dv, dz = p["offset_nm"]
    iu, iv = int(round(du / pitch)), int(round(dv / pitch))
    assert abs(iu * pitch - du) < 1e-9 and abs(iv * pitch - dv) < 1e-9, "offset is not on the pixel grid"
    return iu, iv, float(dz), float(p["radius_nm"])


def regenerate(e):
    """Replay an analytic manifest entry with the official simulator (same calls as the organisers)."""
    if e["sample_source"] != "analytic":
        raise ValueError("only analytic surfaces can be regenerated")
    pitch = float(e["pixel_size_nm"])
    S = SF.generate_surface(e["sample_category"], seed=int(e["surface_seed"]), shape=(N, N), pixel_size_nm=pitch)
    sched = TP.tip_schedule(TP.CLASSES[e["degradation_class"]], int(e["onset_line"]), n_lines=N, **e["tip_params"])
    conf = TW.Confounders(**e["confounders"])
    scan = TW.simulate_scan(S, sched, pitch, seed=int(e["seed"]), confounders=conf,
                            line_rate_hz=float(e["line_rate_hz"]))
    return S, sched, conf, scan


def nominal_image(S, pitch):
    return TW.dilate_rows(S, TP.hold_tip_state(TP.TipState(), S.shape[0]), pitch).astype(np.float64)


def parachuted(ideal, conf, line_rate_hz):
    """Noise-free trace and retrace (feedback tails only)."""
    drop = conf.parachute_nm_per_px * (2.0 / line_rate_hz)
    return TW._parachute(ideal, drop, 0), TW._parachute(ideal, drop, 1)


# ----------------------------------------------------------------------------- morphology
def cone_kernel(radius_nm, pitch, relief_nm):
    """Point-sampled single-apex kernel T_R (<= 0) wide enough for the given relief."""
    st = TP.TipState(radius_nm=float(radius_nm))
    h = TP.half_width_px([st], pitch, max(float(relief_nm), 1.0))
    return TP.tip_kernel(st, pitch, h).astype(np.float64)


def dilate(X, kernel, pad=0):
    """(X (+) K)(q) = max_r X(q - r) + K(r), X taken as absent (-inf) outside its array.

    Evaluated on the array grown by `pad` pixels on every side. Only kernel points above
    -relief can be the contact, exactly as in the official dilate_rows.
    """
    X = np.asarray(X, dtype=np.float64)
    ny, nx = X.shape
    h = kernel.shape[0] // 2
    fin = X[np.isfinite(X)]
    relief = float(fin.max() - fin.min()) if fin.size else 0.0
    P = pad + h
    padded = np.pad(X, P, constant_values=-np.inf)
    out = np.full((ny + 2 * pad, nx + 2 * pad), -np.inf)
    tmp = np.empty_like(out)
    for i, j in np.argwhere(kernel >= -relief - 1e-9):
        v, u = i - h, j - h
        np.add(padded[h - v:h - v + ny + 2 * pad, h - u:h - u + nx + 2 * pad], kernel[i, j], out=tmp)
        np.maximum(out, tmp, out=out)
    return out


def source_bound(X, radius_nm, pitch):
    """Upper bound of the second-apex image from the observed image: X (+) T_R (None: X itself)."""
    if radius_nm is None:
        return X
    relief = float(np.ptp(X))
    return dilate(X, cone_kernel(radius_nm, pitch, relief))


# ----------------------------------------------------------------------------- residual
def lag_terms(X, D, du, dv):
    """A(q) = X(q) - X(q+d) and B(q) = X(q) - D(q-d) on the rectangle where q, q+d, q-d exist.

    Row k of the result is image row |dv| + k; columns start at |du|.
    """
    ny, nx = X.shape
    ay, ax = abs(dv), abs(du)
    c = X[ay:ny - ay, ax:nx - ax]
    A = c - X[ay + dv:ny - ay + dv, ax + du:nx - ax + du]
    B = c - D[ay - dv:ny - ay - dv, ax - du:nx - ax - du]
    return A, B


def residual(A, B, dz):
    """rho = max(0, min(A - dz, B + dz)): zero wherever the two-point constraint holds."""
    return np.maximum(0.0, np.minimum(A - dz, B + dz))


def violation_rows(X, D, du, dv, dz, eps, mask=None):
    """(violations per image row, tested pixels per image row) for one lag; rows outside the rectangle are 0."""
    ny, nx = X.shape
    ay, ax = abs(dv), abs(du)
    A, B = lag_terms(X, D, du, dv)
    v = (A - dz > eps) & (B + dz > eps)
    cnt, tot = np.zeros(ny), np.zeros(ny)
    if mask is None:
        cnt[ay:ny - ay] = v.sum(axis=1)
        tot[ay:ny - ay] = nx - 2 * ax
    else:
        m = mask[ay:ny - ay, ax:nx - ax]
        cnt[ay:ny - ay] = (v & m).sum(axis=1)
        tot[ay:ny - ay] = m.sum(axis=1)
    return cnt, tot


def windows(onset, dv, ny=N, maxima=False):
    """Row ranges where every pixel of the test is before (pre) or after (post) the onset.

    pre : q, q+d and q-d all in rows < onset.
    post: q and q+d in rows >= onset (condition A needs the ghost row; condition B holds for any source row).
    maxima=True: the local-maximum form also needs the row above q to be post-onset, because a pixel of
    the first double-tip row can top its pre-onset neighbours without being an apex contact.
    """
    a = abs(dv)
    pre = (a, max(a, onset - a))
    post = (onset + max(1 if maxima else 0, -dv), ny - a)
    return pre, post


def rate(cnt, tot, lo, hi):
    t = tot[lo:hi].sum()
    return float(cnt[lo:hi].sum() / t) if t > 0 else float("nan"), float(cnt[lo:hi].sum()), float(t)


def control_lags(du, dv, pitch, n_bearings=16, exclude_deg=30.0, r_min_nm=5.0, r_max_nm=40.0):
    """Lags of the same length at other bearings, excluding +-d and bearings within exclude_deg of them."""
    r = math.hypot(du, dv)
    th0 = math.atan2(dv, du)
    out = []
    for k in range(n_bearings):
        th = th0 + 2 * math.pi * k / n_bearings
        sep = abs((math.degrees(th - th0) + 90) % 180 - 90)   # angle to the +-d axis
        if sep < exclude_deg - 1e-9:
            continue
        cu, cv = int(round(r * math.cos(th))), int(round(r * math.sin(th)))
        if (cu, cv) in out or (cu, cv) in ((du, dv), (-du, -dv), (0, 0)):
            continue
        out.append((cu, cv))
    return out


# ----------------------------------------------------------------------------- preprocessing
def noise_sigma(a, b, ref=REF_ROWS):
    """Per-pixel sensor noise (nm) from trace - retrace of the reference rows (parachute tails are sparse)."""
    d = a[:ref].astype(np.float64) - b[:ref]
    d -= np.median(d, axis=1, keepdims=True)
    return float(1.4826 * np.median(np.abs(d)) / math.sqrt(2))


def modal_center(v, frac=0.25, core=None):
    """Row-wise mode: midpoint of the shortest interval holding `frac` of each row.

    With `core`, refined to the mean of the samples within +-core of that midpoint.
    """
    v = np.asarray(v, dtype=np.float64)
    s = np.sort(v, axis=1)
    n = s.shape[1]
    k = max(2, int(frac * n))
    w = s[:, k:] - s[:, :-k]
    i = np.argmin(w, axis=1)
    r = np.arange(s.shape[0])
    mid = 0.5 * (s[r, i] + s[r, i + k])
    if core is None:
        return mid
    m = np.abs(v - mid[:, None]) <= core
    return (v * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1)


def theil_sen(x, y):
    i, j = np.triu_indices(len(x), 1)
    slope = np.median((y[j] - y[i]) / (x[j] - x[i]))
    return float(slope), float(np.median(y - slope * x))


def level(a, sigma, ref=REF_ROWS, bins=32, min_substrate=0.05):
    """Causal-compatible levelling of one channel; returns (levelled image, diagnostics).

    1. x background f(x) (tilt + bow, the same in every row): modal x-slope of the reference rows in
       `bins` column bins, Theil-Sen line through the bin values, integrated.
    2. row offsets g(y) by substrate tracking: row y is shifted so that the pixels which were on the
       flat reference level in row y-1 (|height| <= core) keep their height, using the modal value of
       their row-to-row difference. Rows where fewer than `min_substrate` of the pixels sit on that
       level fall back to the modal difference of all pixels. Row y only uses rows <= y.
    The reference level (substrate, or one terrace of a grating) ends at zero.
    """
    a = np.asarray(a, dtype=np.float64)
    ny, nx = a.shape
    core = 3 * math.sqrt(2) * sigma + 1e-6
    dx = np.diff(a[:ref], axis=1)
    edges = np.linspace(0, nx - 1, bins + 1).astype(int)
    xc = 0.5 * (edges[:-1] + edges[1:])
    sl = np.array([modal_center(dx[:, lo:hi].reshape(1, -1), core=core)[0] for lo, hi in zip(edges[:-1], edges[1:])])
    c1, c0 = theil_sen(xc, sl)
    x = np.arange(nx)
    f = c0 * x + 0.5 * c1 * x * x
    out = a - f
    g = np.zeros(ny)
    g[0] = modal_center(out[:1], core=core)[0]
    out[0] -= g[0]
    fallback = 0
    for y in range(1, ny):
        d = out[y] - out[y - 1]
        m = np.abs(out[y - 1]) <= core
        if m.sum() >= min_substrate * nx:
            g[y] = modal_center(d[m][None, :], core=core)[0]
        else:
            g[y] = modal_center(d[None, :], core=core)[0]
            fallback += 1
        out[y] -= g[y]
    return out, {"f": f, "g": np.cumsum(g), "fx_slope": c0, "fx_curv": c1, "fallback_rows": fallback}


def local_maxima(X, min_height):
    """Pixels >= all eight neighbours and higher than min_height (2-D local maxima; borders excluded)."""
    c = X[1:-1, 1:-1]
    m = c > min_height
    for dy in (-1, 0, 1):
        for dx_ in (-1, 0, 1):
            if dy or dx_:
                m &= c >= X[1 + dy:X.shape[0] - 1 + dy, 1 + dx_:X.shape[1] - 1 + dx_]
    out = np.zeros(X.shape, dtype=bool)
    out[1:-1, 1:-1] = m
    return out
