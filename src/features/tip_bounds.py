"""One-sided, content-independent tip-radius bounds per scan line (causal).

Physics. The image is a dilation, I(x, y) = max_c [S(c) + T(c -> x)], so at a 2D
local maximum (x0, yc) of the image the tip touches the sample with its apex, and
for every lateral distance r along the fast axis the drop of the image obeys

    I(x0, yc) - I(x0 +/- r, yc) <= t_R(r),

with t_R the height of the tip surface above its apex at radius r. For the
nominal sphere-capped cone (half-angle alpha = 15 deg) t_R(r) decreases with R, so
every observed drop delta at distance r gives an UPPER bound R <= R*(r, delta).
A steep, tall drop next to a sharp top proves a sharp tip; scene content can only
make the bound looser (blunter features give larger R*), never tighter than the
true tip. Degradation therefore raises the smallest bound a line can show.

Why 2D maxima: a 1D maximum of a row that cuts a compact feature off-centre is
not an apex contact, and such slices look sharper than the tip. We certify the
row yc = y - d once rows yc - d .. yc + d (= y) are available, so the bound
attached to line y uses rows <= y only (causal, d lines of delay).

`flank_bound_stream` is the reference implementation (used by the detector);
`flank_bounds_image` runs the same code over a cached scan for analysis.
"""

from collections import deque

import numpy as np

ALPHA_DEG = 15.0
R_MIN, R_MAX = 0.5, 100.0  # nm; R* is clipped to [R_MIN, R_MAX]; >= R_MAX = uninformative

DEFAULTS = {
    1.0: dict(delay=2, half_window=2, max_offset_nm=30.0, smooth=3),
    5.0: dict(delay=1, half_window=1, max_offset_nm=30.0, smooth=1),
}
# Chosen on simulator scans (sphere-capped cones, R = 2..35 nm, official confounders), never on
# challenge scans: 3-sample smoothing at 1 nm/px + 6 sigma margin gave the tightest bound that
# stays >= ~0.85 R under sensor noise (multiple-comparison minimum over tops and offsets).
NOISE_SIGMAS = 6.0      # drop margin in units of per-sample noise (after smoothing)
MARGIN_FLOOR_NM = 0.25  # and its floor
COUNT = 2               # report the COUNT-th smallest bound over certified tops (robust to one outlier)


def tip_height(radius_nm, r_nm, alpha_deg=ALPHA_DEG):
    """t_R(r): height of a sphere-capped cone above its apex at lateral radius r."""
    a = np.radians(alpha_deg)
    R = np.asarray(radius_nm, dtype=np.float64)
    r = np.abs(np.asarray(r_nm, dtype=np.float64))
    rt = R * np.cos(a)
    cap = R - np.sqrt(np.maximum(R ** 2 - np.minimum(r, rt) ** 2, 0.0))
    return np.where(r <= rt, cap, R * (1 - np.sin(a)) + (r - rt) / np.tan(a))


def radius_upper_bound(r_nm, drop_nm, alpha_deg=ALPHA_DEG):
    """Largest R with t_R(r) >= drop (vectorised, analytic inversion).

    Sphere branch: drop = R - sqrt(R^2 - r^2)  ->  R = (r^2 + drop^2) / (2 drop),
    valid when r <= R cos(alpha). Cone branch: drop = r cot(a) - R (1 - sin a)/sin a.
    A drop steeper than the cone (drop > r cot a) is physically impossible for this
    geometry (noise or a non-nominal cone); it is clipped to R_MIN.
    """
    a = np.radians(alpha_deg)
    r = np.asarray(r_nm, dtype=np.float64)
    d = np.asarray(drop_nm, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = (r ** 2 + d ** 2) / (2 * d)
        rc = (r / np.tan(a) - d) * np.sin(a) / (1 - np.sin(a))
        # the squared sphere equation has a spurious root: require the contact to lie on the cap
        # (r <= R cos a and drop <= R (1 - sin a)); otherwise the cone branch is the solution
        on_cap = (r <= rs * np.cos(a)) & (d <= rs * (1 - np.sin(a)))
        out = np.where(on_cap, rs, rc)
    out = np.where(d <= 0, np.inf, out)
    return np.clip(out, R_MIN, np.inf)


def _combine(trace, retrace, smooth=1):
    """Pointwise min of trace and offset-aligned retrace (removes parachuting tails),
    linear detrend along x, optional `smooth`-sample moving average, and the per-sample
    noise sigma after smoothing (noise estimate as in the official baseline)."""
    t = np.asarray(trace, dtype=np.float64)
    r = np.asarray(retrace, dtype=np.float64)
    diff = t - r
    off = np.median(diff)
    sigma = 1.4826 * np.median(np.abs(diff - off)) / np.sqrt(2.0)
    z = np.minimum(t, r + off)
    x = np.arange(z.size, dtype=np.float64)
    z = z - np.polyval(np.polyfit(x, z, 1), x)
    if smooth > 1:
        z = np.convolve(np.pad(z, smooth // 2, mode="edge"), np.ones(smooth) / smooth, mode="valid")
        sigma = sigma / np.sqrt(smooth)
    return z, sigma


def _certify(rows, sigmas, pitch, half_window, max_offset_nm, count=COUNT):
    """rows: list of 2d+1 combined lines, centre = rows[d]. Return the bound (nm) or nan."""
    d = len(rows) // 2
    zc = rows[d]
    n = zc.size
    margin = max(NOISE_SIGMAS * float(np.median(sigmas)), MARGIN_FLOOR_NM)
    w = half_window
    # 1D local maxima of the centre row over +/- w samples
    pad = np.pad(zc, w, constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1)
    is_max = zc >= win.max(axis=1)
    # 2D: no sample in neighbouring rows (aligned by median offset) within +/- w higher than top + margin
    for j, zr in enumerate(rows):
        if j == d:
            continue
        zr = zr - np.median(zr - zc)
        padr = np.pad(zr, w, constant_values=-np.inf)
        is_max &= zc + margin >= np.lib.stride_tricks.sliding_window_view(padr, 2 * w + 1).max(axis=1)
    tops = np.flatnonzero(is_max)
    if tops.size == 0:
        return np.nan
    K = max(1, int(max_offset_nm / pitch))
    k = np.arange(1, K + 1)
    best = []
    for side in (-1, 1):
        idx = tops[:, None] + side * k[None, :]
        valid = (idx >= 0) & (idx < n)
        drop = zc[tops][:, None] - zc[np.clip(idx, 0, n - 1)] - margin
        drop = np.where(valid, drop, -1.0)
        rb = radius_upper_bound(k[None, :] * pitch, drop)
        best.append(rb.min(axis=1))
    per_top = np.minimum(best[0], best[1])  # each flank alone is a valid bound (step edges have one)
    per_top = per_top[np.isfinite(per_top)]
    if per_top.size == 0:
        return np.nan
    per_top.sort()
    value = per_top[min(count, per_top.size) - 1]
    return float(value) if value < R_MAX else np.nan


class FlankBoundStream:
    """Feed lines in order; update() returns the bound certified for row y - delay (or nan)."""

    def __init__(self, pixel_size_nm, delay=None, half_window=None, max_offset_nm=None, smooth=None):
        self.pitch = float(pixel_size_nm)
        base = DEFAULTS[1.0] if self.pitch < 3 else DEFAULTS[5.0]
        self.delay = base["delay"] if delay is None else delay
        self.w = base["half_window"] if half_window is None else half_window
        self.max_offset = base["max_offset_nm"] if max_offset_nm is None else max_offset_nm
        self.smooth = base["smooth"] if smooth is None else smooth
        self.rows = deque(maxlen=2 * self.delay + 1)
        self.sigmas = deque(maxlen=2 * self.delay + 1)

    def update(self, trace, retrace):
        z, s = _combine(trace, retrace, self.smooth)
        self.rows.append(z)
        self.sigmas.append(s)
        if len(self.rows) < self.rows.maxlen:
            return np.nan
        return _certify(list(self.rows), list(self.sigmas), self.pitch, self.w, self.max_offset)


def flank_bounds_image(trace, retrace, pixel_size_nm, **kw):
    """Run FlankBoundStream over a whole (cached) scan. Entry y uses rows <= y only."""
    stream = FlankBoundStream(pixel_size_nm, **kw)
    return np.array([stream.update(t, r) for t, r in zip(trace, retrace)], dtype=np.float64)
