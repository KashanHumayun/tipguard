"""Stage 9, step 7: cost of a strictly causal blind-lag search (prototype of the row update only).

This is not a detector: it has no threshold and makes no decision. It streams a scan row by row and,
for every hypothesis (lag, dz) of the blind grid, counts the violations of one image row using rows
that have already arrived. It reports
  * the delay each test needs (rows that must arrive after the tested row),
  * wall time per row for levelling, the source bound (dilation by the 6 nm kernel) and the grid test,
  * equality of the streamed counts with the offline counts of stage9_common.violation_rows.
Scans: two official TRAIN double tips (one per pitch). Single process.
Writes reports/stage9_causal_cost.json.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_common as C
import stage9_synth as Y

SCANS = ("scan_train_070", "scan_train_097")      # beads, 1 nm/px and 5 nm/px (tall features: widest kernels)
DZ = Y.DZ_GRID.astype(np.float32)


class RowLeveller:
    """Streaming form of stage9_common.level: rows 0..99 are buffered, later rows are levelled on arrival."""

    def __init__(self, sigma, nx):
        self.sigma, self.nx = sigma, nx
        self.core = 3 * math.sqrt(2) * sigma + 1e-6
        self.buf, self.f, self.prev = [], None, None

    def _track(self, row):
        if self.prev is None:
            g = C.modal_center(row[None, :], core=self.core)[0]
        else:
            d = row - self.prev
            m = np.abs(self.prev) <= self.core
            g = C.modal_center((d[m] if m.sum() >= 0.05 * self.nx else d)[None, :], core=self.core)[0]
        self.prev = row - g
        return self.prev

    def push(self, raw):
        """Return the list of levelled rows released by this raw row (empty until row 99)."""
        raw = np.asarray(raw, dtype=np.float64)
        if self.f is None:
            self.buf.append(raw)
            if len(self.buf) < C.REF_ROWS:
                return []
            a = np.stack(self.buf)
            dx = np.diff(a, axis=1)
            edges = np.linspace(0, self.nx - 1, 33).astype(int)
            xc = 0.5 * (edges[:-1] + edges[1:])
            sl = np.array([C.modal_center(dx[:, lo:hi].reshape(1, -1), core=self.core)[0]
                           for lo, hi in zip(edges[:-1], edges[1:])])
            c1, c0 = C.theil_sen(xc, sl)
            x = np.arange(self.nx)
            self.f = c0 * x + 0.5 * c1 * x * x
            return [self._track(r - self.f) for r in self.buf]
        return [self._track(raw - self.f)]


def kernel_rows(pitch, relief):
    """T_6 as a list of (dv, du values, heights) holding only the taps above -relief."""
    K = C.cone_kernel(C.R_SEC_MAX_NM, pitch, relief)
    h = K.shape[0] // 2
    rows = []
    for i in range(K.shape[0]):
        j = np.flatnonzero(K[i] >= -relief - 1e-9)
        if j.size:
            rows.append((i - h, j - h, K[i, j]))
    return rows, max(abs(r[0]) for r in rows)


def dilate_row(X, t, krows, pad):
    """Row t of X (+) T_6 from rows t-w..t+w (rows outside the image are absent)."""
    ny, nx = X.shape
    out = np.full(nx, -np.inf)
    for dv, dus, hs in krows:
        y = t - dv
        if not 0 <= y < ny:
            continue
        p = np.pad(X[y], pad, constant_values=-np.inf)
        for du, hgt in zip(dus, hs):
            np.maximum(out, p[pad - du:pad - du + nx] + hgt, out=out)
    return out


def test_row(Xq, Xp, Dm, dus, eps, big):
    """Violation counts [len(dus), len(DZ)] of one image row for all lags sharing one dv.

    Xq: tested row, Xp: row q + dv, Dm: source-bound row q - dv. Columns whose partner falls outside
    the image are excluded by padding the partners with +inf.
    """
    nx = Xq.size
    Wp = sliding_window_view(np.pad(Xp, big, constant_values=np.inf), nx)
    Wd = sliding_window_view(np.pad(Dm, big, constant_values=np.inf), nx)
    A = Xq[None, :] - Wp[big + dus]                    # X(q) - X(q + d)
    li, xi = np.nonzero(A > eps)
    out = np.zeros((len(dus), DZ.size), dtype=np.int32)
    if li.size == 0:
        return out
    a = A[li, xi]
    b = Xq[xi] - Wd[big - dus[li], xi]                 # X(q) - D(q - d)
    for zi, dz in enumerate(DZ):
        v = (a - dz > eps) & (b + dz > eps)
        out[:, zi] = np.bincount(li[v], minlength=len(dus))
    return out


def run(scan_id):
    e = {x["scan_id"]: x for x in C.train_double_tips()}[scan_id]
    pitch = float(e["pixel_size_nm"])
    a, b = C.load_train(e)
    sigma = C.noise_sigma(a[:C.REF_ROWS], b[:C.REF_ROWS], ref=C.REF_ROWS)     # reference rows only
    eps = np.float32(4 * math.sqrt(2) * sigma + 0.1)
    lags = Y.grid_lags(pitch)
    dvs = sorted({dv for _, dv in lags})
    by_dv = {dv: np.array([du for du, v in lags if v == dv]) for dv in dvs}
    lmax = max(abs(dv) for dv in dvs)
    big = max(abs(du) for du, _ in lags)
    ny, nx = a.shape

    # offline reference (same functions as the oracle study)
    X_off = [C.level(ch, sigma)[0] for ch in (a, b)]
    relief = max(float(np.ptp(x)) for x in X_off)      # online this must be a running bound; see report
    D_off = [C.source_bound(x, C.R_SEC_MAX_NM, pitch) for x in X_off]
    krows, w = kernel_rows(pitch, relief)
    pad = max(int(np.abs(r[1]).max()) for r in krows)
    delay = w + lmax                                    # uniform delay used by this prototype

    lev = [RowLeveller(sigma, nx), RowLeveller(sigma, nx)]
    X = [np.full((ny, nx), np.nan), np.full((ny, nx), np.nan)]
    D = [np.full((ny, nx), np.nan, dtype=np.float32), np.full((ny, nx), np.nan, dtype=np.float32)]
    X32 = [np.zeros((ny, nx), dtype=np.float32), np.zeros((ny, nx), dtype=np.float32)]
    n_lev = [0, 0]
    counts = np.zeros((ny, len(lags), DZ.size), dtype=np.int32)
    lag_index = {dv: np.array([i for i, (_, v) in enumerate(lags) if v == dv]) for dv in dvs}
    t_level = t_dil = t_test = 0.0
    tested_rows = 0
    for y in range(ny):
        t0 = time.perf_counter()
        for c, raw in enumerate((a[y], b[y])):
            for row in lev[c].push(raw):
                X[c][n_lev[c]] = row
                X32[c][n_lev[c]] = row
                n_lev[c] += 1
        t1 = time.perf_counter()
        if n_lev[0] <= y:                               # still buffering the reference rows
            t_level += t1 - t0
            continue
        # source bound of every row whose neighbourhood is now complete (rows <= y - w; at y = 99 a block)
        for c in range(2):
            first = int(np.isfinite(D[c][:, 0]).sum())
            for t in range(first, y - w + 1):
                D[c][t] = dilate_row(X[c], t, krows, pad)
        t2 = time.perf_counter()
        # test rows q <= y - delay that have not been tested yet
        for q in range(tested_rows, y - delay + 1):
            if q >= lmax:
                for dv in dvs:
                    if not (0 <= q + dv < ny and 0 <= q - dv < ny):
                        continue
                    for c in range(2):
                        counts[q, lag_index[dv]] += test_row(X32[c][q], X32[c][q + dv], D[c][q - dv], by_dv[dv], eps, big)
            tested_rows = q + 1
        t3 = time.perf_counter()
        t_level += t1 - t0
        t_dil += t2 - t1
        t_test += t3 - t2

    # equivalence with the offline counts on the rows the stream completed
    done = tested_rows
    worst = 0
    rng = np.random.default_rng(0)
    for li in rng.choice(len(lags), size=40, replace=False):
        du, dv = lags[li]
        for zi in (0, 3, 6):
            off = sum(C.violation_rows(x.astype(np.float32), d.astype(np.float32), du, dv, DZ[zi], eps)[0]
                      for x, d in zip(X_off, D_off))
            worst = max(worst, int(np.abs(off[lmax:done] - counts[lmax:done, li, zi]).max()))
    max_dil = max(float(np.nanmax(np.abs(D[c][:done] - D_off[c][:done]))) for c in range(2))
    rows_stream = ny - C.REF_ROWS
    return {"scan_id": scan_id, "pitch": pitch, "n_lags": len(lags), "n_dz": int(DZ.size), "n_hypotheses": len(lags) * int(DZ.size),
            "relief_nm": relief, "kernel_half_width_rows": w, "kernel_taps": int(sum(len(r[1]) for r in krows)),
            "max_lag_rows": lmax, "uniform_delay_rows": delay,
            "ms_per_row": {"level": 1e3 * t_level / ny, "source_bound": 1e3 * t_dil / rows_stream,
                           "grid_test": 1e3 * t_test / rows_stream,
                           "total": 1e3 * (t_level / ny + (t_dil + t_test) / rows_stream)},
            "seconds_per_scan": t_level + t_dil + t_test,
            "line_period_ms": 1e3 / float(e["line_rate_hz"]),
            "stream_equals_offline": {"max_abs_count_difference": worst, "max_abs_source_bound_difference_nm": max_dil,
                                      "rows_compared": [lmax, done], "hypotheses_compared": 120}}


if __name__ == "__main__":
    res = [run(s) for s in SCANS]
    C.dump(C.REPORTS / "stage9_causal_cost.json", {"note": "single process, numpy only", "scans": res})
    import json
    print(json.dumps(res, indent=1))
