"""Fit the normalisation, emissions and tempering of spm.bayes on given scans.

Nothing here opens a file: callers pass fitting scans and their raw blocks, so a
grouped fold is fitted by passing the scans of the other folds.
"""

import numpy as np

from . import bayes as B, features

NU = 4.0                 # Student-t degrees of freedom, fixed
PSEUDO_SCANS = 5.0       # weight of the pooled estimate in each pitch-specific one
SCALE_FLOOR = 0.2        # in normalised (asinh) units
FULL_WEIGHT_BLOCKS = 8   # a segment with at least this many blocks counts as one scan
EM_STEPS = 200


def block_rows(n_blocks):
    """First row of every block."""
    return B.REFERENCE_ROWS + B.BLOCK * np.arange(n_blocks)


def block_states(scan, n_blocks):
    """State of each block; -1 for the block that straddles the onset (excluded)."""
    start = block_rows(n_blocks)
    state = np.zeros(n_blocks, dtype=int)
    if scan["class"]:
        state[start >= scan["onset"]] = scan["class"]
        state[(start < scan["onset"]) & (start + B.BLOCK > scan["onset"])] = -1
    return state


def weighted_median(values, weights):
    order = np.argsort(values)
    c = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(c, 0.5 * c[-1])])


def scan_spread(base, scan):
    """Robust spread of every base channel over the clean rows after the reference."""
    end = scan["onset"] if scan["class"] else len(base)
    rows = np.asarray(base[B.REFERENCE_ROWS:max(end, B.REFERENCE_ROWS)], dtype=np.float64)[:, B._BASE_AT]
    out = np.full(B.N_BASE, np.nan)
    for j in range(B.N_BASE):
        v = rows[:, j][np.isfinite(rows[:, j])]
        if v.size >= 64:
            out[j] = 1.4826 * np.median(np.abs(v - np.median(v)))
    return out


def fit_scales(scans, raw, spreads):
    """Pitch-specific normalisation constants from clean rows and blocks."""
    out = {}
    floor = np.array([features.BASE_FLOORS[n] for n in B.NAMES[:B.N_BASE]])
    for pitch in (1.0, 5.0):
        table = [s for s in scans if s["pitch"] == pitch]
        spread = np.fmax(np.nanmedian([spreads[s["id"]] for s in table], axis=0), floor)
        ghost, weight = [], []
        for s in table:
            g = raw[s["id"]][0][block_states(s, len(raw[s["id"]][0])) == 0, B.GHOST]
            g = g[np.isfinite(g)]
            if g.size:
                ghost.append(g)
                weight.append(np.full(g.size, 1.0 / g.size))
        ghost, weight = np.concatenate(ghost), np.concatenate(weight)
        center = weighted_median(ghost, weight)
        out[B.pitch_key(pitch)] = {
            "spread": spread.tolist(), "ghost_center": center,
            "ghost_spread": max(1.4826 * weighted_median(np.abs(ghost - center), weight), 1e-3)}
    return out


def fit_t(x, w, location0=None, scale0=None):
    """Weighted Student-t location and scale by EM, optionally shrunk.

    Weights sum to the number of scans. With (location0, scale0) the estimate is
    the MAP under a pooled prior worth PSEUDO_SCANS scans."""
    k = 0.0 if location0 is None else PSEUDO_SCANS
    m0, s0 = (0.0, 1.0) if location0 is None else (location0, scale0)
    if not x.size:
        return m0, s0
    m, s = weighted_median(x, w), 1.0
    for _ in range(EM_STEPS):
        u = (NU + 1) / (NU + ((x - m) / s) ** 2)
        new_m = (np.sum(w * u * x) + k * m0) / (np.sum(w * u) + k)
        new_s = np.sqrt((np.sum(w * u * (x - new_m) ** 2) + k * (s0 ** 2 + (new_m - m0) ** 2))
                        / (np.sum(w) + k))
        new_s = max(float(new_s), SCALE_FLOOR)
        done = abs(new_m - m) + abs(new_s - s) < 1e-9
        m, s = float(new_m), new_s
        if done:
            break
    return m, s


def normalised(scans, raw, scales):
    return {s["id"]: B.normalise(*raw[s["id"]], {k: np.asarray(v) for k, v in
                                                 scales[B.pitch_key(s["pitch"])].items()})
            for s in scans}


def collect(scans, z, state, channel):
    """Observed values of one channel in one state, weighted by scan."""
    x, w = [], []
    for s in scans:
        v = z[s["id"]]
        v = v[block_states(s, len(v)) == state, channel]
        n = v.size
        v = v[np.isfinite(v)]
        if v.size:
            mass = min(n, FULL_WEIGHT_BLOCKS) / FULL_WEIGHT_BLOCKS
            x.append(v)
            w.append(np.full(v.size, mass / v.size))
    return (np.concatenate(x), np.concatenate(w)) if x else (np.empty(0), np.empty(0))


def fit_emissions(scans, z):
    """{pitch: (location, scale)} [state, channel], shrunk to the two-pitch pool."""
    shape = (B.N_STATES, len(B.CHANNELS))
    out = {p: (np.zeros(shape), np.ones(shape)) for p in (1.0, 5.0)}
    for k in range(B.N_STATES):
        for j in range(len(B.CHANNELS)):
            pooled = fit_t(*collect(scans, z, k, j))
            for p in out:
                table = [s for s in scans if s["pitch"] == p]
                out[p][0][k, j], out[p][1][k, j] = fit_t(*collect(table, z, k, j), *pooled)
    return out


def dependence(scans, z):
    """Lag-one correlation of clean observations, per pitch and channel.

    Deviations are taken from the clean mean over scans, not from each scan's own
    mean, so an offset that lasts for a whole scan counts as dependence. A lag is
    one observation: 8 rows, or 32 for the ghost channel."""
    out = {}
    for pitch in (1.0, 5.0):
        rho = []
        for j in range(len(B.CHANNELS)):
            x, w = collect([s for s in scans if s["pitch"] == pitch], z, 0, j)
            center = np.sum(w * x) / np.sum(w)
            variance = np.sum(w * (x - center) ** 2) / np.sum(w)
            product, mass = 0.0, 0.0
            step = B.GHOST_EVERY if j == B.GHOST else 1
            for s in scans:
                if s["pitch"] != pitch:
                    continue
                v = z[s["id"]]
                v = v[block_states(s, len(v)) == 0, j]
                if j == B.GHOST:
                    v = v[B.GHOST_EVERY - 1::step]
                pair = v[:-1] * np.nan if v.size < 2 else (v[:-1] - center) * (v[1:] - center)
                pair = pair[np.isfinite(pair)]
                if pair.size:
                    product += pair.mean()
                    mass += 1
            rho.append(float(np.clip(product / mass / variance, 0.0, 0.99)))
        out[B.pitch_key(pitch)] = rho
    return out


def tempering(rho):
    """beta = (1 - r) / (1 + r): independent observations per observation of an
    AR(1) series with the mean clean lag-one correlation r."""
    r = float(np.mean(list(rho.values())))
    return (1 - r) / (1 + r)


def fit(scans, raw, spreads, candidate, fixed):
    """Parameters of one candidate, from these scans only."""
    scales = fit_scales(scans, raw, spreads)
    z = normalised(scans, raw, scales)
    emissions = fit_emissions(scans, z)
    rho = dependence(scans, z)
    beta = 1.0 if candidate["beta"] == 1 else tempering(rho)
    return {"nu": NU, "hazard": fixed["hazard"], "type_weights": fixed["type_weights"], "beta": beta,
            "channels": list(B.NAMES), "feature_config_hash": features.config_hash(),
            "clean_lag1_correlation": rho,
            "pitch": {key: {**scales[key], "location": emissions[p][0].tolist(),
                            "scale": emissions[p][1].tolist()}
                      for key, p in (("1", 1.0), ("5", 5.0))}}
