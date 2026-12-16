"""Stage 9, steps 4-6: matched healthy-tip / double-tip scenes from the official simulator.

Set A  stationary official surfaces (6 categories x 2 pitches x 6 repetitions); each scene is scanned
       with a healthy tip and with a double tip drawn by the official sampler. Same surface,
       confounders and noise seed, so the two scans are identical before onset.
Set B  the sample itself changes at a pseudo-onset row r (density, category, grating, lattice); each
       scene is scanned with a healthy tip and with a double tip that starts at r.

For every scan: oracle statistics at the (twin's) true lag and its control lags, and the blind grid of
configs/stage9_protocol.json (violations before and after the known change row for every hypothesis).
Observability of each double tip is measured from the noise-free images, independent of the residual.

Writes runs/stage9/synth/<scene>_<tip>.npz (blind counts) and reports/stage9_synth.json.
Usage: stage9_synth.py [--limit N]   (N scenes, for a smoke test)
"""
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_common as C
import stage9_train_oracle as O
from simulator import surfaces as SF, tips as TP, twin as TW

P = C.protocol()
MASTER = int(P["synthetic"]["master_seed"])
OUT = C.RUNS / "synth"
KINDS = ("beads", "linear_fibers", "circular_fibers", "pores", "bacteria")
DZ_GRID = np.array(P["blind_grid"]["dz_nm"], dtype=np.float64)
MIN_PRE, THR, CTRL_MIN = 20, 0.2, 0.7


# ----------------------------------------------------------------------------- scenes
def sub_seed(*parts):
    return int(np.random.SeedSequence([MASTER, *[int(p) for p in parts]]).generate_state(1, dtype=np.uint64)[0] >> 1)


def feature_list(kind, seed, pitch, n=C.N):
    """The feature draws of the official generate_surface, in the same order."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    radii, lengths, heights, density = SF._PRESETS[kind]
    width = depth = n * pitch
    count = max(1, round(density * (width / 1024) * (depth / 1024)))
    feats = []
    for _ in range(count):
        center = rng.uniform(0, (width, depth))
        radius = rng.uniform(*radii)
        half_length = rng.uniform(*lengths)
        height = radius if heights is None else rng.uniform(*heights)
        angle = rng.uniform(0, np.pi)
        feats.append((kind, center, radius, half_length, height, angle))
    return feats


def render(feats, pitch, n=C.N):
    S = np.zeros((n, n), dtype=np.float32)
    for kind, center, radius, half_length, height, angle in feats:
        SF._stamp(S, kind, pitch, center, radius, half_length, height, angle)
    return S


def lattice(pitch, r_row, n=C.N):
    """Hexagonal lattice of identical beads below row r (out-of-distribution stress)."""
    a = 30.0 if pitch == 1.0 else 35.0
    rad = 13.0 if pitch == 1.0 else 15.0
    feats = []
    y, j = r_row * pitch + rad, 0
    while y < n * pitch:
        x = (0.5 * a if j % 2 else 0.0)
        while x < n * pitch:
            feats.append(("beads", (x, y), rad, 0.0, rad, 0.0))
            x += a
        y += a * math.sqrt(3) / 2
        j += 1
    return feats, a


def build_scene(spec):
    """Return (surface, description) for one scene specification."""
    pitch, r, sc = spec["pitch"], spec["onset"], spec["scenario"]
    s1, s2, s3 = spec["surface_seed"], spec["surface_seed2"], spec["thin_seed"]
    rp = r * pitch
    if sc == "stationary":
        return SF.generate_surface(spec["kind"], seed=s1, shape=(C.N, C.N), pixel_size_nm=pitch), spec["kind"]
    if sc in ("density_down", "density_up"):
        feats = feature_list(spec["kind"], s1, pitch)
        u = np.random.Generator(np.random.PCG64(s3)).random(len(feats))
        after = np.array([f[1][1] >= rp for f in feats])
        thin = after if sc == "density_down" else ~after
        return render([f for f, t, x in zip(feats, thin, u) if (not t) or x < 0.25], pitch), spec["kind"]
    if sc == "category_switch":
        fa = [f for f in feature_list(spec["kind"], s1, pitch) if f[1][1] < rp]
        fb = [f for f in feature_list(spec["kind2"], s2, pitch) if f[1][1] >= rp]
        return render(fa + fb, pitch), f"{spec['kind']}>{spec['kind2']}"
    if sc in ("to_grating", "from_grating", "grating_change"):
        g1 = SF.generate_surface("grating", seed=s2, shape=(C.N, C.N), pixel_size_nm=pitch)
        if sc == "grating_change":
            other = SF.generate_surface("grating", seed=s1, shape=(C.N, C.N), pixel_size_nm=pitch)
            S = other.copy(); S[r:] = g1[r:]
            return S, "grating>grating"
        feat = SF.generate_surface(spec["kind"], seed=s1, shape=(C.N, C.N), pixel_size_nm=pitch)
        S = feat.copy()
        if sc == "to_grating":
            S[r:] = g1[r:]
            return S, f"{spec['kind']}>grating"
        S[:r] = g1[:r]
        return S, f"grating>{spec['kind']}"
    if sc == "bead_lattice":
        fa = [f for f in feature_list("beads", s1, pitch) if f[1][1] < rp]
        fb, a = lattice(pitch, r)
        return render(fa + fb, pitch), f"beads>lattice{a:.0f}nm"
    raise ValueError(sc)


def specs():
    out = []
    kinds_a = (*KINDS, "grating")
    for pi, pitch in enumerate((1.0, 5.0)):
        for ki, kind in enumerate(kinds_a):
            for rep in range(6):
                out.append({"set": "A", "scenario": "stationary", "kind": kind, "kind2": None, "pitch": pitch, "rep": rep,
                            "key": (1, pi, ki, rep)})
        for si, sc in enumerate(P["synthetic"]["set_B_scenarios"]):
            for rep in range(4):
                kind = "beads" if sc == "bead_lattice" else KINDS[(rep + si) % 5]
                out.append({"set": "B", "scenario": sc, "kind": kind, "kind2": KINDS[(rep + si + 2) % 5], "pitch": pitch,
                            "rep": rep, "key": (2, pi, si, rep)})
    for i, s in enumerate(out):
        k = s.pop("key")
        s["scene_id"] = f"{s['set']}_{s['scenario']}_{s['kind']}_{int(s['pitch'])}nm_{s['rep']}"
        s["surface_seed"], s["surface_seed2"], s["thin_seed"] = sub_seed(*k, 1), sub_seed(*k, 2), sub_seed(*k, 3)
        s["tip_seed"], s["seed"] = sub_seed(*k, 4), sub_seed(*k, 5)
        _, meta = TP.sample_tip_schedule("double_tip", seed=s["tip_seed"], pixel_size_nm=s["pitch"])
        s["tip_params"] = meta["tip_params"]
        s["onset"] = int(meta["onset_line"])          # Set A: tip onset; Set B: also the row where the sample changes
    return out


# ----------------------------------------------------------------------------- blind grid
def grid_lags(pitch):
    if pitch == 1.0:
        v = np.arange(-40, 41, 2)
        lo, hi = 5.0, 40.0
    else:
        v = np.arange(-8, 9)
        lo, hi = 1.0, 8.0
    return [(int(du), int(dv)) for dv in v for du in v if lo <= math.hypot(du, dv) <= hi]


def blind_counts(chans, lags, onset, eps):
    """Violations and tested pixels before / after `onset` for every (lag, dz) of the grid (sound statistic)."""
    nl, nz = len(lags), len(DZ_GRID)
    pre_v, post_v = np.zeros((nl, nz)), np.zeros((nl, nz))
    pre_t, post_t = np.zeros(nl), np.zeros(nl)
    for li, (du, dv) in enumerate(lags):
        ay, ax = abs(dv), abs(du)
        (plo, phi), (qlo, qhi) = C.windows(onset, dv)
        ncol = C.N - 2 * ax
        pre_t[li] = 2 * max(phi - plo, 0) * ncol
        post_t[li] = 2 * max(qhi - qlo, 0) * ncol
        for c in chans:
            X, D = c["X32"], c["D32"]
            ctr = X[ay:C.N - ay, ax:C.N - ax]
            A = ctr - X[ay + dv:C.N - ay + dv, ax + du:C.N - ax + du]
            yy, xx = np.nonzero(A > eps)                 # A - dz > eps needs A > eps for every dz >= 0
            if yy.size == 0:
                continue
            a = A[yy, xx]
            b = ctr[yy, xx] - D[yy + ay - dv, xx + ax - du]
            row = yy + ay
            pm = (row >= plo) & (row < phi)
            qm = (row >= qlo) & (row < qhi)
            for zi, dz in enumerate(DZ_GRID):
                v = (a - dz > eps) & (b + dz > eps)
                pre_v[li, zi] += np.count_nonzero(v & pm)
                post_v[li, zi] += np.count_nonzero(v & qm)
    return pre_v, pre_t, post_v, post_t


def ratios(pre_v, pre_t, post_v, post_t):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (post_v / post_t[:, None]) / (pre_v / pre_t[:, None])
    r[(pre_v < MIN_PRE) | (post_t[:, None] <= 0)] = np.nan
    return r


def control_matrix(lags, pitch):
    L = np.array(lags, dtype=np.float64)
    rad = np.hypot(L[:, 0], L[:, 1])
    th = np.degrees(np.arctan2(L[:, 1], L[:, 0]))
    tol = 3.0 if pitch == 1.0 else 1.5
    sep = np.abs((th[:, None] - th[None, :] + 90) % 180 - 90)      # angle between the +-d axes
    return (np.abs(rad[:, None] - rad[None, :]) <= tol) & (sep >= 30.0)


def blind_events(pre_v, pre_t, post_v, post_t, lags, pitch):
    """Events of the protocol on the blind grid; returns (ratio, control summary, event mask)."""
    r = ratios(pre_v, pre_t, post_v, post_t)
    M = control_matrix(lags, pitch)
    cs = np.full(r.shape, np.nan)
    for li in range(len(lags)):
        sub = r[M[li]]
        ok = np.isfinite(sub)
        has = ok.any(axis=0)
        if has.any():
            with np.errstate(all="ignore"):
                cs[li, has] = np.nanmedian(sub[:, has], axis=0)
    ev = (r < THR) & (cs >= CTRL_MIN)
    return r, cs, ev


def blind_summary(pre_v, pre_t, post_v, post_t, lags, pitch, true=None):
    r, cs, ev = blind_events(pre_v, pre_t, post_v, post_t, lags, pitch)
    out = {"n_hyp": int(r.size), "n_informative": int(np.isfinite(r).sum()), "n_candidates": int((r < THR).sum()),
           "n_events": int(ev.sum()), "any_event": bool(ev.any()),
           "n_event_lags": int(ev.any(axis=1).sum())}
    if ev.any():
        # strongest event: most pre-onset violations among events
        w = np.where(ev, pre_v, -1)
        li, zi = np.unravel_index(np.argmax(w), w.shape)
        out["top_event"] = {"lag": list(lags[li]), "dz": float(DZ_GRID[zi]), "ratio": float(r[li, zi]),
                            "control": float(cs[li, zi]), "pre_viol": float(pre_v[li, zi])}
        out["event_lags"] = [list(lags[i]) for i in np.flatnonzero(ev.any(axis=1))][:60]
    if true is not None:
        du, dv, dz = true
        L = np.array(lags)
        d2 = (L[:, 0] - du) ** 2 + (L[:, 1] - dv) ** 2
        li = int(np.argmin(d2))
        zi = int(np.argmin(np.abs(DZ_GRID - dz)))
        near = d2 <= (2 if pitch == 1.0 else 0)
        out["true_hyp"] = {"grid_lag": list(lags[li]), "grid_dz": float(DZ_GRID[zi]),
                           "lag_error_px": float(math.sqrt(d2[li])),
                           "ratio": None if not np.isfinite(r[li, zi]) else float(r[li, zi]),
                           "control": None if not np.isfinite(cs[li, zi]) else float(cs[li, zi]),
                           "pre_viol": float(pre_v[li, zi]), "event": bool(ev[li, zi]),
                           "event_any_dz_near_lag": bool(ev[near].any()) if near.any() else False}
        if ev.any():
            el = L[ev.any(axis=1)]
            # share of event lags that lie on the true +-d axis within 2 grid steps (lag-specific or not)
            step = 2.0 if pitch == 1.0 else 1.0
            dist = np.minimum(np.hypot(el[:, 0] - du, el[:, 1] - dv), np.hypot(el[:, 0] + du, el[:, 1] + dv))
            out["event_lags_near_true"] = int((dist <= 2 * step).sum())
    return out


# ----------------------------------------------------------------------------- one scene
def evaluate(scan, pitch, onset, du, dv, dz, rsec, tag, lags):
    a, b = scan["height_trace"], scan["height_retrace"]
    sigma = C.noise_sigma(a, b)
    eps = 4 * math.sqrt(2) * sigma + 0.1
    chans = O.prepare(a, b, pitch, rsec, eps, sigma)
    for c in chans:
        c["X32"], c["D32"] = c["X"].astype(np.float32), c["D6"].astype(np.float32)
    rec = {"sigma_hat": sigma, "eps": eps, "oracle": O.lag_block(chans, du, dv, dz, eps, onset, pitch)}
    t = time.time()
    pv, pt, qv, qt = blind_counts(chans, lags, onset, np.float32(eps))
    rec["blind_seconds"] = time.time() - t
    rec["blind"] = blind_summary(pv, pt, qv, qt, lags, pitch, true=(du, dv, dz))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{tag}.npz", pre_v=pv.astype(np.float32), pre_t=pt, post_v=qv.astype(np.float32),
                        post_t=qt, lags=np.array(lags, dtype=np.int16), dz=DZ_GRID, eps=eps, onset=onset)
    return rec


def one(spec):
    t0 = time.time()
    pitch, onset = spec["pitch"], spec["onset"]
    du, dv, dz, rsec = C.lag_px(spec["tip_params"], pitch)
    S, desc = build_scene(spec)
    conf = TW.sample_confounders(spec["seed"])
    rate = TW.sample_line_rate_hz(spec["seed"], pitch)
    lags = grid_lags(pitch)
    base = {k: spec[k] for k in ("scene_id", "set", "scenario", "kind", "pitch", "rep", "onset")}
    base.update({"surface": desc, "du": du, "dv": dv, "dz": dz, "r_sec": rsec, "lag_nm": math.hypot(du, dv) * pitch,
                 "relief_nm": float(np.ptp(S))})
    recs, ideals = [], {}
    for tip in ("healthy", "double"):
        sched = (TP.hold_tip_state(TP.TipState(), C.N) if tip == "healthy"
                 else TP.tip_schedule("double_tip", onset, n_lines=C.N, **spec["tip_params"]))
        scan = TW.simulate_scan(S, sched, pitch, seed=spec["seed"], confounders=conf, line_rate_hz=rate)
        ideals[tip] = scan["ideal"].astype(np.float64)
        rec = dict(base, tip=tip)
        rec.update(evaluate(scan, pitch, onset, du, dv, dz, rsec, f"{spec['scene_id']}_{tip}", lags))
        recs.append(rec)
    # observability of the double tip, from the noise-free images only
    I0, J = ideals["healthy"], ideals["double"]
    D = (J - I0)[onset:]
    sh = np.full_like(I0, -np.inf)
    sh[max(dv, 0):C.N + min(dv, 0), max(du, 0):C.N + min(du, 0)] = I0[max(-dv, 0):C.N + min(-dv, 0), max(-du, 0):C.N + min(-du, 0)]
    Dg = (np.maximum(I0, sh - dz) - I0)[onset:]
    hit = np.flatnonzero(D.max(axis=1) > 0.3)
    eps = recs[1]["eps"]
    obs = {"max_D": float(D.max()), "first_observable_line": int(onset + hit[0]) if hit.size else -1,
           "px_D_gt_eps": int((D > eps).sum()), "px_Dghost_gt_eps": int((Dg > eps).sum()),
           "ghost_share": float(Dg.sum() / D.sum()) if D.sum() > 0 else None}
    obs["observable"] = obs["first_observable_line"] >= 0
    obs["strength"] = "unobservable" if not obs["observable"] else ("weak" if obs["max_D"] < 3.0 else "strong")
    for r in recs:
        r["observability"] = obs
        r["seconds"] = time.time() - t0
    return recs


if __name__ == "__main__":
    todo = specs()
    if "--limit" in sys.argv:
        k = int(sys.argv[sys.argv.index("--limit") + 1])
        todo = todo[::max(1, len(todo) // k)][:k]
    t0 = time.time()
    with Pool(4) as pool:
        res = [r for pair in pool.imap_unordered(one, todo, chunksize=1) for r in pair]
    res.sort(key=lambda r: (r["scene_id"], r["tip"]))
    name = "stage9_synth_smoke.json" if "--limit" in sys.argv else "stage9_synth.json"
    C.dump(C.REPORTS / name, {"protocol": str(C.PROTOCOL.relative_to(C.ROOT)), "n_scenes": len(todo),
                              "wall_seconds": time.time() - t0, "scans": res})
    for r in res:
        t, b = r["oracle"]["sound"]["true"], r["blind"]
        f = lambda v: "  n/a" if v is None else f"{v:5.2f}"
        print(r["scene_id"].ljust(40), r["tip"][:4], r["observability"]["strength"][:6].ljust(6), "true", f(t["ratio"]),
              "ctrl", f(r["oracle"]["sound"]["control_summary_ratio"]), "| blind events", b["n_events"], "lags", b["n_event_lags"],
              "true-hyp event", b["true_hyp"]["event"], f"| {r['seconds']:.0f}s")
