"""R4 pilot (preregistration amendment A6): blind two-apex consistency evidence from causal windows.

A double tip is T dilated by K = {0, (d, -dz)}, so its image is K-open: I = (I erode K) dilate K. With
  E(x) = min(I(x), I(x+d) + dz)    (erosion by K),   O(x) = max(E(x), E(x-d) - dz)   (dilation by K),
the residual I - O >= 0 vanishes, up to noise, at the true (d, dz) of a double tip, and is large for unrelated offsets.
Z_W(y) = log(median over the grid / min over the grid) of the mean residual on informative pixels of the window
rows y-W+1..y. Only the measured trace is used. Nothing is trained.

  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r4_pilot.py generate
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r4_pilot.py profile
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing import synth  # noqa: E402

MASTER = 2026121660
SET = "r4Dev"
WINDOWS = (16, 32, 64, 128)
DZ_COARSE = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0])
MAX_OFF_NM = 40.0
CADENCE = 16  # Z recomputed every 16 lines and held in between (causal)
NPIX = 2048   # informative pixels sampled per window


# ------------------------------------------------------------------------------------------------ data
def plan():
    import collections
    from src.preprocessing.decode_cache import labels
    w = collections.Counter(e["sample_category"] for e in labels("train") if e["sample_source"] == "analytic")
    kinds, pr = zip(*sorted(w.items()))
    rng = np.random.default_rng(np.random.SeedSequence(MASTER))
    out = []
    for i in range(60):
        cat = str(rng.choice(kinds, p=np.array(pr) / sum(pr)))
        s1, s2, s3 = (int(x) for x in rng.integers(0, 2 ** 63 - 1, 3, dtype=np.int64))
        pitch = 1.0 if i % 2 == 0 else 5.0
        for kind in ("double_tip", "clean"):  # matched twin: same surface, confounders and noise seed
            out.append(dict(scan_id=f"scan_r4Dev_{i:03d}_{kind[:3]}", file=f"scan_r4Dev_{i:03d}_{kind[:3]}.npz", split=SET,
                            kind=kind, category=cat, pitch=pitch, surface_seed=s1, tip_seed=s2, seed=s3, surface=i))
    for i in range(30):  # repetitive hard negatives, clean tip
        cat = "grating" if i % 2 == 0 else "beads"
        s1, s2, s3 = (int(x) for x in rng.integers(0, 2 ** 63 - 1, 3, dtype=np.int64))
        out.append(dict(scan_id=f"scan_r4Dev_rep{i:03d}", file=f"scan_r4Dev_rep{i:03d}.npz", split=SET, kind="clean",
                        category=cat, pitch=1.0 if i % 4 < 2 else 5.0, surface_seed=s1, tip_seed=s2, seed=s3, surface=100 + i))
    return out


def gen_one(p):
    d = synth.SYNTH_DIR / SET
    if (d / f"{p['scan_id']}.npz").exists():
        return
    arrays, meta = synth.simulate_entry(p["category"], p["pitch"], p["kind"], surface_seed=p["surface_seed"],
                                        tip_seed=p["tip_seed"], seed=p["seed"])
    meta.update(scan_id=p["scan_id"], file=p["file"], split=SET, surface=p["surface"])
    synth.save(d, p["scan_id"], {k: arrays[k] for k in ("height_trace", "height_retrace")})
    (d / f"{p['scan_id']}.json").write_text(json.dumps(meta))


# ------------------------------------------------------------------------------------------------ statistic
def offsets(pitch, W):
    r = int(round(MAX_OFF_NM / pitch))
    dd = [(dy, dx) for dy in range(-min(r, W - 1), min(r, W - 1) + 1) for dx in range(-r, r + 1)
          if (dx or dy) and (dx * dx + dy * dy) * pitch * pitch <= MAX_OFF_NM ** 2 + 1e-9]
    return dd


def residual_map(Iw, pitch, rng, dmax_rows):
    """Mean K-opening residual for every (offset, dz) on informative pixels of window Iw. Returns (offsets, res[off, dz], noise)."""
    W, Nx = Iw.shape
    g = np.hypot(*np.gradient(ndimage.gaussian_filter(Iw, 1.0)))
    noise = 1.4826 * np.median(np.abs(np.diff(Iw, axis=1))) / np.sqrt(2)
    cand = np.argwhere(g > np.percentile(g, 70))
    if len(cand) < 200:
        return None
    pts = cand[rng.choice(len(cand), min(NPIX, len(cand)), replace=False)]
    ys, xs = pts[:, 0], pts[:, 1]
    offs, res = [], []
    for dy, dx in offsets(pitch, dmax_rows):
        y1, x1, y2, x2 = ys + dy, xs + dx, ys - dy, xs - dx
        ok = (y1 >= 0) & (y1 < W) & (x1 >= 0) & (x1 < Nx) & (y2 >= 0) & (y2 < W) & (x2 >= 0) & (x2 < Nx)
        if ok.sum() < 100:
            res.append([np.nan] * len(DZ_COARSE)); offs.append((dy, dx)); continue
        I0 = Iw[ys[ok], xs[ok]]; Ip = Iw[y1[ok], x1[ok]]; Im = Iw[y2[ok], x2[ok]]
        r = []
        for dz in DZ_COARSE:
            O = np.maximum(np.minimum(I0, Ip + dz), np.minimum(Im, I0 + dz) - dz)  # (I erode K) dilate K at x
            r.append(float(np.mean(I0 - O)))
        res.append(r); offs.append((dy, dx))
    return offs, np.array(res), noise


def window_Z(Iw, pitch, rng, ref):
    """Z = max over (d, dz) of log((r_ref + n) / (r_now + n)): how much MORE K-open the window is than the scan's own
    healthy reference lines. Returns (Z, best (dy, dx, dz))."""
    m = residual_map(Iw, pitch, rng, Iw.shape[0])
    if m is None or ref is None:
        return np.nan, None
    offs, r, noise = m
    roffs, rr, rn = ref
    idx = {o: i for i, o in enumerate(roffs)}
    sel = [i for i, o in enumerate(offs) if o in idx]
    rr_ = rr[[idx[offs[i]] for i in sel]]
    z = np.log((rr_ + rn) / (r[sel] + noise))
    if not np.isfinite(z).any():
        return np.nan, None
    k = np.nanargmax(z); i, j = np.unravel_index(k, z.shape)
    return float(z[i, j]), (*offs[sel[i]], float(DZ_COARSE[j]))


def scan_Z(trace, pitch, W, upto=1024):
    Z = np.asarray(trace, dtype=np.float64)
    Z = Z - np.median(Z, axis=1, keepdims=True)
    out = np.full(Z.shape[0], np.nan)
    rng = np.random.default_rng(0)
    ref = residual_map(Z[:103], pitch, rng, W)  # healthy reference lines, offsets limited as in the window
    last = np.nan
    for y in range(Z.shape[0]):
        if y >= max(W - 1, 103) and (y + 1) % CADENCE == 0 and y < upto:
            last, _ = window_Z(Z[y - W + 1:y + 1], pitch, rng, ref)
        out[y] = last
    return out


def profile():
    es = sorted((json.loads(p.read_text()) for p in (synth.SYNTH_DIR / SET).glob("scan_*.json")), key=lambda e: e["scan_id"])
    for e in [x for x in es if x["degradation_class"] == 3][:4]:
        with np.load(synth.SYNTH_DIR / SET / e["file"]) as a:
            tr = a["height_trace"]
        twin = e["scan_id"].replace("_dou", "_cle")
        with np.load(synth.SYNTH_DIR / SET / f"{twin}.npz") as a:
            tw = a["height_trace"]
        Z = tr - np.median(tr, axis=1, keepdims=True); Zt = tw - np.median(tw, axis=1, keepdims=True)
        fo = e["first_observable_line"]; du, dv, dz = e["tip_params"]["offset_nm"]
        print(e["scan_id"], e["pixel_size_nm"], e["sample_category"], "true (dv,du,dz)=(%.0f,%.0f,%.2f) px/nm" % (dv / e["pixel_size_nm"], du / e["pixel_size_nm"], dz), "fo", fo)
        for W in WINDOWS:
            y = min(1023, max(fo, 0) + W)
            rng = np.random.default_rng(0)
            ref = residual_map(Z[:103], e["pixel_size_nm"], rng, W); reft = residual_map(Zt[:103], e["pixel_size_nm"], rng, W)
            t0 = time.perf_counter(); z, b = window_Z(Z[y - W + 1:y + 1], e["pixel_size_nm"], rng, ref); dt = time.perf_counter() - t0
            zt, bt = window_Z(Zt[y - W + 1:y + 1], e["pixel_size_nm"], rng, reft)
            print(f"   W={W:3d} y={y} Z_double {z:.3f} best {b} | Z_twin {zt:.3f} best {bt} | {dt * 1000:.0f} ms/window")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["generate", "profile"]); a = ap.parse_args()
    if a.cmd == "generate":
        (synth.SYNTH_DIR / SET).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(6) as pool:
            list(pool.map(gen_one, plan()))
        print("generated", len(list((synth.SYNTH_DIR / SET).glob("*.npz"))))
    else:
        profile()
