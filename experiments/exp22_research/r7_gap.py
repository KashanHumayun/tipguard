"""R7: DNA domain-gap diagnosis (preregistration amendment A5). NO training. The frozen bagD runs on matched scans.

Cumulative surface levels. All levels for one base surface share the chain centrelines, tip schedules,
confounders and twin noise seeds:
  A      official analytic fibres (circular_fibers / linear_fibers, official generator; its own geometry)
  B      thin curved worm-like-chain (WLC) fibres: a latent molecule, cylinder of radius r_mol on a flat substrate
  C      B + substrate roughness (Gaussian random field)
  D      C + broadening by an original-instrument tip (grey dilation, sphere apex of radius R_orig)
  E      D + fixed base-image texture (original instrument's residual pixel noise and line offsets after levelling)
  E_noR  E without roughness;  E_noD  E without original-tip broadening   (leave-one-out)
A-C are simulated LATENT surfaces. D-E emulate MEASURED base images that already carry instrument artefacts,
like the challenge's afMLevel base images. Then the official twin scans the surface with the challenge tip
schedules, confounders and noise, exactly as src/preprocessing/synth.py does for analytic surfaces.

  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r7_gap.py generate --n-surf 40
  EXTRACT_WORKERS=7 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py r7_A r7_B ...
  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r7_gap.py evaluate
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

paths.use_official_code()
from simulator.surfaces import generate_surface  # noqa: E402
from simulator.tips import CLASSES, TipState, hold_tip_state, sample_tip_schedule  # noqa: E402
from simulator.twin import dilate_rows, sample_confounders, sample_line_rate_hz, simulate_scan  # noqa: E402

MASTER = 2026121650
LEVELS = ("A", "A_acq", "B", "C", "D", "E", "E_acq", "E_noR", "E_noD")
ACQ_LINE_NOISE_NM = 0.2975  # every official afMLevel train scan has this line noise (public train manifest); analytic: 0.03-0.30
TIP_CLASSES = (0, 1, 3, 4)  # clean, blunting, double tip, debris: four matched tip states per surface
N = 1024

# Provisional parameter ranges (pixel units = nm of the latent image; the challenge resizes base images to
# 1024 px and assigns pitch 1 or 5 nm/px to the same image). Literature verification: see REPORT_R7.md.
# Physical units (nm), then lateral magnification M px/nm (the challenge resizes base images to 1024 px; heights unchanged).
P = dict(mag_px_per_nm=(1.5, 4.0), persistence_nm=(45.0, 55.0), contour_ring_nm=(100.0, 130.0), contour_open_nm=(100.0, 400.0),
         ring_frac=0.9, r_mol_nm=1.0, height_nm=(1.0, 2.0), coverage_fg=(0.10, 0.35),
         rough_rms_nm=(0.05, 0.20), rough_corr_nm=(2.0, 8.0),
         r_orig_nm=(2.0, 10.0), tex_pix_nm=(0.05, 0.15), tex_line_nm=(0.02, 0.10), tex_corr_px=(0.5, 1.5))


# ----------------------------------------------------------------------------------------------- surfaces
def _chain(rng, L, lp, closed):
    ds = 0.5
    n = int(L / ds)
    dth = rng.normal(0.0, np.sqrt(ds / lp), n)
    if closed:  # total turning 2*pi, then close the residual gap by a linear correction (approximate ring closure)
        dth += (2 * np.pi - dth.sum()) / n
    th = rng.uniform(0, 2 * np.pi) + np.cumsum(dth)
    xy = np.cumsum(np.stack([np.cos(th), np.sin(th)], 1) * ds, 0)
    if closed:
        xy -= np.outer(np.linspace(0, 1, n), xy[-1] - xy[0])
    return xy - xy.mean(0)


def wlc_centrelines(rng, prm, M, approx_w):
    """Super-sampled (2x) centreline mask from WLC chains (lengths in nm x M px/nm) placed until the target coverage."""
    m = np.zeros((2 * N, 2 * N), bool)
    target = rng.uniform(*prm["coverage_fg"])
    lp = rng.uniform(*prm["persistence_nm"]) * M
    total, need = 0.0, target * N * N / approx_w
    while total < need:
        closed = rng.random() < prm["ring_frac"]
        L = rng.uniform(*(prm["contour_ring_nm"] if closed else prm["contour_open_nm"])) * M
        xy = _chain(rng, L, lp, closed) + rng.uniform(0, N, 2)
        ij = np.round(xy * 2).astype(int) % (2 * N)
        m[ij[:, 1], ij[:, 0]] = True
        total += L
    return m


def latent(mask2, h, r_px):
    d = ndimage.distance_transform_edt(~mask2) / 2.0  # distance (px) to the nearest centreline
    z2 = h * np.sqrt(np.clip(1 - (d / r_px) ** 2, 0, None))  # cylinder cross-section, laterally magnified
    return z2.reshape(N, 2, N, 2).mean((1, 3))


def roughness(rng, rms, corr):
    f = ndimage.gaussian_filter(rng.standard_normal((N, N)), corr)
    return f * (rms / f.std())


def broaden(z, R, M):
    """Grey dilation by a sphere apex of radius R nm, in the magnified frame (lateral px = nm x M)."""
    rho_nm = np.sqrt(2 * R * max(float(np.ptp(z)), 0.1))
    rho = int(np.ceil(rho_nm * M))
    u = np.arange(-rho, rho + 1)
    rr = np.hypot(u[:, None], u[None, :]) / M  # nm
    k = np.where(rr <= R, np.sqrt(np.clip(R ** 2 - rr ** 2, 0, None)) - R, -1e3)
    return ndimage.grey_dilation(z, structure=k, mode="constant", cval=float(z.min()))


def texture(rng, pix, line, corr):
    t = ndimage.gaussian_filter(rng.standard_normal((N, N)), corr)
    return t * (pix / t.std()) + rng.normal(0, line, (N, 1))


def surfaces_for(i, ss, prm):
    """All levels' surfaces for base surface i (dict level -> float32 array)."""
    rng = np.random.default_rng(ss)
    pa = dict(M=rng.uniform(*prm["mag_px_per_nm"]), h=rng.uniform(*prm["height_nm"]), rough=rng.uniform(*prm["rough_rms_nm"]),
              corr_nm=rng.uniform(*prm["rough_corr_nm"]), R=rng.uniform(*prm["r_orig_nm"]), tpix=rng.uniform(*prm["tex_pix_nm"]),
              tline=rng.uniform(*prm["tex_line_nm"]), tcorr=rng.uniform(*prm["tex_corr_px"]))
    M = pa["M"]
    w_app_nm = 2 * np.sqrt(2 * pa["R"] * pa["h"])  # apparent width of a sphere-broadened cylinder (approx.)
    mask2 = wlc_centrelines(rng, prm, M, approx_w=max(w_app_nm, 2 * prm["r_mol_nm"]) * M)
    B = latent(mask2, pa["h"], prm["r_mol_nm"] * M)
    R_ = roughness(rng, pa["rough"], pa["corr_nm"] * M)
    T_ = texture(rng, pa["tpix"], pa["tline"], pa["tcorr"])
    C = B + R_
    D = broaden(C, pa["R"], M)
    E = D + T_
    out = {"B": B, "C": C, "D": D, "E": E, "E_acq": E, "E_noR": broaden(B, pa["R"], M) + T_, "E_noD": C + T_}
    out["A"] = out["A_acq"] = generate_surface("circular_fibers" if i % 2 == 0 else "linear_fibers", seed=int(ss), shape=(N, N),
                                pixel_size_nm=1.0 if i % 4 < 2 else 5.0)
    return {k: v.astype(np.float32) for k, v in out.items()}, pa


# ----------------------------------------------------------------------------------------------- scans
def plan(n_surf):
    seeds = np.random.SeedSequence(MASTER).generate_state(n_surf * (1 + 2 * len(TIP_CLASSES)), dtype=np.uint64)
    seeds = [int(s) & (2 ** 63 - 1) for s in seeds]
    out = []
    for i in range(n_surf):
        b = seeds[i * (1 + 2 * len(TIP_CLASSES)):(i + 1) * (1 + 2 * len(TIP_CLASSES))]
        out.append(dict(surface=i, surface_seed=b[0], pitch=1.0 if i % 4 < 2 else 5.0,
                        tips=[dict(cls=c, tip_seed=b[1 + 2 * j], seed=b[2 + 2 * j]) for j, c in enumerate(TIP_CLASSES)]))
    return out


def scan_one(S, pitch, cls, tip_seed, seed, acq=False):
    sched, tmeta = sample_tip_schedule(CLASSES[cls], seed=int(tip_seed), pixel_size_nm=float(pitch), n_lines=N)
    conf = sample_confounders(int(seed))
    if acq:  # afMLevel-like acquisition: only the line-noise amplitude changes; same noise stream (same seed)
        from dataclasses import replace
        conf = replace(conf, line_noise_nm=ACQ_LINE_NOISE_NM)
    rate = sample_line_rate_hz(int(seed), float(pitch))
    sc = simulate_scan(S, sched, float(pitch), seed=int(seed), confounders=conf, line_rate_hz=rate)
    nominal = dilate_rows(S, hold_tip_state(TipState(), N), float(pitch))
    fo, dmax, _ = synth.observability(sc["ideal"], nominal, tmeta["onset_line"])
    return sc, dict(degradation_class=tmeta["degradation_class"], onset_line=tmeta["onset_line"], detach_line=-1,
                    tip_params=tmeta["tip_params"], first_observable_line=fo, max_abs_D_nm=dmax)


def job(p):
    S_all, pa = surfaces_for(p["surface"], p["surface_seed"], P)
    metas = []
    for lev in LEVELS:
        d = synth.SYNTH_DIR / f"r7_{lev}"
        for t in p["tips"]:
            sid = f"scan_r7{lev}_{p['surface']:03d}_{t['cls']}"
            if (d / f"{sid}.npz").exists() and (d / f"{sid}.json").exists():
                continue
            t0 = time.perf_counter()
            sc, m = scan_one(S_all[lev], p["pitch"], t["cls"], t["tip_seed"], t["seed"], acq=lev.endswith("_acq"))
            m.update(scan_id=sid, file=f"{sid}.npz", split=f"r7_{lev}", level=lev, surface=p["surface"], seed=t["seed"],
                     tip_seed=t["tip_seed"], surface_seed=p["surface_seed"], pixel_size_nm=p["pitch"], fov_nm=[N * p["pitch"]] * 2,
                     sample_source="r7", sample_category=f"r7_{lev}", nominal_R0_nm=2.0, nominal_alpha_deg=15.0,
                     surface_params=pa, generation_seconds=time.perf_counter() - t0)
            synth.save(d, sid, {"height_trace": sc["height_trace"], "height_retrace": sc["height_retrace"]})
            (d / f"{sid}.json").write_text(json.dumps(m))
            metas.append(sid)
    return len(metas)


def generate(n_surf, workers):
    for lev in LEVELS:
        (synth.SYNTH_DIR / f"r7_{lev}").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        n = sum(pool.map(job, plan(n_surf)))
    print(f"generated {n} scans for {n_surf} surfaces x {len(TIP_CLASSES)} tips x {len(LEVELS)} levels in {time.perf_counter() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------- descriptors
def descriptors(trace):
    """Morphology of the HEALTHY part of a scan (lines 0-102), comparable across official and simulated scans."""
    z = np.asarray(trace, dtype=np.float64)[:103]
    z = z - np.median(z, axis=1, keepdims=True)
    zs = ndimage.gaussian_filter(z, 1.0)
    m = zs > 0.5
    m = ndimage.binary_opening(m, iterations=1)
    from skimage.morphology import skeletonize
    sk = skeletonize(m)
    edt = ndimage.distance_transform_edt(m)
    bg = z[~ndimage.binary_dilation(m, iterations=3)]
    spec = np.abs(np.fft.rfft(z - z.mean(1, keepdims=True), axis=1)) ** 2
    spec = spec.mean(0)
    hf = float(spec[len(spec) // 4:].sum() / spec[1:].sum())
    lab, nlab = ndimage.label(m)
    comp = ndimage.sum(sk, lab, index=np.arange(1, nlab + 1)) if nlab else np.array([np.nan])
    comp = comp[comp >= 10] if np.any(comp >= 10) else np.array([np.nan])
    return dict(comp_len_med=float(np.median(comp)), fg=float(m.mean()), p99=float(np.percentile(z, 99)), fg_height_med=float(np.median(z[m])) if m.any() else np.nan,
                width_px=float(2 * edt[sk].mean()) if sk.any() else np.nan, bg_std=float(bg.std()) if bg.size else np.nan,
                hf_power=hf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "smoke"])
    ap.add_argument("--n-surf", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a.n_surf, a.workers)
    else:  # smoke: build one surface set, print timings and surface statistics; writes nothing
        t0 = time.perf_counter()
        pl = plan(12)
        for p in pl[:12]:
            S_all, pa = surfaces_for(p["surface"], p["surface_seed"], P)
            sc, m = scan_one(S_all["E_acq"], p["pitch"], 0, p["tips"][0]["tip_seed"], p["tips"][0]["seed"], acq=True)
            d = descriptors(sc["height_trace"])
            print(p["surface"], p["pitch"], {k: round(v, 2) for k, v in pa.items()}, {k: round(v, 3) for k, v in d.items()})
        print("%.1fs" % (time.perf_counter() - t0))
