"""Synthetic scans and ground truth from the OFFICIAL Challenge 3.10 digital twin.

Recipe (verified bit-exact against all analytic train scans, see experiments/exp04_synth):
    S     = surfaces.generate_surface(category, seed=surface_seed, pixel_size_nm=pitch)
    sched = tips.sample_tip_schedule(kind, seed=tip_seed, pixel_size_nm=pitch)
          (== tips.tip_schedule(kind, onset_line, **tip_params))
    conf  = twin.sample_confounders(seed);  rate = twin.sample_line_rate_hz(seed, pitch)
    scan  = twin.simulate_scan(S, sched, pitch, seed=seed, confounders=conf, line_rate_hz=rate)

Truth conventions (official, NOTE_evaluation_harness.md / D-014):
    tip_radius_per_line = max(radius_nm, plateau_radius_nm) per line (effective radius)
    first_observable_line = first line y >= onset with max_x |ideal_deg(y) - ideal_nominal(y)| > 0.3 nm
                            (our reconstruction of the definition; validated against train manifests)
Only analytic surfaces can be generated: SimuScan / afMLevel base images are not shipped.
"""

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src import paths

paths.use_official_code()
from simulator.surfaces import SURFACE_KINDS, generate_surface  # noqa: E402
from simulator.tips import (CLASSES, TipState, half_width_px, hold_tip_state,  # noqa: E402
                            sample_tip_schedule, tip_kernel, tip_schedule)
from simulator.twin import (dilate_rows, sample_confounders, sample_line_rate_hz,  # noqa: E402
                            simulate_scan)

OBS_THRESHOLD_NM = 0.3
SYNTH_DIR = paths.DATA_PROCESSED / "synth"


def effective_radius(schedule):
    return np.array([max(s.radius_nm, s.plateau_radius_nm) for s in schedule], dtype=np.float32)


def observability(ideal, ideal_nominal, onset, threshold=OBS_THRESHOLD_NM):
    """(first_observable_line, max_abs_D_nm, per-line max|D| (all lines)) from noise-free degraded vs nominal images."""
    full = np.abs(ideal.astype(np.float64) - ideal_nominal).max(axis=1).astype(np.float32)
    if onset < 0:
        return -1, 0.0, full
    per_line = full[onset:]
    hit = np.flatnonzero(per_line > threshold)
    return (int(onset + hit[0]) if hit.size else -1), float(per_line.max()), full


def simulate_entry(category, pitch, kind, *, surface_seed, tip_seed, seed, n=1024, with_truth=True):
    """Simulate one scan from seeds. Returns (arrays, meta)."""
    S = generate_surface(category, seed=int(surface_seed), shape=(n, n), pixel_size_nm=float(pitch))
    sched, tmeta = sample_tip_schedule(kind, seed=int(tip_seed), pixel_size_nm=float(pitch), n_lines=n)
    conf = sample_confounders(int(seed))
    rate = sample_line_rate_hz(int(seed), float(pitch))
    scan = simulate_scan(S, sched, float(pitch), seed=int(seed), confounders=conf, line_rate_hz=rate)
    meta = dict(degradation_class=tmeta["degradation_class"], onset_line=tmeta["onset_line"],
                detach_line=-1, tip_params=tmeta["tip_params"], seed=int(seed), surface_seed=int(surface_seed),
                tip_seed=int(tip_seed), pixel_size_nm=float(pitch), fov_nm=[n * float(pitch)] * 2,
                sample_source="analytic", sample_category=category, nominal_R0_nm=2.0, nominal_alpha_deg=15.0,
                confounders=asdict(conf), line_rate_hz=rate, scan_angle_deg=0,
                observable_threshold_nm=OBS_THRESHOLD_NM)
    arrays = {"height_trace": scan["height_trace"], "height_retrace": scan["height_retrace"]}
    if with_truth:
        nominal = dilate_rows(S, hold_tip_state(TipState(), n), float(pitch))
        fo, dmax, dline = observability(scan["ideal"], nominal, meta["onset_line"])
        meta.update(first_observable_line=fo, max_abs_D_nm=dmax)
        relief = float(np.ptp(S))
        post = sched[-1]
        h = half_width_px([sched[0], post], float(pitch), max(relief, 1.0))
        arrays.update(true_surface=S.astype(np.float32), tip_radius_per_line=effective_radius(sched),
                      ideal=scan["ideal"], max_abs_D_per_line=dline, tip_kernel_pre=tip_kernel(sched[0], float(pitch), h).astype(np.float32),
                      tip_kernel_post=tip_kernel(post, float(pitch), h).astype(np.float32))
    return arrays, meta


def reproduce_manifest_entry(e, with_truth=True):
    """Regenerate an official analytic scan from its manifest entry."""
    if e["sample_source"] != "analytic":
        raise ValueError("only analytic surfaces are reproducible (base images not shipped)")
    return simulate_entry(e["sample_category"], e["pixel_size_nm"], CLASSES[e["degradation_class"]],
                          surface_seed=e["surface_seed"], tip_seed=e["tip_seed"], seed=e["seed"],
                          with_truth=with_truth)


def save(out_dir, scan_id, arrays):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{scan_id}.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.rename(out_dir / f"{scan_id}.npz")


def plan_set(name, n_per_cell, master_seed, kind_weights, interleave=False):
    """Balanced class x pitch plan with seeds from a dedicated SeedSequence.

    Seeds are 63-bit integers spawned from SeedSequence(master_seed); collisions with
    official manifest seeds are checked by the caller. interleave=True orders the plan
    round-robin over the 10 class x pitch cells so every prefix is balanced.
    """
    rng = np.random.default_rng(np.random.SeedSequence(master_seed))
    kinds, probs = zip(*sorted(kind_weights.items()))
    plan, i = [], 0
    for cls in range(5):
        for pitch in (1.0, 5.0):
            for _ in range(n_per_cell):
                cat = str(rng.choice(kinds, p=np.array(probs) / sum(probs)))
                s1, s2, s3 = (int(x) for x in rng.integers(0, 2**63 - 1, size=3, dtype=np.int64))
                plan.append(dict(scan_id=f"scan_{name}_{i:04d}", file=f"scan_{name}_{i:04d}.npz", split=name,
                                 kind=CLASSES[cls], category=cat, pitch=pitch,
                                 surface_seed=s1, tip_seed=s2, seed=s3))
                i += 1
    if interleave:
        cells = {}
        for q in plan:
            cells.setdefault((q["kind"], q["pitch"]), []).append(q)
        plan = [q for group in zip(*cells.values()) for q in group]
        for j, q in enumerate(plan):
            q["scan_id"], q["file"] = f"scan_{name}_{j:04d}", f"scan_{name}_{j:04d}.npz"
    return plan


def generate_one(job):
    out_dir, p, *rest = job
    keep = rest[0] if rest else None
    target = Path(out_dir) / p["file"]
    meta_path = Path(out_dir) / (p["scan_id"] + ".json")
    if target.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())
    t = time.perf_counter()
    arrays, meta = simulate_entry(p["category"], p["pitch"], p["kind"], surface_seed=p["surface_seed"],
                                  tip_seed=p["tip_seed"], seed=p["seed"])
    meta.update(scan_id=p["scan_id"], file=p["file"], split=p["split"],
                generation_seconds=time.perf_counter() - t)
    if keep is not None:
        arrays = {k: arrays[k] for k in keep}
    save(out_dir, p["scan_id"], arrays)
    meta_path.write_text(json.dumps(meta))
    return meta
