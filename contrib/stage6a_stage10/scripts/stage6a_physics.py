"""Stage 6A: independent check of the geometric rule's assumptions against the official
simulator source (upstream/code/simulator, read only).

Verification only; no simulated scan is used for training or evaluation:
1. kernel slope: largest row-to-row step of the official tip kernel, nominal tip and the
   post-damage tips of the fit/dev manifests, against pitch * cot(15 deg);
2. dilation bound: official dilate_rows (default, exact half-width) and parachuting on small
   random test surfaces; also an explicitly truncated kernel;
3. confounders: per-row increments of drift, tilt and bow from the fit/dev manifests; tail of
   the official 1/f line-offset generator; Gaussian tail of the sensor-noise term;
4. channel alignment of the official reader on one clean fitting scan.

Writes reports/stage6a_physics.json.
"""

import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, data, geometric as GEO
from simulator import tips, twin

SEED = 20261214


def kernel_steps(state, pitch, half):
    k = tips.tip_kernel(state, pitch, half).astype(np.float64)
    finite = k > -1e9
    return float(np.max(np.diff(k, axis=0))), float(np.max(np.diff(k, axis=1))), float(np.max(-np.diff(k, axis=0)))


def manifest():
    labels = data.label_entries("train")
    splits = json.loads((ROOT / "configs/splits.json").read_text())["splits"]
    return [labels[s] for s in splits["fit"] + splits["dev"]]


def post_tip(entry):
    kind = tips.CLASSES[entry["degradation_class"]]
    schedule = tips.tip_schedule(kind, entry["onset_line"], n_lines=1024, **entry["tip_params"])
    return schedule[entry["onset_line"]], schedule[-1]


def test_surface(rng, n=72, relief=40.0):
    """Rough surface with cliffs, spikes and pits (worst cases for the slope bound)."""
    s = rng.normal(0, 1, (n, n)).cumsum(0).cumsum(1)
    s = (s - s.min()) / np.ptp(s) * relief * 0.5
    s[rng.integers(0, n, 12), rng.integers(0, n, 12)] += relief * 0.5   # spikes
    s[n // 2:, : n // 3] += relief * 0.3                                  # cliff
    s[rng.integers(0, n, 8), rng.integers(0, n, 8)] -= relief * 0.3       # pits
    return s


def main():
    out = {"cot15": 1 / math.tan(math.radians(15)), "nominal_tip": tips.TipState().__dict__ | {}}
    entries = manifest()
    out["manifest_fit_dev"] = {
        "nominal_alpha_deg": sorted({e["nominal_alpha_deg"] for e in entries}),
        "nominal_R0_nm": sorted({e["nominal_R0_nm"] for e in entries}),
        "scan_angle_deg": sorted({e["scan_angle_deg"] for e in entries}),
        "pitches_nm": sorted({e["pixel_size_nm"] for e in entries}),
        "fracture_params": sorted({tuple(sorted(e["tip_params"])) for e in entries if e["degradation_class"] == 2}),
        "debris_params": sorted({tuple(sorted(e["tip_params"])) for e in entries if e["degradation_class"] == 4}),
        "detach_lines": sorted({e["detach_line"] for e in entries}),
    }

    # 1. kernel steps
    ksteps = {}
    for pitch in (1.0, 5.0):
        half = int(math.ceil(120 / pitch))
        up, fast, down = kernel_steps(tips.TipState(), pitch, half)
        ksteps[f"nominal_{pitch:g}nm"] = {"max_row_rise": up, "max_row_fall": down, "max_col_step": fast,
                                          "bound": GEO.slope_bound(pitch), "ratio": up / GEO.slope_bound(pitch)}
    post = {}
    for e in entries:
        if e["degradation_class"] in (2, 3, 4):
            first, _ = post_tip(e)
            pitch = e["pixel_size_nm"]
            up = kernel_steps(first, pitch, int(math.ceil(150 / pitch)))[0]
            post.setdefault(tips.CLASSES[e["degradation_class"]], []).append(up / GEO.slope_bound(pitch))
    ksteps["post_damage_max_row_step_over_bound"] = {k: {"n": len(v), "max": max(v), "share_above_1": float(np.mean(np.array(v) > 1 + 1e-6))}
                                                     for k, v in post.items()}
    out["kernel"] = ksteps

    # 2. dilation and parachuting on random test surfaces
    rng = np.random.default_rng(SEED)
    dil = {}
    for pitch in (1.0, 5.0):
        worst, worst_par, worst_trunc = -np.inf, -np.inf, -np.inf
        for _ in range(6):
            s = test_surface(rng)
            sched = [tips.TipState()] * s.shape[0]
            img = twin.dilate_rows(s, sched, pitch).astype(np.float64)
            par = twin._parachute(img, 3.0 * 2, False)
            par_r = twin._parachute(img, 3.0 * 2, True)
            trunc = twin.dilate_rows(s, sched, pitch, half_width=2).astype(np.float64)
            b = GEO.slope_bound(pitch)
            worst = max(worst, np.max(np.diff(img, axis=0)) - b)
            worst_par = max(worst_par, np.max(np.diff(par, axis=0)) - b, np.max(np.diff(par_r, axis=0)) - b)
            worst_trunc = max(worst_trunc, np.max(np.diff(trunc, axis=0)) - b)
        dil[f"{pitch:g}nm"] = {"max_rise_minus_bound_default_kernel": float(worst),
                               "max_rise_minus_bound_after_parachute": float(worst_par),
                               "max_rise_minus_bound_truncated_half_width_2": float(worst_trunc)}
    # a tip change between rows: fracture-like plateau from row 36
    s = test_surface(rng)
    sched = [tips.TipState()] * 36 + [tips.TipState(plateau_radius_nm=12.0)] * (s.shape[0] - 36)
    img = twin.dilate_rows(s, sched, 1.0).astype(np.float64)
    rise = np.diff(img, axis=0).max(axis=1) - GEO.slope_bound(1.0)
    dil["plateau_change_at_row_36_1nm"] = {"max_rise_minus_bound_at_change": float(rise[35]),
                                           "max_elsewhere": float(np.delete(rise, 35).max())}
    out["dilation"] = dil

    # 3. confounders
    def per_row_background(c):
        bg = twin._background(twin.Confounders(**c), 1024, 1024, False)
        bg_r = twin._background(twin.Confounders(**c), 1024, 1024, True)
        return float(max(np.abs(np.diff(bg, axis=0)).max(), np.abs(np.diff(bg_r, axis=0)).max()))
    bgs = [per_row_background(e["confounders"]) for e in entries]
    pink = []
    for seed in range(2000):
        r = np.random.Generator(np.random.PCG64([seed, 5]))
        off = twin._pink(r, 2048, 0.3).reshape(1024, 2)
        inc = np.diff(off, axis=0)
        pink.append(float(np.min(inc, axis=1).max()))  # both channels rise together (min), worst row
    sd = math.sqrt(2) * max(e["confounders"]["sensor_noise_nm"] for e in entries)
    from math import erfc
    tail = lambda a: 0.5 * erfc(a / (sd * math.sqrt(2)))
    out["confounders"] = {
        "background_max_abs_row_increment_nm": max(bgs),
        "line_noise_rms_max_fit_dev": max(e["confounders"]["line_noise_nm"] for e in entries),
        "pink_rms0.3_max_joint_row_rise_nm": {"median": float(np.median(pink)), "p99": float(np.percentile(pink, 99)),
                                               "max_of_2000": float(max(pink))},
        "sensor_noise_max_fit_dev": max(e["confounders"]["sensor_noise_nm"] for e in entries),
        "sensor_difference_sd_max": sd,
        "p_one_pixel_both_channels_above_1nm": tail(1.0) ** 2,
        "expected_pixels_per_scan_both_above_1nm": tail(1.0) ** 2 * 1023 * 1024,
        "parachute": "running max along the fast axis of row-wise cot-Lipschitz terms: preserves the slow-axis bound; drop fixed per scan",
        "z_offset": "0 for every fit/dev scan (no fracture z_transient, no debris z_jump in the manifests)",
    }

    # 4. channel alignment of the official reader
    clean = next(e for e in entries if e["degradation_class"] == 0)
    tr, rt = data.load_scan(data.input_entries()[clean["scan_id"]])
    a = tr[300:340].astype(np.float64)
    b = rt[300:340].astype(np.float64)
    corr = lambda x, y: float(np.mean([np.corrcoef(u, v)[0, 1] for u, v in zip(x, y)]))
    out["alignment"] = {"scan": clean["scan_id"], "corr_same_position": corr(a, b), "corr_mirrored": corr(a, b[:, ::-1])}
    (ROOT / "reports/stage6a_physics.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
