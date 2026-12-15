"""Generate synthSwitch / switchTest (row-stitched surfaces, optional tip degradation). Resumable.
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp14_switch/generate.py synthSwitch switchTest
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dataclasses import asdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[1] / "experiments/exp12_counterfactual"))
import common as c12  # noqa: E402  (exp12 stitching + simulation pieces)
from common import *  # noqa: E402,F401,F403
from src.preprocessing.decode_cache import labels  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
CATS = ["beads", "linear_fibers", "circular_fibers", "pores", "bacteria", "grating"]
KINDS = ["gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup"]
SEEDKEYS = ("seed", "surface_seed", "tip_seed", "surface_seed2")


def used_seeds(exclude):
    used = {int(e[k]) for n in ("train", "val") for e in labels(n) for k in ("seed", "surface_seed", "tip_seed")}
    for f in (paths.DATA_PROCESSED / "synth").glob("*/manifest_*.json"):
        if f.parent.name in exclude:
            continue
        used |= {int(m[k]) for m in json.loads(f.read_text()) for k in ("seed", "surface_seed", "tip_seed")}
    plan = json.loads((paths.DATA_PROCESSED / "exp12" / "plan.json").read_text())
    for j in plan["A"] + plan["B"] + plan["C"]:
        used |= {int(j["seed"]), int(j["surface"]["sseed"])}
        if "sseed2" in j["surface"]:
            used.add(int(j["surface"]["sseed2"]))
    # exp12 group-A tip seeds are not stored in plan.json: replay the deterministic draws (plan.py: rA = spawn(3)[0], 3 draws x 60 surfaces)
    rA = np.random.default_rng(np.random.SeedSequence(2026121512).spawn(3)[0])
    used |= {int(x) for x in rA.integers(0, 2**63 - 1, size=180, dtype=np.int64)}
    return used


def plan_set(name, types, deg_pitch_cycle, master):
    """types: list of (btype, deg_kind or None). Pitch alternates so each type is balanced."""
    rng = np.random.default_rng(np.random.SeedSequence(master))
    draw = lambda: [int(x) for x in rng.integers(0, 2**63 - 1, size=4, dtype=np.int64)]
    plan = []
    cnt = {}
    for i, (typ, kind) in enumerate(types):
        key = (typ, kind is not None)
        pitch = (1.0, 5.0)[cnt.get(key, 0) % 2]
        cnt[key] = cnt.get(key, 0) + 1
        s1, s2, sd, tsd = draw()
        c1 = CATS[int(rng.integers(6))]
        row = int(rng.integers(150, 901))
        if typ == "category_switch":
            c2 = [c for c in CATS if c != c1][int(rng.integers(5))]; dz = 0.0
        elif typ == "same_category_reseed":
            c2, dz = c1, 0.0
        else:
            c2, dz, s2 = c1, float(rng.choice(CFG["sets"]["synthSwitch"]["height_steps_nm"])), s1
        surf = dict(type="stitch", cat=c1, sseed=s1, cat2=c2, sseed2=s2, row=row, dz=dz)
        tip = None
        if kind is not None:
            while True:
                onset = int(rng.integers(150, 901))
                if abs(onset - row) >= 50:
                    break
            _, tm = sample_tip_schedule(kind, seed=tsd, pixel_size_nm=pitch, n_lines=N)
            tip = dict(kind=kind, onset=onset, params=tm["tip_params"])
        sid = f"scan_{name}_{i:04d}"
        plan.append(dict(scan_id=sid, file=sid + ".npz", split=name, btype=typ, pitch=pitch, seed=sd, tip_seed=tsd,
                         surface=surf, tip=tip))
    return plan


def make_plan(name):
    S = CFG["sets"]
    if name == "synthSwitch":
        s = S[name]; n = s["n"]; nd = int(round(n * (1 - s["frac_clean_tip"]))); nc = n - nd
        mix = s["clean_mix"]
        nc_cat = int(round(nc * mix["category_switch"])); nc_re = int(round(nc * mix["same_category_reseed"])); nc_h = nc - nc_cat - nc_re
        types = [("category_switch", None)] * nc_cat + [("same_category_reseed", None)] * nc_re + [("height_step", None)] * nc_h
        # degraded: switch types in same 50/25/25 mix, kinds cycled
        dt = ["category_switch"] * (nd // 2) + ["same_category_reseed"] * (nd // 4) + ["height_step"] * (nd - nd // 2 - nd // 4)
        types += [(t, KINDS[i % 4]) for i, t in enumerate(dt)]
        master = s["master_seed"]
    else:
        s = S[name]; mix = s["clean_mix"]
        types = [(t, None) for t, k in mix.items() for _ in range(k)]
        dt = ["category_switch"] * 10 + ["same_category_reseed"] * 5 + ["height_step"] * 5
        types += [(t, KINDS[i % 4]) for i, t in enumerate(dt)]
        master = s["master_seed"]
    rng = np.random.default_rng(1)
    order = rng.permutation(len(types))  # interleave
    plan = plan_set(name, [types[i] for i in order], None, master)
    return plan


def generate_one(job):
    out, p = job
    out = Path(out)
    npz, js = out / p["file"], out / (p["scan_id"] + ".json")
    if npz.exists() and js.exists():
        return json.loads(js.read_text())
    t = time.perf_counter()
    pitch, seed = float(p["pitch"]), int(p["seed"])
    Sx = build_surface(p["surface"], pitch)
    sched = build_schedule(p["tip"])
    conf, rate = sample_confounders(seed), sample_line_rate_hz(seed, pitch)
    scan = simulate_scan(Sx, sched, pitch, seed=seed, confounders=conf, line_rate_hz=rate)
    if p["tip"]:
        nom = dilate_rows(Sx, hold_tip_state(TipState(), N), pitch)
        fo, dmax, _ = synth.observability(scan["ideal"], nom, p["tip"]["onset"])
        cls, onset, tp = synth.CLASSES.index(p["tip"]["kind"]), p["tip"]["onset"], p["tip"]["params"]
    else:
        fo, dmax, cls, onset, tp = -1, 0.0, 0, -1, {}
    sf = p["surface"]
    meta = dict(degradation_class=cls, onset_line=onset, detach_line=-1, tip_params=tp, seed=seed,
                surface_seed=int(sf["sseed"]), surface_seed2=int(sf["sseed2"]), tip_seed=int(p["tip_seed"]),
                pixel_size_nm=pitch, fov_nm=[N * pitch] * 2, sample_source="analytic_stitched",
                sample_category=f"{sf['cat']}->{sf['cat2']}", nominal_R0_nm=2.0, nominal_alpha_deg=15.0,
                confounders=asdict(conf), line_rate_hz=rate, scan_angle_deg=0, observable_threshold_nm=synth.OBS_THRESHOLD_NM,
                first_observable_line=fo, max_abs_D_nm=dmax, switch_type=p["btype"], switch_row=sf["row"],
                switch_dz_nm=sf["dz"], scan_id=p["scan_id"], file=p["file"], split=p["split"],
                generation_seconds=time.perf_counter() - t)
    synth.save(out, p["scan_id"], {"height_trace": scan["height_trace"], "height_retrace": scan["height_retrace"]})
    js.write_text(json.dumps(meta, default=float))
    return meta


if __name__ == "__main__":
    for name in sys.argv[1:]:
        plan = make_plan(name)
        used = used_seeds(exclude={name})
        allseeds = [int(x) for p in plan for x in (p["seed"], p["tip_seed"], p["surface"]["sseed"], p["surface"]["sseed2"])]
        assert not (set(allseeds) & used), "seed collision"
        uniq = {int(x) for p in plan for x in (p["seed"], p["tip_seed"], p["surface"]["sseed"])}
        assert len(uniq) == 3 * len(plan)
        out = synth.SYNTH_DIR / name; out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(7) as pool:
            metas = list(pool.map(generate_one, [(str(out), p) for p in plan], chunksize=4))
        (out / f"manifest_{name}.json").write_text(json.dumps(metas, indent=0, default=float))
        print(name, len(metas), "scans", f"{time.perf_counter()-t0:.0f}s", "seeds disjoint from train/val/synth*/exp12 OK", flush=True)
