"""EXP18 obsTest / obsTrain: density-modulated surfaces (h = sub + M(x,y)*(S-sub)). Resumable.
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/gen/generate.py obsTest obsTrain
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from dataclasses import asdict
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/exp14_switch"))
import generate as g14  # noqa: E402  (also brings exp12 common)
from generate import *  # noqa: E402,F401,F403

SETS = {"obsTest": (40, 2026121518), "obsTrain": (60, 2026121519), "obsDev": (40, 2026121701), "obsE": (40, 2026121711), "obsF": (40, 2026121721)}  # obsDev: A9
SCEN = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]


def ramp(y, a, b, y0, L):
    t = np.clip((y - y0) / max(L, 1), 0, 1)
    t = t * t * (3 - 2 * t)
    return a + (b - a) * t


def coverage(spec):
    y = np.arange(N, dtype=float)
    p = spec
    k = p["scenario"]
    if k in ("S0", "S4"): return np.full(N, p["cn"])
    if k == "S5": return np.full(N, p["clow"])
    if k == "S1": return ramp(y, 0.0, p["cn"], p["r0"], p["L"])
    if k == "S2": return ramp(y, p["cn"], p["cend"], p["rr"], p["L"])
    if k == "S3": return ramp(y, p["clow"], p["cn"], p["rr"], p["L"])
    if k == "S6":
        return ramp(y, p["cn"], p["cend"], p["rr"], p["L"]) if p["dir"] == "down" else ramp(y, p["clow"], p["cn"], p["rr"], p["L"])


def build_mask(cov, mseed, pitch, sigma_nm):
    rng = np.random.default_rng(mseed)
    f = gaussian_filter(rng.standard_normal((N, N)), max(sigma_nm / pitch, 3.0), mode="wrap")
    u = (np.argsort(np.argsort(f.ravel())).reshape(N, N) + 0.5) / f.size  # uniform ranks
    M = np.clip((cov[:, None] - u) / 0.04, 0, 1)
    M = gaussian_filter(M, 2.0)
    M[cov <= 0] = 0.0
    return np.clip(M, 0, 1)


def build_S(p, pitch):
    S = generate_surface(p["cat"], seed=p["sseed"], shape=(N, N), pixel_size_nm=pitch)
    sub = float(np.percentile(S, p["sub_pct"]))
    M = build_mask(coverage(p["dens"]), p["mseed"], pitch, p["sigma_nm"])
    return sub + M * (S - sub), M, sub


def plan_set(name):
    n, master = SETS[name]
    rng = np.random.default_rng(np.random.SeedSequence(master))
    draw = lambda k: [int(x) for x in rng.integers(0, 2**63 - 1, size=k, dtype=np.int64)]
    plan = []
    for si, sc in enumerate(SCEN):
        cats = [CATS[i % 6] for i in range(n)]; rng.shuffle(cats)
        for j in range(n):
            pitch = (1.0, 5.0)[j % 2]
            sd, tsd, ss, ms = draw(4)
            d = dict(scenario=sc, cn=float(rng.uniform(0.6, 0.9)), clow=float(rng.uniform(0.05, 0.15)),
                     cend=float(rng.uniform(0.0, 0.10)), L=int(rng.integers(50, 201)), rr=int(rng.integers(150, 701)))
            if sc == "S1":
                d["r0"] = int(rng.integers(110, 451)); d["L"] = int(rng.integers(20, 81))
            if sc == "S6":
                d["dir"] = ["up", "down"][int(rng.integers(2))]
            kind = onset = tp = None
            if sc in ("S4", "S5", "S6"):
                kind = KINDS[j % 4]
                while True:
                    onset = int(rng.integers(150, 851))
                    if sc != "S6" or abs(onset - d["rr"]) >= 50: break
                _, tm = sample_tip_schedule(kind, seed=tsd, pixel_size_nm=pitch, n_lines=N)
                tp = tm["tip_params"]
            sid = f"scan_{name}_{len(plan):04d}"
            plan.append(dict(scan_id=sid, file=sid + ".npz", split=name, pitch=pitch, seed=sd, tip_seed=tsd,
                             cat=cats[j], sseed=ss, mseed=ms, sub_pct=float(rng.uniform(3, 10)),
                             sigma_nm=float(rng.uniform(30, 80)), dens=d,
                             tip=None if kind is None else dict(kind=kind, onset=onset, params=tp)))
    return plan


def generate_one(job):
    out, p = job
    out = Path(out)
    npz, js = out / p["file"], out / (p["scan_id"] + ".json")
    if npz.exists() and js.exists():
        return json.loads(js.read_text())
    t = time.perf_counter()
    pitch, seed = float(p["pitch"]), int(p["seed"])
    S, M, sub = build_S(p, pitch)
    sched = build_schedule(p["tip"])
    conf, rate = sample_confounders(seed), sample_line_rate_hz(seed, pitch)
    scan = simulate_scan(S, sched, pitch, seed=seed, confounders=conf, line_rate_hz=rate)
    if p["tip"]:
        nom = dilate_rows(S, hold_tip_state(TipState(), N), pitch)
        fo, dmax, _ = synth.observability(scan["ideal"], nom, p["tip"]["onset"])
        cls, onset, tp = synth.CLASSES.index(p["tip"]["kind"]), p["tip"]["onset"], p["tip"]["params"]
    else:
        fo, dmax, cls, onset, tp = -1, 0.0, 0, -1, {}
    cov = coverage(p["dens"])
    meta = dict(degradation_class=cls, onset_line=onset, detach_line=-1, tip_params=tp, seed=seed,
                surface_seed=int(p["sseed"]), surface_seed2=int(p["sseed"]), tip_seed=int(p["tip_seed"]),
                pixel_size_nm=pitch, fov_nm=[N * pitch] * 2, sample_source="analytic_density_masked",
                sample_category=p["cat"], nominal_R0_nm=2.0, nominal_alpha_deg=15.0,
                confounders=asdict(conf), line_rate_hz=rate, scan_angle_deg=0, observable_threshold_nm=synth.OBS_THRESHOLD_NM,
                first_observable_line=fo, max_abs_D_nm=dmax, scenario=p["dens"]["scenario"], density_params=p["dens"],
                mask_seed=int(p["mseed"]), substrate_percentile=p["sub_pct"], substrate_level_nm=sub, mask_sigma_nm=p["sigma_nm"],
                measured_row_coverage=[float(M[r].mean()) for r in (50, 300, 650, 950)],
                density_profile_sample={str(r): float(cov[r]) for r in range(0, N, 64)},
                scan_id=p["scan_id"], file=p["file"], split=p["split"], generation_seconds=time.perf_counter() - t)
    synth.save(out, p["scan_id"], {"height_trace": scan["height_trace"], "height_retrace": scan["height_retrace"]})
    js.write_text(json.dumps(meta, default=float))
    return meta


if __name__ == "__main__":
    plans = {n: plan_set(n) for n in sys.argv[1:]}
    for name, plan in plans.items():
        used = g14.used_seeds(exclude=set(SETS))
        for o, pl in plans.items():
            if o != name:
                used |= {int(x) for p in pl for x in (p["seed"], p["tip_seed"], p["sseed"], p["mseed"])}
        allseeds = [int(x) for p in plan for x in (p["seed"], p["tip_seed"], p["sseed"], p["mseed"])]
        assert not (set(allseeds) & used), "seed collision"
        assert len(set(allseeds)) == 4 * len(plan)
        out = synth.SYNTH_DIR / name; out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(4) as pool:
            metas = list(pool.map(generate_one, [(str(out), p) for p in plan], chunksize=4))
        (out / f"manifest_{name}.json").write_text(json.dumps(metas, indent=0, default=float))
        print(name, len(metas), "scans", f"{time.perf_counter()-t0:.0f}s", "seeds disjoint OK", flush=True)
