"""EXP12 shared machinery: scan construction (row-stitching allowed), scoring with frozen exp09 + baseline."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing import synth  # noqa: E402
from src.models.learned_detector import (feature_matrix, llr_from_proba, cusum_scores, to_p)  # noqa: E402

paths.use_official_code()
from simulator.surfaces import generate_surface  # noqa: E402
from simulator.tips import tip_schedule, sample_tip_schedule, hold_tip_state, TipState  # noqa: E402
from simulator.twin import dilate_rows, sample_confounders, sample_line_rate_hz, simulate_scan  # noqa: E402
from evaluation.baseline import BaselineDetector  # noqa: E402
from evaluation import metrics  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp12"
SCORES = OUT / "scores"
SCORES.mkdir(parents=True, exist_ok=True)
CFG = json.loads((Path(__file__).parent / "config.json").read_text())
N = 1024
_M = None


def model():
    global _M
    if _M is None:
        _M = pickle.loads((paths.DATA_PROCESSED / "exp09" / "model_full.pkl").read_bytes())
    return _M


def exp09_p(X):
    M = model()
    p = M["params"]
    llr = llr_from_proba(M["model"].predict_proba(X.astype(np.float64))[:, 1], p["prior"])
    return to_p(cusum_scores(llr, p["k"], p["clip"]), p["s0"])


def baseline_p(trace, retrace, pitch):
    d = BaselineDetector({"pixel_size_nm": pitch})
    return np.array([d.step(y, trace[y], retrace[y])[0] for y in range(trace.shape[0])])


def build_surface(spec, pitch):
    if spec["type"] == "single":
        return generate_surface(spec["cat"], seed=spec["sseed"], shape=(N, N), pixel_size_nm=pitch)
    S1 = generate_surface(spec["cat"], seed=spec["sseed"], shape=(N, N), pixel_size_nm=pitch)
    S2 = generate_surface(spec["cat2"], seed=spec["sseed2"], shape=(N, N), pixel_size_nm=pitch) + spec.get("dz", 0.0)
    r = spec["row"]
    return np.vstack([S1[:r], S2[r:]])


def build_schedule(tip):
    if tip is None:
        return hold_tip_state(TipState(), N)
    return tip_schedule(tip["kind"], tip["onset"], n_lines=N, **tip["params"])


def run_job(job):
    """Simulate + score one scan; save curves to SCORES/<id>.npz and meta json. Resumable."""
    jid = job["id"]
    tgt, mp = SCORES / f"{jid}.npz", SCORES / f"{jid}.json"
    if tgt.exists() and mp.exists():
        return json.loads(mp.read_text())
    pitch, seed = float(job["pitch"]), int(job["seed"])
    S = build_surface(job["surface"], pitch)
    sched = build_schedule(job.get("tip"))
    conf, rate = sample_confounders(seed), sample_line_rate_hz(seed, pitch)
    scan = simulate_scan(S, sched, pitch, seed=seed, confounders=conf, line_rate_hz=rate)
    tr, re = scan["height_trace"], scan["height_retrace"]
    meta = {k: job[k] for k in job if k not in ("surface", "tip")}
    meta.update(surface=job["surface"], tip=job.get("tip"))
    if job.get("tip"):
        nom = dilate_rows(S, hold_tip_state(TipState(), N), pitch)
        fo, dmax, dline = synth.observability(scan["ideal"], nom, job["tip"]["onset"])
        meta.update(first_observable_line=fo, max_abs_D_nm=dmax,
                    eff_radius_end=float(synth.effective_radius(sched)[-1]))
    else:
        meta.update(first_observable_line=-1, max_abs_D_nm=0.0)
    p9 = exp09_p(feature_matrix(tr, re, pitch))
    arr = dict(p_exp09=p9.astype(np.float32))
    if job.get("baseline", True):
        arr["p_base"] = baseline_p(tr, re, pitch).astype(np.float32)
    if job.get("verify"):
        from evaluation import harness
        from src.models.learned_detector import LearnedDetector
        M = model()
        res = harness.run_scan(LearnedDetector.factory(M["model"], M["params"]), tr, re,
                               dict(pixel_size_nm=pitch))
        meta["step_vs_offline_maxdiff"] = float(np.max(np.abs(res["p_deg"] - p9)))
    np.savez_compressed(tgt, **arr)
    mp.write_text(json.dumps(meta, default=float))
    return meta


def run_jobs(jobs, workers=3):
    from concurrent.futures import ProcessPoolExecutor
    SCORES.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for i, m in enumerate(pool.map(run_job, jobs)):
            if i % 25 == 0:
                print(f"{i+1}/{len(jobs)}", flush=True)
