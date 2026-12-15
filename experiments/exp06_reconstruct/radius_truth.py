"""Radius ground truth R_eff(y) = max(R(y), r_plat(y)) for train classes 1-2 from manifest tip_params.
Validated against simulator.tips.tip_schedule. Run: PYTHONPATH=. .venv/bin/python experiments/exp06_reconstruct/radius_truth.py"""
import numpy as np
from src import paths
from src.preprocessing.decode_cache import labels
paths.use_official_code()
from simulator.tips import tip_schedule, radius_per_line  # noqa: E402

R0, N = 2.0, 1024


def analytic(e):
    y0, tp = e["onset_line"], e["tip_params"]
    r = np.full(N, R0)
    if e["degradation_class"] == 1:
        y = np.arange(y0, N)
        r[y0:] = np.minimum(R0 + tp["rate_nm_per_line"] * (y - y0), tp["max_radius_nm"])
    elif e["degradation_class"] == 2:
        r[y0:] = max(tp.get("radius_nm") or R0, tp.get("plateau_radius_nm", 0.0))
    return r


def simulated(e):
    kind = {1: "gradual_blunting", 2: "abrupt_fracture"}[e["degradation_class"]]
    sched = tip_schedule(kind, e["onset_line"], n_lines=N, **e["tip_params"])
    return np.maximum(radius_per_line(sched).astype(np.float64),
                      np.array([s.plateau_radius_nm for s in sched]))


if __name__ == "__main__":
    out, worst = {}, 0.0
    for e in labels("train"):
        if e["degradation_class"] not in (1, 2):
            continue
        a, s = analytic(e), simulated(e)
        worst = max(worst, float(np.abs(a - s).max()))
        out[e["scan_id"]] = s.astype(np.float32)
        if e["degradation_class"] == 2:
            assert abs(e.get("plateau_radius_nm", 0.0) - e["tip_params"].get("plateau_radius_nm", 0.0)) < 1e-9
    (paths.DATA_PROCESSED / "exp06").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths.DATA_PROCESSED / "exp06" / "radius_truth_train.npz", **out)
    print(f"{len(out)} scans; max |analytic - simulator| = {worst:.2e} nm")
    fr = [e for e in labels("train") if e["degradation_class"] == 2]
    print("fracture: plateau>radius in", sum(e["tip_params"].get("plateau_radius_nm", 0) > (e["tip_params"].get("radius_nm") or 0) for e in fr), "of", len(fr),
          "| no radius change:", sum(not e["tip_params"].get("radius_nm") for e in fr))
    bl = [e for e in labels("train") if e["degradation_class"] == 1]
    print("blunting: reaches Rmax by end in", sum(e["onset_line"] + (e["tip_params"]["max_radius_nm"] - R0) / e["tip_params"]["rate_nm_per_line"] < N for e in bl), "of", len(bl))
    print("R_eff range post-onset:", min(float(v.max()) for v in out.values()), max(float(v.max()) for v in out.values()))
