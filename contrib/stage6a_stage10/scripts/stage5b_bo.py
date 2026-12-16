"""Gaussian-process Bayesian optimisation of the Stage 5B fusion policy (ml-env:
needs scikit-learn and scipy). Reads only the OOF predictions of the 100 fitting scans.

Objective: exact official mean penalised latency of the 80 degraded fitting scans at
the official 5 % threshold on the 20 fitting-clean fused peaks. Budget 32 evaluations:
3 anchors, 8 Sobol points, 21 expected-improvement steps (configs/stage5b_spec.json).

Writes reports/stage5b_bo.json (full history) and configs/stage5b_policy.json (the
frozen selected policy). These are policy-development results, not unbiased estimates.
"""

import json
import sys
import time

import numpy as np
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import stage5b_common as B
from spm import ROOT, features, fusion as F

ANCHORS = {"gbdt_A": (1.0, 0.0), "changeonly": (0.0, 1.0), "cusum": (0.0, 0.0)}


def candidates():
    """Fixed acquisition search set in (w_A, w_C, h)."""
    inner = qmc.Sobol(d=3, scramble=True, seed=B.SEED + 1).random(8192)
    points = [B.from_cube(u) for u in inner]
    edge = qmc.Sobol(d=2, scramble=True, seed=B.SEED + 2).random(512)
    for t, s in edge:
        h = B.MAX_HALF_LIFE * s
        points += [(t, 1.0 - t, h), (t, 0.0, h), (0.0, t, h)]
    for w_a, w_c in ANCHORS.values():
        points += [(w_a, w_c, h) for h in np.linspace(0.0, B.MAX_HALF_LIFE, 64)]
    return np.array(points)


def gp_model():
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=[0.3, 0.3, 0.3], length_scale_bounds=(1e-2, 1e1), nu=2.5)
              + WhiteKernel(1e-2, (1e-6, 1.0)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=8,
                                    random_state=B.SEED)


def expected_improvement(mu, sigma, best):
    sigma = np.maximum(sigma, 1e-12)
    z = (best - mu) / sigma
    return (best - mu) * norm.cdf(z) + sigma * norm.pdf(z)


def evaluate(bank, w_a, w_c, h):
    pol = B.policy(w_a, w_c, h)
    pts = B.operating_points(bank.scans, bank.outputs(pol))
    return pol, pts


def incumbent(history):
    """Lowest k = 1 latency; ties: lower k = 0 latency, fewer premature, earlier."""
    return min(range(len(history)), key=lambda i: (
        history[i]["points"]["1"]["latency_mean"], history[i]["points"]["0"]["latency_mean"],
        history[i]["points"]["1"]["premature"], i))


def run(bank):
    design = [("anchor:" + n, (w_a, w_c, 0.0)) for n, (w_a, w_c) in ANCHORS.items()]
    sobol = qmc.Sobol(d=3, scramble=True, seed=B.SEED).random(B.N_SOBOL)
    design += [("sobol", B.from_cube(u)) for u in sobol]
    pool = candidates()
    pool_x = np.array([B.gp_input(*c) for c in pool])
    history = []

    def record(source, params, gp_info=None):
        pol, pts = evaluate(bank, *params)
        entry = {"index": len(history), "source": source, "w_A": pol["weights"]["gbdt_A"],
                 "w_C": pol["weights"]["changeonly"], "w_U": pol["weights"]["cusum"],
                 "half_life": pol["half_life"], "objective": pts["1"]["latency_mean"],
                 "points": pts, "gp": gp_info}
        history.append(entry)
        best = incumbent(history)
        entry["incumbent_index"] = best
        entry["incumbent_objective"] = history[best]["objective"]
        print(f"{entry['index']:2d} {source:16s} w=({entry['w_A']:.3f},{entry['w_C']:.3f},{entry['w_U']:.3f}) "
              f"h={entry['half_life']:5.2f}  L1={pts['1']['latency_mean']:6.1f}  L0={pts['0']['latency_mean']:6.1f} "
              f"L2={pts['2']['latency_mean']:6.1f}  v/p/m={pts['1']['valid']}/{pts['1']['premature']}/{pts['1']['missed']}"
              f"  best={entry['incumbent_objective']:.1f}", flush=True)

    for source, params in design:
        record(source, params)
    while len(history) < B.BUDGET:
        x = np.array([B.gp_input(e["w_A"], e["w_C"], e["half_life"]) for e in history])
        y = np.array([e["objective"] for e in history])
        gp = gp_model().fit(x, y)
        mu, total_sd = gp.predict(pool_x, return_std=True)
        noise = gp.kernel_.k2.noise_level * gp._y_train_std ** 2
        latent_sd = np.sqrt(np.maximum(total_sd ** 2 - noise, 1e-24))
        ei = expected_improvement(mu, latent_sd, y.min())
        distance = np.min(np.linalg.norm(pool_x[:, None, :] - x[None, :, :], axis=2), axis=1)
        ei[distance < 1e-6] = -np.inf
        pick = int(np.argmax(ei))
        info = {"mean": float(mu[pick]), "sd_latent": float(latent_sd[pick]), "sd_total": float(total_sd[pick]),
                "ei": float(ei[pick]), "best_observed": float(y.min()), "kernel": str(gp.kernel_),
                "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
                "noise_sd_rows": float(np.sqrt(noise)),
                "fitted_mean_at_evaluated": [float(v) for v in gp.predict(x)]}
        record("ei", tuple(pool[pick]), info)
    return history


def main():
    started = time.time()
    bank = B.Bank("oof")
    oof = json.loads((ROOT / "reports/stage5_oof.json").read_text())
    history = run(bank)
    for i, name in enumerate(ANCHORS):  # anchors reproduce the base detectors exactly
        old = oof["operating_points"][B.OOF_TAU_KEY[name]]
        for k in map(str, B.POINTS):
            for field in ("tau", "false_alarms", "latency_mean", "valid", "premature", "missed", "macro_f1"):
                if field == "tau":
                    continue  # thresholds live on different scales; alarms are compared instead
                assert history[i]["points"][k][field] == old[k][field], (name, k, field)

    best = incumbent(history)
    chosen = history[best]
    anchors = {n: history[i] for i, n in enumerate(ANCHORS)}
    strongest = min(anchors, key=lambda n: (anchors[n]["objective"], list(ANCHORS).index(n)))
    s = anchors[strongest]["points"]
    c = chosen["points"]
    checks = {"k1_at_least_20_rows_lower": c["1"]["latency_mean"] <= s["1"]["latency_mean"] - 20,
              "k0_not_higher": c["0"]["latency_mean"] <= s["0"]["latency_mean"],
              "premature_at_most_5_more": c["1"]["premature"] <= s["1"]["premature"] + 5}
    adopted = all(checks.values())

    pol = B.policy(chosen["w_A"], chosen["w_C"], chosen["half_life"])
    preds = bank.reference(pol)  # the detector's own row-by-row code
    peaks = [float(p.max()) for sc, (p, _) in zip(bank.scans, preds) if not sc["class"]]
    from evaluation import metrics
    tau = metrics.calibrate_threshold(peaks, 0.05)
    assert tau == c["1"]["tau"]
    std = json.loads((ROOT / "configs/stage3_standard.json").read_text())
    chg = json.loads((ROOT / "configs/stage5_changeonly.json").read_text())
    config = {
        "name": "stage5b_policy",
        "description": "Stage 5B decision-aware fusion policy, selected by GP Bayesian optimisation on OOF fitting scans",
        "frozen": "after BO, before any dev scan was scored with it",
        "weights": pol["weights"], "half_life": pol["half_life"], "centers": pol["centers"],
        "clip": F.CLIP, "eps": F.EPS, "warmup_rows": F.WARMUP_ROWS,
        "tau": tau, "tau_source": "official 5 % rule on the OOF fused peaks of the 20 fitting-clean scans",
        "base_detectors": {
            "gbdt_A": {"model_file": std["model_file"], "persistence_rows": std["persistence_rows"]},
            "changeonly": {"model_file": chg["model_file"], "persistence_rows": chg["persistence_rows"]},
            "cusum": {"params_file": "configs/detector_cusum.json"}},
        "pitches_nm": std["pitches_nm"], "feature_config_hash": features.config_hash(),
        "bo_evaluation_index": best, "adopted_by_rule": adopted,
    }
    B.dump(ROOT / "configs/stage5b_policy.json", config)
    B.dump(ROOT / "reports/stage5b_bo.json", {
        "label": B.SPEC["bayesian_optimisation"]["label"], "spec": B.SPEC["bayesian_optimisation"],
        "selection_rule": B.SPEC["selection"], "history": history, "selected_index": best,
        "selected": {k: chosen[k] for k in ("w_A", "w_C", "w_U", "half_life", "objective", "points")},
        "strongest_individual": strongest, "adoption_checks": checks, "adopted": adopted,
        "fallback": None if adopted else strongest,
        "seconds": time.time() - started, "versions": {"python": sys.version.split()[0],
                                                     "numpy": np.__version__,
                                                     "sklearn": __import__("sklearn").__version__,
                                                     "scipy": __import__("scipy").__version__}})
    print(json.dumps({"selected": history[best]["source"], "index": best, "objective": chosen["objective"],
                      "strongest": strongest, "checks": checks, "adopted": adopted, "tau": tau}, indent=1))


if __name__ == "__main__":
    main()
