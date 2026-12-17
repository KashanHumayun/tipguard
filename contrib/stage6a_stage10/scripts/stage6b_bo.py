"""Stage 6B risk-aware Bayesian optimisation (ml-env: scikit-learn, scipy).

Objective R = 0.25 (J0 + J1) + 0.5 max(J0, J1) on the OOF fitting scans (+ geometric
alarm), constraint r <= 0.05 on the 120-scan optimisation bank of fresh clean
simulations at the policy's own tau_1, acquisition objective F = R + 1024 max(0, r - 0.05).
Existing Stage 5B GP, EI and candidate pool; budget 32 (3 anchors + 8 Sobol + 21 EI).
Equal-budget Sobol search with the same objective. Then grouped nested evaluation of both
procedures (searches rerun inside each outer fold).

Writes reports/stage6b_bo.json, reports/stage6b_nested.json, configs/stage6b_policy.json
(risk-aware BO incumbent) and configs/stage6b_frozen.json (all four comparators).
Policy-development results; the audit bank is not touched here.
"""

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import sys
import time

import numpy as np
from scipy.stats import qmc

import stage5_common as C
import stage5b_common as B
import stage5b_bo as BO
import stage6b_common as K
from evaluation import metrics
from spm import ROOT, features

_STATE = {}


def setup():
    if not _STATE:
        oof = B.Bank("oof")
        sim_scans, sim_bases, sim_g = K.load_sim("optimisation")
        _STATE.update(oof=oof, oof_g=K.load_g("oof", oof.scans), sim=K.ArrayBank(sim_scans, sim_bases), sim_g=sim_g)
    return _STATE


def problem(idx=None):
    s = setup()
    return K.Problem(s["oof"], s["oof_g"], s["sim"], s["sim_g"], idx)


def entry(prob, source, params, gp_info=None):
    pol, res = prob.evaluate(*params)
    return {"source": source, "w_A": pol["weights"]["gbdt_A"], "w_C": pol["weights"]["changeonly"],
            "w_U": pol["weights"]["cusum"], "half_life": pol["half_life"], **res, "gp": gp_info}


def finish(history, e, verbose):
    e["index"] = len(history)
    history.append(e)
    best = K.incumbent(history)
    e["incumbent_index"] = best
    e["incumbent_R"] = None if best is None else history[best]["R"]
    e["best_F"] = min(h["F"] for h in history)
    if verbose:
        p = e["points"]
        print(f"{e['index']:2d} {e['source']:16s} w=({e['w_A']:.3f},{e['w_C']:.3f},{e['w_U']:.3f}) h={e['half_life']:5.2f} "
              f"J0={e['J0']:6.1f} J1={e['J1']:6.1f} R={e['R']:6.1f} r={e['r']:.3f} F={e['F']:7.1f} "
              f"prem={p['1']['premature']} inc={e['incumbent_R']}", flush=True)


def run_bo(prob, verbose=False):
    design = [("anchor:" + n, (w_a, w_c, 0.0)) for n, (w_a, w_c) in BO.ANCHORS.items()]
    design += [("sobol", B.from_cube(u)) for u in qmc.Sobol(d=3, scramble=True, seed=B.SEED).random(B.N_SOBOL)]
    pool = BO.candidates()
    pool_x = np.array([B.gp_input(*c) for c in pool])
    history = []
    for source, params in design:
        finish(history, entry(prob, source, params), verbose)
    while len(history) < B.BUDGET:
        x = np.array([B.gp_input(e["w_A"], e["w_C"], e["half_life"]) for e in history])
        y = np.array([e["F"] for e in history])
        gp = BO.gp_model().fit(x, y)
        mu, total_sd = gp.predict(pool_x, return_std=True)
        noise = gp.kernel_.k2.noise_level * gp._y_train_std ** 2
        latent_sd = np.sqrt(np.maximum(total_sd ** 2 - noise, 1e-24))
        ei = BO.expected_improvement(mu, latent_sd, y.min())
        distance = np.min(np.linalg.norm(pool_x[:, None, :] - x[None, :, :], axis=2), axis=1)
        ei[distance < 1e-6] = -np.inf
        pick = int(np.argmax(ei))
        info = {"mean": float(mu[pick]), "sd_latent": float(latent_sd[pick]), "ei": float(ei[pick]),
                "best_F": float(y.min()), "kernel": str(gp.kernel_),
                "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_)}
        finish(history, entry(prob, "ei", tuple(pool[pick]), info), verbose)
    return history


def run_sobol(prob, verbose=False):
    history = []
    for u in qmc.Sobol(d=3, scramble=True, seed=B.SEED).random(B.BUDGET):
        finish(history, entry(prob, "sobol", B.from_cube(u)), verbose)
    return history


def fixed(prob, name):
    if name == "stage6a":
        cfg = json.loads((ROOT / "configs/stage5b_policy.json").read_text())
        params = (cfg["weights"]["gbdt_A"], cfg["weights"]["changeonly"], cfg["half_life"])
    else:  # fixed 60 % change-only + 40 % CUSUM, Stage 5B half-life
        params = (0.0, 0.6, K.HALF_LIFE_5B)
    return entry(prob, name, params)


# ---------- nested ----------

def outer_scores(params, inner, test):
    """Inner thresholds (tau_0, tau_1) of one policy applied to the held-out fold."""
    s = setup()
    pol = B.policy(*params)
    preds = K.extend(s["oof"].outputs(pol), s["oof_g"])
    scans = s["oof"].scans
    out = {}
    for k in (0, 1):
        tau = K.threshold(scans, preds, k, inner)
        rows = metrics.score_scans(C.scorable([scans[j] for j in test], [preds[j] for j in test]), tau)["per_scan"]
        out[str(k)] = {"latencies": [r["latency_lines"] for r in rows if r["degradation_class"]],
                       "outcomes": [r["outcome"] for r in rows if r["degradation_class"]],
                       "false_alarms": int(sum(r["predicted_onset"] >= 0 for r in rows if not r["degradation_class"]))}
    return out


def nested_fold(f):
    s = setup()
    fold_of = C.fold_of()
    fold = np.array([fold_of[sc["id"]] for sc in s["oof"].scans])
    inner, test = np.flatnonzero(fold != f).tolist(), np.flatnonzero(fold == f).tolist()
    prob = problem(inner)
    res = {"fold": f, "n_test": len(test)}
    stage6a = fixed(prob, "stage6a")
    for name, search in (("risk_aware_bo", run_bo), ("sobol", run_sobol)):
        h = search(prob)
        best = K.incumbent(h)
        chosen = h[best] if best is not None else stage6a  # failure -> Stage 6A retained
        res[name] = {"feasible_found": best is not None, "n_feasible": sum(e["feasible"] for e in h),
                     "params": [chosen["w_A"], chosen["w_C"], chosen["half_life"]],
                     "inner": {k: chosen[k] for k in ("J0", "J1", "R", "r")},
                     "outer": outer_scores((chosen["w_A"], chosen["w_C"], chosen["half_life"]), inner, test)}
    for name in ("stage6a", "fixed_60_40"):
        e = stage6a if name == "stage6a" else fixed(prob, name)
        res[name] = {"params": [e["w_A"], e["w_C"], e["half_life"]], "inner": {k: e[k] for k in ("J0", "J1", "R", "r")},
                     "feasible_inner": e["feasible"],
                     "outer": outer_scores((e["w_A"], e["w_C"], e["half_life"]), inner, test)}
    return res


def pool_nested(folds):
    out = {}
    for name in ("stage6a", "fixed_60_40", "risk_aware_bo", "sobol"):
        agg = {}
        for k in ("0", "1"):
            lat = [x for f in folds for x in f[name]["outer"][k]["latencies"]]
            oc = [x for f in folds for x in f[name]["outer"][k]["outcomes"]]
            agg[f"J{k}"] = float(np.mean(lat))
            agg[f"false_alarms_{k}_of_20"] = sum(f[name]["outer"][k]["false_alarms"] for f in folds)
            agg[f"premature_{k}"] = oc.count("premature")
            agg[f"missed_{k}"] = oc.count("missed")
        agg["R"] = K.risk(agg["J0"], agg["J1"])
        agg["per_fold_params"] = [f[name]["params"] for f in folds]
        if name in ("risk_aware_bo", "sobol"):
            agg["feasible_found_per_fold"] = [f[name]["feasible_found"] for f in folds]
        out[name] = agg
    return out


def policy_config(e, name, description, tau):
    cfg = json.loads((ROOT / "configs/stage5b_policy.json").read_text())
    cfg = copy.deepcopy(cfg)
    pol = B.policy(e["w_A"], e["w_C"], e["half_life"])
    cfg.update({"name": name, "description": description,
                "frozen": "after the Stage 6B searches, before any dev or audit-bank scan was scored with it",
                "weights": pol["weights"], "half_life": pol["half_life"], "tau": tau,
                "tau_source": "official 5 % rule on the OOF peaks (policy + geometric alarm) of the 20 fitting-clean scans",
                "bo_evaluation_index": e["index"], "adopted_by_rule": None,
                "feature_config_hash": features.config_hash()})
    return cfg


def summary(e):
    return {k: e[k] for k in ("source", "w_A", "w_C", "w_U", "half_life", "J0", "J1", "R", "r", "r_tau0", "feasible", "F", "points")
            if k in e} | ({"index": e["index"]} if "index" in e else {})


def main():
    started = time.time()
    prob = problem()
    print("risk-aware BO")
    bo = run_bo(prob, verbose=True)
    print("Sobol")
    sob = run_sobol(prob, verbose=True)
    ref = {n: fixed(prob, n) for n in ("stage6a", "fixed_60_40")}
    for n, e in ref.items():
        print(n, {k: e[k] for k in ("J0", "J1", "R", "r", "feasible")})
    # Stage 5B BO history under the new objective (no new search: diagnostic only)
    b_best, s_best = K.incumbent(bo), K.incumbent(sob)
    status = {"risk_aware_bo": "ok" if b_best is not None else "failed: no feasible policy among 32 evaluations",
              "sobol": "ok" if s_best is not None else "failed: no feasible policy among 32 evaluations"}
    chosen = {"stage6a": ref["stage6a"], "fixed_60_40": ref["fixed_60_40"],
              "risk_aware_bo": bo[b_best] if b_best is not None else None,
              "sobol": sob[s_best] if s_best is not None else None}
    for n, e in chosen.items():
        if e is not None:  # cached outputs = detector's row-by-row code; tau = official rule
            pol = B.policy(e["w_A"], e["w_C"], e["half_life"])
            preds = K.extend(prob.oof_bank.reference(pol), prob.oof_g)
            peaks = [float(p.max()) for sc, (p, _) in zip(prob.oof_bank.scans, preds) if not sc["class"]]
            assert metrics.calibrate_threshold(peaks, 0.05) == e["points"]["1"]["tau"], n
    frozen = {"label": "Stage 6B comparators, frozen before dev scoring and before the audit bank existed",
              "status": status,
              "comparators": {n: (None if e is None else {"w_A": e["w_A"], "w_C": e["w_C"], "w_U": e["w_U"],
                                                          "half_life": e["half_life"], "tau_0": e["points"]["0"]["tau"],
                                                          "tau_1": e["points"]["1"]["tau"], "R": e["R"], "r": e["r"]})
                              for n, e in chosen.items()}}
    if b_best is not None:
        B.dump(ROOT / "configs/stage6b_policy.json",
               policy_config(bo[b_best], "stage6b_risk_aware_policy",
                             "Stage 6B risk-aware BO incumbent (fusion of GBDT A, change-only, CUSUM; use with the Stage 6A geometric alarm)",
                             bo[b_best]["points"]["1"]["tau"]))
    B.dump(ROOT / "reports/stage6b_bo.json", {
        "label": "policy development on OOF fitting scans + optimisation bank; selection-optimistic",
        "spec": K.SPEC["objective"], "risk_aware_bo": bo, "sobol": sob, "fixed": {n: summary(e) for n, e in ref.items()},
        "incumbents": {"risk_aware_bo": b_best, "sobol": s_best}, "status": status,
        "seconds": time.time() - started,
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "sklearn": __import__("sklearn").__version__, "scipy": __import__("scipy").__version__}})
    print(json.dumps(frozen, indent=1))

    print("nested grouped evaluation (5 outer folds, 4 workers)", flush=True)
    t = time.time()
    with ProcessPoolExecutor(4) as pool:
        folds = list(pool.map(nested_fold, range(C.N_FOLDS)))
    nested = {"label": "grouped nested evaluation: both searches rerun inside each outer fold; thresholds and r from the inner folds",
              "residual_optimism": "base detectors, centres, CUSUM parameters and the candidate pool were built using all 100 fitting scans; the optimisation bank is shared by all folds",
              "folds": folds, "pooled": pool_nested(folds), "seconds": time.time() - t}
    B.dump(ROOT / "reports/stage6b_nested.json", nested)
    frozen["nested_pooled"] = nested["pooled"]
    K.dump(K.FROZEN, frozen)
    print(json.dumps(nested["pooled"], indent=1))


if __name__ == "__main__":
    main()
