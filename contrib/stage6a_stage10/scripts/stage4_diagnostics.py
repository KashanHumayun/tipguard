"""Scientific diagnostics of the frozen Bayesian candidates. Nothing is selected
here. Fitting scans are examined out of fold. Writes reports/stage4_diagnostics.json.
"""

import json

import numpy as np
from scipy import stats
from scipy.special import logsumexp

import stage4_common as C
from spm import ROOT, bayes as B, features, stage2
from evaluation import metrics

BINS = (-384, -192, -64, 0, 32, 96, 256, 512)
ROW_BINS = (96, 192, 320, 512, 768, 1024)
PROBABILITY_BINS = (0, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0000001)
N_BLOCKS = 116


def read(name, split, scan_id):
    with np.load(C.RUNS / name / split / f"{scan_id}.npz") as z:
        return z["p_deg"], z["class_probs"]


def rank_correlation(a, b):
    return float(stats.spearmanr(a, b).statistic)


# -- elapsed time, stationarity, recovery (synthetic observations) -------------
def filtered(params, likelihoods):
    """p_deg after every block for [block, state] log likelihoods."""
    f = B.BeliefFilter(params["hazard"], params["type_weights"], params["beta"])
    return np.array([B.belief_outputs(f.update(v))[0] for v in likelihoods])


def log_likelihoods(params, key, z):
    q = params["pitch"][key]
    return np.array([B.emission_terms(v, np.array(q["location"]), np.array(q["scale"]),
                                      params["nu"]).sum(axis=1) for v in z])


def prior_only(params, tau):
    p = filtered(params, np.zeros((N_BLOCKS, B.N_STATES)))
    long = filtered(params, np.zeros((20000, B.N_STATES)))
    reached = np.flatnonzero(long >= tau)
    return {"p_deg_after_blocks": {str(n): float(p[n - 1]) for n in (1, 29, 58, 87, 116)},
            "maximum_in_scan": float(p.max()), "tau": tau, "reaches_tau_in_scan": bool(p.max() >= tau),
            "rows_needed_to_reach_tau": int((reached[0] + 1) * B.BLOCK) if reached.size else None}


def stationary_clean(params, tau, sequences=200, seed=20261214):
    """Simulated clean observations with the fitted clean marginals: independent
    in time, or AR(1) with the fitted lag-one correlation of each channel."""
    rng = np.random.default_rng(seed)
    out = {}
    for key in ("1", "5"):
        q = params["pitch"][key]
        rho = np.array(params["clean_lag1_correlation"][key])
        for kind, r in (("independent", np.zeros_like(rho)), ("autocorrelated", rho)):
            peaks = []
            for _ in range(sequences):
                g = rng.standard_normal((N_BLOCKS, rho.size))
                for n in range(1, N_BLOCKS):  # ghost: one step per observation (4 blocks)
                    g[n] = r * g[n - 1] + np.sqrt(1 - r ** 2) * g[n]
                seen = g[:N_BLOCKS // B.GHOST_EVERY, B.GHOST].copy()
                g[:, B.GHOST] = np.nan
                g[B.GHOST_EVERY - 1::B.GHOST_EVERY, B.GHOST] = seen
                z = np.array(q["location"])[0] + np.array(q["scale"])[0] * stats.t.ppf(stats.norm.cdf(g), params["nu"])
                peaks.append(filtered(params, log_likelihoods(params, key, z)).max())
            peaks = np.array(peaks)
            out[f"{key}nm_{kind}"] = {"share_above_0.5": float((peaks > 0.5).mean()),
                                      "share_reaching_tau": float((peaks >= tau).mean()),
                                      "median_peak": float(np.median(peaks))}
    return out


def transient(params, tau):
    """Typical clean observations with a run of typical blunting observations from
    block 20: alarm, and blocks needed afterwards to fall below 0.5."""
    out = {}
    for key in ("1", "5"):
        location = np.array(params["pitch"][key]["location"])
        for length in (1, 2, 5, 10, 20, 40):
            z = np.tile(location[0], (600, 1))
            z[20:20 + length] = location[1]
            z[[n for n in range(600) if (n + 1) % B.GHOST_EVERY], B.GHOST] = np.nan
            p = filtered(params, log_likelihoods(params, key, z))
            after = np.flatnonzero(p[20 + length:] < 0.5)
            out[f"{key}nm_{length}_blocks"] = {
                "peak": float(p.max()), "alarm": bool(p.max() >= tau),
                "blocks_to_fall_below_0.5": int(after[0]) if p[19 + length] >= 0.5 and after.size
                else (None if p[19 + length] >= 0.5 else 0)}
        z = np.tile(location[1], (600, 1))
        z[[n for n in range(600) if (n + 1) % B.GHOST_EVERY], B.GHOST] = np.nan
        hit = np.flatnonzero(filtered(params, log_likelihoods(params, key, z)) >= tau)
        out[f"{key}nm_blocks_to_alarm_under_sustained_change"] = int(hit[0]) + 1 if hit.size else None
    return out


def confusability(params):
    """[i, j]: log likelihood of state j minus that of clean, for an observation
    placed exactly at the fitted centre of state i. Rows and columns 0..4."""
    out = {}
    for key, q in params["pitch"].items():
        location, scale = np.array(q["location"]), np.array(q["scale"])
        table = np.array([B.emission_terms(location[i], location, scale, params["nu"]).sum(axis=1)
                          for i in range(B.N_STATES)])
        out[f"{key}nm"] = {"minus_clean": (table - table[:, :1]).tolist(),
                           "most_likely_state": table.argmax(axis=1).tolist()}
    return out


# -- real scans ----------------------------------------------------------------
def reliability(name, split, table):
    """Share of truly damaged rows per belief bin; every scan has weight one."""
    p, y, w = [], [], []
    for s in table:
        v = read(name, split, s["id"])[0][96:]
        p.append(v)
        y.append(np.arange(96, 96 + v.size) >= s["onset"] if s["class"] else np.zeros(v.size, bool))
        w.append(np.full(v.size, 1.0 / v.size))
    p, y, w = map(np.concatenate, (p, y, w))
    at = np.digitize(p, PROBABILITY_BINS) - 1
    rows = [{"bin": [PROBABILITY_BINS[i], min(PROBABILITY_BINS[i + 1], 1.0)],
             "weight_share": float(w[at == i].sum() / w.sum()),
             "mean_belief": float(np.average(p[at == i], weights=w[at == i])),
             "observed_damaged": float(np.average(y[at == i], weights=w[at == i]))}
            for i in range(len(PROBABILITY_BINS) - 1) if (at == i).any()]
    q = np.clip(np.where(y, p, 1 - p), 1e-15, 1)
    return {"bins": rows, "log_loss": float(np.average(-np.log(q), weights=w)),
            "brier": float(np.average((p - y) ** 2, weights=w)),
            "base_rate_damaged": float(np.average(y, weights=w))}


def recovery(name, split, table, tau):
    """What happens after wrong confident beliefs on undamaged rows."""
    out = {}
    for level, value in (("0.5", 0.5), ("tau", tau)):
        rose, fell = 0, 0
        for s in table:
            end = s["onset"] if s["class"] else 1024
            p = read(name, split, s["id"])[0][:end]
            hit = np.flatnonzero(p >= value)
            if hit.size:
                rose += 1
                fell += bool((p[hit[0]:] < value).any())
        out[level] = {"scans_crossing_while_undamaged": rose, "of": len(table),
                      "fell_back_before_damage_or_end": fell}
    return out


def evidence(models, fold_of, table):
    """Untempered evidence per observed block, log l(class) - log l(clean)."""
    out = {"around_onset": {}, "by_channel_after_onset": {}, "by_channel_clean_scans": {}}
    per_scan = {}
    for s in table:
        per_scan[s["id"]] = C.block_likelihoods(models[fold_of[s["id"]]], s)
    start = 96 + B.BLOCK * np.arange(N_BLOCKS)
    for c in range(1, 5):
        cells, channels = [[] for _ in BINS[:-1]], {"1": [], "5": []}
        for s in (s for s in table if s["class"] == c):
            delta = per_scan[s["id"]][:, c] - per_scan[s["id"]][:, 0]
            for i, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
                keep = (start - s["onset"] >= lo) & (start - s["onset"] < hi)
                if keep.any():
                    cells[i].append(delta[keep].sum(axis=1).mean())
            channels[B.pitch_key(s["pitch"])].append(delta[start >= s["onset"]].mean(axis=0))
        out["around_onset"][str(c)] = [float(np.mean(v)) if v else None for v in cells]
        out["by_channel_after_onset"][str(c)] = {
            k: dict(zip(B.NAMES, np.mean(v, axis=0).tolist())) for k, v in channels.items()}
    # what pushes undamaged scans towards damage: mixture of the damage states v clean
    totals = {}
    for s in (s for s in table if not s["class"]):
        ll = per_scan[s["id"]]
        mixture = logsumexp(ll[:, 1:], axis=1) - np.log(4) - ll[:, 0]  # [block, channel]
        totals[s["id"]] = dict(zip(B.NAMES, mixture.mean(axis=0).tolist()))
    out["by_channel_clean_scans"] = totals
    return out


def appearance(name, models, fold_of, scans, splits):
    """Is a clean scan's peak predicted by how it starts, or by how much it changes?"""
    out = {}
    for label, split, table in splits:
        clean = [s for s in table if not s["class"]]
        early, peak, change, rough = [], [], [], []
        for s in clean:
            p = read(name, split, s["id"])[0]
            params = models[fold_of[s["id"]]] if split == "oof" else models[-1]
            early.append(p[96:128].mean())
            peak.append(p.max())
            z = C.block_vectors(params, s)
            change.append(float(np.nanmean(np.abs(z[:, :B.N_BASE]))))
            rough.append(float(np.median(stage2.cached(s["id"])[0][:96, features.BASE_NAMES.index("rough")])))
        out[label] = {"n": len(clean), "early_score_vs_peak": rank_correlation(early, peak),
                      "mean_absolute_change_vs_peak": rank_correlation(change, peak),
                      "reference_roughness_vs_peak": rank_correlation(rough, peak)}
    return out


def profile(name, split, table):
    out = {"around_onset": {}, "clean_by_row": []}
    for c in range(1, 5):
        cells = [[] for _ in BINS[:-1]]
        for s in (s for s in table if s["class"] == c):
            p = read(name, split, s["id"])[0]
            d = np.arange(p.size) - s["onset"]
            for i, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
                keep = (d >= lo) & (d < hi) & (np.arange(p.size) >= 96)
                if keep.any():
                    cells[i].append(p[keep].mean())
        out["around_onset"][str(c)] = [float(np.mean(v)) if v else None for v in cells]
    clean = [read(name, split, s["id"])[0] for s in table if not s["class"]]
    out["clean_by_row"] = [{"mean": float(np.mean([p[a:b].mean() for p in clean])),
                            "median": float(np.median([p[a:b].mean() for p in clean]))}
                           for a, b in zip(ROW_BINS[:-1], ROW_BINS[1:])]
    return out


def summary(table, outputs, tau=None):
    if tau is None:
        tau = metrics.calibrate_threshold([p.max() for s, (p, _) in zip(table, outputs) if not s["class"]], 0.05)
    r = metrics.score_scans(C.scorable(table, outputs), tau)
    n = sum(not s["class"] for s in table)
    return {"tau": tau, "false_alarms": f"{round(r['false_alarm_rate_clean'] * n)}/{n}",
            "latency_mean": r["latency_lines"]["mean"], "outcomes": r["trigger_outcomes_degraded"],
            "macro_f1": r["macro_f1"],
            "valid_by_class": [sum(x["degradation_class"] == c and x.get("outcome") == "valid"
                                   for x in r["per_scan"]) for c in range(1, 5)]}


def log_odds_operating_point(models, fold_of, table):
    """Out-of-fold scores if the unbounded log odds of damage were thresholded
    instead of p_deg, which saturates at 1.0 in double precision."""
    outputs = []
    for s in table:
        core = B.BayesCore(models[fold_of[s["id"]]], s["pitch"])
        base, matrix = stage2.cached(s["id"])
        odds = np.empty(len(base))
        for y, (b, f) in enumerate(zip(base, matrix)):
            q = core.step(b, f)[1]
            belief = core.filter.log_belief
            odds[y] = logsumexp(belief[1:]) - belief[0]
        outputs.append((odds, q))
    return summary(table, outputs)


def memoryless(models, fold_of, scans, full):
    """Same emissions, untempered, fixed prior (1/2 clean, 1/8 each), no filter."""
    log_prior = np.log([0.5] + [0.125] * 4)

    def run(params, s):
        post = log_prior + C.block_likelihoods(params, s).sum(axis=2)
        q = np.exp(post - logsumexp(post, axis=1, keepdims=True))
        p = np.concatenate([np.zeros(96 + B.BLOCK - 1), np.repeat(1 - q[:, 0], B.BLOCK)])[:1024]
        return np.clip(p, 0, 1), q[-1]

    oof = [run(models[fold_of[s["id"]]], s) for s in scans["fit"]]
    result = summary(scans["fit"], oof)
    return {"oof": result, "dev": summary(scans["dev"], [run(full, s) for s in scans["dev"]], result["tau"]),
            "threshold_attainable": bool(result["tau"] <= 1)}


def radius(name, models, fold_of, scans, full, tau):
    def run(params, s):
        base, matrix = stage2.cached(s["id"])
        p, q = B.run_cached(params, s["pitch"], C.hide_radius(base), matrix)
        return p, q[-1]

    oof = [run(models[fold_of[s["id"]]], s) for s in scans["fit"]]
    out = {"oof_with_radius": summary(scans["fit"], C.load(C.RUNS / name / "oof", scans["fit"]), tau),
           "oof_hidden_same_tau": summary(scans["fit"], oof, tau),
           "oof_hidden_recalibrated": summary(scans["fit"], oof),
           "dev_hidden_same_tau": summary(scans["dev"], [run(full, s) for s in scans["dev"]], tau)}
    column = B._BASE_AT[0]
    missing = {s["id"]: float(np.mean(~np.isfinite(stage2.cached(s["id"])[0][96:, column])))
               for split in scans for s in scans[split]}
    stage3 = json.loads((ROOT / "reports/stage3_results.json").read_text())["tau"]
    methods = {"baseline": ("runs/pred_train", "runs/pred_train", stage3["baseline"]),
               "cusum": ("runs/stage2/cusum/fit", "runs/stage2/cusum/dev", stage3["cusum"]),
               "gbdt_B": ("runs/stage3/regularised/oof", "runs/stage3/regularised/dev", stage3["regularised_oof_tau"]),
               "gbdt_A": ("runs/stage3/standard/oof", "runs/stage3/standard/dev", stage3["standard_oof_tau"]),
               f"bayes_{name}": (f"runs/stage4/{name}/oof", f"runs/stage4/{name}/dev", tau)}
    for where, split, at in (("fitting", "fit", 0), ("dev", "dev", 1)):
        for label, keep in (("mostly_missing", lambda v: v > 0.5), ("mostly_present", lambda v: v <= 0.5)):
            table = [s for s in scans[split] if keep(missing[s["id"]])]
            out[f"{where}_{label}"] = {m: summary(table, C.load(ROOT / v[at], table), v[2])
                                       for m, v in methods.items()}
            out[f"{where}_{label}"]["n_scans"] = len(table)
    return out


def main():
    scans = {split: stage2.scan_table(split) for split in stage2.ALLOWED}
    fold_of = C.folds(scans["fit"])
    fit = json.loads((ROOT / "reports/stage4_fit.json").read_text())
    selected = fit["selected"]
    out = {"selected": selected, "onset_bins": BINS, "row_bins": ROW_BINS}
    for name in C.CANDIDATES:
        full = B.load_params(ROOT / f"configs/stage4_{name}.json")
        models, tau = C.load_folds(name), full["tau"]
        out[name] = {
            "prior_only": prior_only(full, tau), "stationary_clean": stationary_clean(full, tau),
            "transient": transient(full, tau),
            "reliability": {"oof": reliability(name, "oof", scans["fit"]), "dev": reliability(name, "dev", scans["dev"])},
            "recovery": {"oof": recovery(name, "oof", scans["fit"], tau), "dev": recovery(name, "dev", scans["dev"], tau)},
            "profile": {"oof": profile(name, "oof", scans["fit"]), "dev": profile(name, "dev", scans["dev"])},
            "appearance": appearance(name, models + [full], fold_of, scans,
                                     (("oof", "oof", scans["fit"]), ("dev", "dev", scans["dev"])))}
        out[name]["log_odds_oof"] = log_odds_operating_point(models, fold_of, scans["fit"])
        out[name]["clean_peaks"] = {split: {s["id"]: float(read(name, split, s["id"])[0].max())
                                            for s in table if not s["class"]}
                                    for split, table in (("oof", scans["fit"]), ("dev", scans["dev"]))}
        if name == selected:  # the emissions are shared by both candidates
            out["emission_evidence_oof"] = evidence(models, fold_of, scans["fit"])
            out["state_confusability"] = confusability(full)
            out["memoryless"] = memoryless(models, fold_of, scans, full)
            out["radius"] = radius(name, models, fold_of, scans, full, tau)
    C.dump(ROOT / "reports/stage4_diagnostics.json", out)
    print("done")


if __name__ == "__main__":
    main()
