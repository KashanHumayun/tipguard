"""Fit the two frozen Bayesian candidates on fitting scans, predict every fitting
scan out of fold, set provisional thresholds and select one candidate.

Everything learned (normalisation, emissions, tempering) is refitted per fold.
No development, calibration or validation scan is read.

Writes models/stage4_*.json, runs/stage4/<name>/{oof,fit}/, configs/stage4_<name>.json,
configs/bayes.json (selected) and reports/stage4_fit.json.
"""

import json
import time

import numpy as np

import stage4_common as C
from spm import ROOT, bayes as B, bayes_fit as F, stage2
from evaluation import metrics


def cross_fitted(scans, peaks, fold_of):
    """False alarms when each fold uses the threshold of the other four folds."""
    alarms = {}
    for k in range(C.N_FOLDS):
        tau = C.threshold([s for s in scans if fold_of[s["id"]] != k], peaks)
        for s in scans:
            if not s["class"] and fold_of[s["id"]] == k:
                alarms[s["id"]] = bool(peaks[s["id"]] >= tau)
    return sorted(s for s, hit in alarms.items() if hit)


def select(report):
    """The frozen rule of configs/stage4_candidates.json."""
    able = [n for n in report if report[n]["threshold_attainable"]]
    if len(able) < 2:
        return able[0] if able else "A"
    a, b = able
    fa = {n: report[n]["cross_fitted_false_alarms"] for n in able}
    if abs(fa[a] - fa[b]) > 1:
        return min(able, key=fa.get)
    return b if report[b]["oof_latency_mean"] < report[a]["oof_latency_mean"] else a


def main():
    scans = stage2.scan_table("fit")
    cache = {s["id"]: stage2.cached(s["id"]) for s in scans}
    fold_of = C.folds(scans)
    stage3 = json.loads((ROOT / "reports/stage3_training.json").read_text())
    assert fold_of == stage3["standard"]["fold_of"], "folds differ from Stage 3"

    started = time.perf_counter()
    raw = {k: B.raw_blocks(*v) for k, v in cache.items()}
    spreads = {s["id"]: F.scan_spread(cache[s["id"]][0], s) for s in scans}
    report = {"block_extraction_seconds": time.perf_counter() - started}
    result, configs = {}, {}
    for name, candidate in C.SPEC["candidates"].items():
        started = time.perf_counter()
        full = F.fit(scans, raw, spreads, candidate, C.SPEC["fixed"])
        seconds = time.perf_counter() - started
        C.dump(ROOT / f"models/stage4_{name}.json", full)
        models = []
        for k in range(C.N_FOLDS):
            train = [s for s in scans if fold_of[s["id"]] != k]
            models.append(F.fit(train, raw, spreads, candidate, C.SPEC["fixed"]))
            C.dump(C.fold_path(name, k), models[k])
        peaks, records = {}, []
        for s in scans:
            p, q = B.run_cached(models[fold_of[s["id"]]], s["pitch"], *cache[s["id"]])
            C.save(C.RUNS / name / "oof", s["id"], p, q)
            peaks[s["id"]] = float(p.max())
            records.append((p, q[-1]))
            C.save(C.RUNS / name / "fit", s["id"], *B.run_cached(full, s["pitch"], *cache[s["id"]]))
        tau = C.threshold(scans, peaks)
        score = metrics.score_scans(C.scorable(scans, records), tau)
        crossed = cross_fitted(scans, peaks, fold_of)
        result[name] = {
            "tau_oof": tau, "threshold_attainable": bool(tau <= 1.0),
            "cross_fitted_false_alarms": len(crossed), "cross_fitted_false_alarm_scans": crossed,
            "oof_latency_mean": score["latency_lines"]["mean"],
            "oof_outcomes": score["trigger_outcomes_degraded"], "oof_macro_f1": score["macro_f1"],
            "clean_oof_peaks": sorted((peaks[s["id"]] for s in scans if not s["class"]), reverse=True),
            "beta_full": full["beta"], "beta_folds": [m["beta"] for m in models],
            "fit_seconds_one_core": seconds}
        configs[name] = dict(full, name=name, description=candidate["description"], tau=tau,
                             tau_source="official rule on out-of-fold clean peaks (provisional)")
        C.dump(ROOT / f"configs/stage4_{name}.json", configs[name])
        print(name, json.dumps(result[name], indent=1))
    selected = select(result)
    report.update(selected=selected, selection_rule=C.SPEC["selection_rule"], candidates=result)
    C.dump(ROOT / "reports/stage4_fit.json", report)
    C.dump(B.SELECTED_PATH, dict(configs[selected], selection={
        "rule": C.SPEC["selection_rule"], "selected": selected}))
    print("selected:", selected)


if __name__ == "__main__":
    main()
