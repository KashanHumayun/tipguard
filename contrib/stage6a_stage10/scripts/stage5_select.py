"""Matched out-of-fold comparison on the 100 fitting scans and the frozen
selection rule of configs/stage5_candidates.json. Reads no development scan.

Every method's threshold comes from the same official rule on its own OOF peaks of
the 20 fitting-clean scans (the baseline's on its externally fitted predictions).
Writes reports/stage5_oof.json and reports/stage5_selection.json.
"""

import json

import numpy as np

import stage5_common as C
from spm import ROOT
import stage2_evaluate as E
from stage4_evaluate import group_bootstrap
import stage4_common as G
from evaluation import metrics

METHODS = {  # name: (label, folder of fitting-scan predictions, kind)
    "null": ("NullDetector", None, "none"),
    "baseline": ("Official baseline (external fit, all 150 training scans)", "runs/pred_train", "external"),
    "cusum_oof": ("CUSUM, refitted out of fold", "runs/stage5/cusum/oof", "oof"),
    "gbdt_A": ("GBDT A", "runs/stage3/standard/oof", "oof"),
    "gbdt_B": ("GBDT B", "runs/stage3/regularised/oof", "oof"),
    "bayes_B": ("Bayes B", "runs/stage4/B/oof", "oof"),
    "changeonly": ("Change-only GBDT (A)", "runs/stage5/changeonly/oof", "oof"),
    "local": ("Local multiscale (B)", "runs/stage5/local/oof", "oof"),
}
CANDIDATES = ("changeonly", "local")
POINTS = (0, 1, 2)


def predictions(name, scans):
    folder = METHODS[name][1]
    return E.predictions("null", "fit", scans) if folder is None else C.load(ROOT / folder, scans)


def at_k(scans, preds, k):
    """Threshold letting exactly k of the clean scans alarm (k = 1: official 5 % rule)."""
    peaks = sorted((float(p.max()) for s, (p, _) in zip(scans, preds) if not s["class"]), reverse=True)
    tau = float(np.nextafter(peaks[k], np.inf))
    if k == 1:
        assert tau == metrics.calibrate_threshold(peaks, 0.05)
    r = E.evaluate(scans, preds, tau)
    o = r["trigger_outcomes_degraded"]
    return {"tau": tau, "attainable": tau <= 1.0, "false_alarms": r["false_alarms"],
            "latency_mean": r["latency_lines"]["mean"], "latency_median": r["latency_lines"]["median"],
            "valid": o["valid"], "premature": o["premature"], "missed": o["missed"],
            "macro_f1": r["macro_f1"]}


def select(points, paired):
    rule = C.SPEC["selection"]
    existing = rule["existing_comparators"]
    best = min(existing, key=lambda m: points[m]["1"]["latency_mean"])
    verdict = {}
    for c in CANDIDATES:
        p, b = points[c], points[best]
        checks = {
            "k1_at_least_20_rows_lower": p["1"]["latency_mean"] <= b["1"]["latency_mean"] - 20,
            "k0_not_higher": p["0"]["latency_mean"] <= b["0"]["latency_mean"],
            "k2_not_higher": p["2"]["latency_mean"] <= b["2"]["latency_mean"],
            "premature_at_most_5_more": p["1"]["premature"] <= b["1"]["premature"] + 5,
        }
        meaningful = all(checks.values())
        interval = paired[f"{c}_minus_{best}"]["bootstrap_95"]
        verdict[c] = {"checks": checks, "meaningful_improvement": meaningful,
                      "strength": ("strong" if interval[1] < 0 else "tentative") if meaningful else None,
                      "k1_difference_vs_best": p["1"]["latency_mean"] - b["1"]["latency_mean"],
                      "bootstrap_95_vs_best": interval}
    passing = [c for c in CANDIDATES if verdict[c]["meaningful_improvement"]]
    streamed = min(CANDIDATES, key=lambda c: points[c]["1"]["latency_mean"])
    return {"best_existing": best, "verdict": verdict,
            "proceeds": min(passing, key=lambda c: points[c]["1"]["latency_mean"]) if passing else None,
            "streamed_candidate": streamed,
            "outcome": ("candidate proceeds" if passing else "no candidate meets the rule; existing models retained")}


def main():
    scans = C.fit_scans()
    preds = {m: predictions(m, scans) for m in METHODS}
    points = {m: {str(k): at_k(scans, preds[m], k) for k in POINTS} for m in METHODS if m != "null"}
    curves = {m: {str(k): at_k(scans, preds[m], k) for k in range(6)} for m in METHODS if m != "null"}
    taus = {m: points[m]["1"]["tau"] for m in points}
    taus["null"] = 1.0
    results = {m: {"oof": E.evaluate(scans, preds[m], taus[m])} for m in METHODS}

    # earlier OOF numbers must be reproduced exactly
    stage4 = json.loads((ROOT / "reports/stage4_results.json").read_text())
    for m, old in (("gbdt_A", "gbdt_A"), ("gbdt_B", "gbdt_B"), ("bayes_B", "bayes_B")):
        for field in ("latency_lines", "macro_f1", "false_alarm_rate_clean"):
            assert results[m]["oof"][field] == stage4["results"][old]["oof"][field], (m, field)
    assert results["baseline"]["oof"]["latency_lines"] == stage4["results"]["baseline"]["fit"]["latency_lines"]

    group_of = G.groups()
    paired = {}
    for c in CANDIDATES:
        for m in METHODS:
            if m != c:
                paired[f"{c}_minus_{m}"] = group_bootstrap(results, "oof", c, "oof", m, group_of)
    selection = select(points, paired)
    C.dump(ROOT / "reports/stage5_selection.json",
           {"rule": C.SPEC["selection"], "operating_points": {m: points[m] for m in (*C.SPEC["selection"]["existing_comparators"], *CANDIDATES)},
            **selection})
    C.dump(ROOT / "reports/stage5_oof.json",
           {"labels": {m: v[0] for m, v in METHODS.items()}, "kind": {m: v[2] for m, v in METHODS.items()},
            "tau": taus, "operating_points": points, "operating_curves": curves,
            "paired_latency_oof": paired, "results": results})

    print("| Method | k | tau | FA | latency mean | median | valid/prem/missed | macro-F1 |")
    for m in points:
        for k in POINTS:
            r = points[m][str(k)]
            print(f"| {m} | {k} | {r['tau']:.4g} | {r['false_alarms']} | {r['latency_mean']:.1f} | "
                  f"{r['latency_median']:.0f} | {r['valid']}/{r['premature']}/{r['missed']} | {r['macro_f1']:.3f} |")
    for key, v in paired.items():
        print(key, round(v["mean_difference"], 1), [round(x, 1) for x in v["bootstrap_95"]])
    print(json.dumps(selection, indent=1))


if __name__ == "__main__":
    main()
