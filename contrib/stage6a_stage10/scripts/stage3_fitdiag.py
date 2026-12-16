"""Fitting-data diagnostics of configuration A, used to define configuration B.

Only fitting scans are read. Writes reports/stage3_fitdiag.json.

Decision rule, written before the first run:
  B = A followed by a 32-row trailing mean of the probabilities, if alarms on
      clean scans are short spikes: the median over the 20 out-of-fold clean
      scans of (peak of trailing mean / raw peak) is below 0.7;
  B = A with stronger regularisation otherwise.
"""

import numpy as np

import stage3_common as C
from spm import ROOT, supervised as S
from evaluation import metrics

PERSISTENCE = 32


def peaks(raw, scans, persistence):
    return {s["id"]: float(S.outputs_from_raw(raw[s["id"]], persistence)[0].max()) for s in scans}


def main():
    scans = C.fit_scans()
    result = C.cross_validate(C.STANDARD, scans)
    clean = [s for s in scans if s["class"] == 0]
    out = {"numpy_vs_sklearn_max_abs_difference": result["numpy_vs_sklearn"],
           "fold_sizes": np.bincount(list(result["fold_of"].values())).tolist()}

    curve = {}
    for name, staged in (("in_sample", result["in_staged"]), ("out_of_fold", result["oof_staged"])):
        curve[name] = [C.weighted_log_loss(scans, {k: v[i] for k, v in staged.items()})
                       for i in range(C.STANDARD["max_iter"] // 10)]
    out["weighted_log_loss_every_10_iterations"] = curve

    for name in ("in_sample", "oof"):
        raw = result[name]
        top, smooth = peaks(raw, scans, 1), peaks(raw, scans, PERSISTENCE)
        ratio = [smooth[s["id"]] / top[s["id"]] for s in clean]
        clean_top = sorted((top[s["id"]] for s in clean), reverse=True)
        clean_smooth = sorted((smooth[s["id"]] for s in clean), reverse=True)
        out[name] = {"clean_peak_top5": clean_top[:5], "clean_peak_median": float(np.median(clean_top)),
                     "clean_peak_top5_trailing32": clean_smooth[:5],
                     "median_ratio_trailing32_to_raw": float(np.median(ratio))}
        for label, p in (("raw", top), ("trailing32", smooth)):
            tau = metrics.calibrate_threshold([p[s["id"]] for s in clean], 0.05)
            length = 1 if label == "raw" else PERSISTENCE
            records = [dict(zip(("p_deg", "final"), (lambda o: (o[0], o[1][-1]))(
                S.outputs_from_raw(raw[s["id"]], length)))) for s in scans]
            report = metrics.score_scans(
                [{"scan_id": s["id"], "degradation_class": s["class"], "onset_line": s["onset"],
                  "n_lines": 1024, "p_deg": r["p_deg"], "final_class_probs": r["final"]}
                 for s, r in zip(scans, records)], tau)
            out[name][f"{label}_at_its_threshold"] = {
                "tau": tau, "latency_mean": report["latency_lines"]["mean"],
                "outcomes": report["trigger_outcomes_degraded"], "macro_f1": report["macro_f1"]}

    spiky = out["oof"]["median_ratio_trailing32_to_raw"] < 0.7
    out["rule_selects"] = "persistence" if spiky else "regularisation"
    C.dump(ROOT / "reports/stage3_fitdiag.json", out)
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
