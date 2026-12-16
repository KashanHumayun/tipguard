"""Fit and development comparison of the two statistical configurations, the
official baseline (predictions from Stage 0) and the NullDetector.

Every method gets its provisional threshold by the same rule: the official
calibration function on the 20 fitting-clean scans. The calibration split and
the official validation set are never read.

Writes runs/stage2/<config>/<split>/, reports/stage2_results.json,
reports/stage2_comparison.md and configs/detector.json (the selected one).
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, detector as D, stage2
from evaluation import metrics
from evaluation.reference_detectors import NullDetector

SPLITS = stage2.ALLOWED
METHODS = ("ewma", "cusum", "baseline", "null")
LABEL = {"ewma": "EWMA", "cusum": "CUSUM", "baseline": "Official baseline", "null": "NullDetector"}
CLASSES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
# Declared before the development split was evaluated.
SELECTION_RULE = ("Lower mean penalised latency on dev, unless that configuration raises more than "
                  "one additional dev clean false alarm than the other; then the other.")
BOOTSTRAP_SEED = 20261214


def predictions(method, split, scans):
    """[(p_deg, final class probabilities)] in the order of `scans`."""
    out = []
    if method in D.CONFIGS:
        params = D.load_params(ROOT / f"configs/detector_{method}.json")
        target = stage2.RUNS / method / split
        target.mkdir(parents=True, exist_ok=True)
        for s in scans:
            p, probs = D.run_cached(params, s["pitch"], *stage2.cached(s["id"]))
            np.savez_compressed(target / f"{s['id']}.npz", p_deg=p, class_probs=probs)
            out.append((p, probs[-1]))
    elif method == "baseline":
        for s in scans:  # only the fit/dev files are opened
            with np.load(ROOT / f"runs/pred_train/{s['id']}.npz") as z:
                out.append((z["p_deg"], z["class_probs"][-1]))
    else:
        null = NullDetector({})
        for s in scans:
            steps = [null.step(y, None, None) for y in range(1024)]
            out.append((np.array([p for p, _ in steps]), steps[-1][1]))
    return out


def evaluate(scans, preds, tau):
    records = [{"scan_id": s["id"], "degradation_class": s["class"], "onset_line": s["onset"],
                "n_lines": len(p), "p_deg": p, "final_class_probs": probs}
               for s, (p, probs) in zip(scans, preds)]

    def block(keep):
        chosen = [r for r, s in zip(records, scans) if keep(s)]
        report = metrics.score_scans(chosen, tau)
        rows = report.pop("per_scan")
        clean = [r for r in rows if r["degradation_class"] == 0]
        report["false_alarms"] = sum(r["predicted_onset"] >= 0 for r in clean)
        report["n_clean"] = len(clean)
        report["outcomes_by_class"] = {
            str(c): {o: sum(r["degradation_class"] == c and r.get("outcome") == o for r in rows)
                     for o in ("valid", "premature", "missed")} for c in range(1, 5)}
        valid = {str(c): [r["latency_lines"] for r in rows
                          if r["degradation_class"] == c and r.get("outcome") == "valid"]
                 for c in range(1, 5)}
        report["valid_latency_median_by_class"] = {c: float(np.median(v)) if v else None
                                                   for c, v in valid.items()}
        return report, rows

    overall, rows = block(lambda s: True)
    for pitch in (1.0, 5.0):
        overall[f"pitch_{pitch:g}nm"] = block(lambda s: s["pitch"] == pitch)[0]
    overall["per_scan"] = rows
    return overall


def paired(results, split, a, b):
    """Latency of method a minus method b on the same degraded scans."""
    pick = lambda m: np.array([r["latency_lines"] for r in results[m][split]["per_scan"]
                               if r["degradation_class"]], dtype=float)
    diff = pick(a) - pick(b)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = rng.choice(diff, (20000, diff.size)).mean(axis=1)
    return {"n": int(diff.size), "mean_difference": float(diff.mean()),
            "bootstrap_95": [float(v) for v in np.percentile(means, (2.5, 97.5))],
            "faster": int((diff < 0).sum()), "equal": int((diff == 0).sum()),
            "slower": int((diff > 0).sum())}


def table(results, taus):
    lines = []
    for split in SPLITS:
        lines += [f"## {split}", "",
                  "| Method | tau | FA / clean | Latency mean | median | valid / premature / missed | macro-F1 |",
                  "|---|---|---|---|---|---|---|"]
        for m in METHODS:
            r = results[m][split]
            o = r["trigger_outcomes_degraded"]
            lines.append(f"| {LABEL[m]} | {taus[m]:.4g} | {r['false_alarms']}/{r['n_clean']} "
                         f"({100 * r['false_alarm_rate_clean']:.0f} %) | {r['latency_lines']['mean']:.1f} | "
                         f"{r['latency_lines']['median']:.1f} | {o['valid']} / {o['premature']} / {o['missed']} | "
                         f"{r['macro_f1']:.3f} |")
        lines += ["", "Per class: mean penalised latency (valid / premature / missed)", "",
                  "| Method | " + " | ".join(CLASSES[1:]) + " |", "|---|---|---|---|---|"]
        for m in METHODS:
            r = results[m][split]
            cells = []
            for c in "1234":
                o = r["outcomes_by_class"][c]
                cells.append(f"{r['latency_lines_by_class'][c]['mean']:.0f} "
                             f"({o['valid']}/{o['premature']}/{o['missed']})")
            lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        lines += ["", "Per pixel pitch", "",
                  "| Method | pitch | FA / clean | Latency mean | median | valid / premature / missed |",
                  "|---|---|---|---|---|---|"]
        for m in METHODS:
            for pitch in ("1nm", "5nm"):
                r = results[m][split][f"pitch_{pitch}"]
                o = r["trigger_outcomes_degraded"]
                lines.append(f"| {LABEL[m]} | {pitch} | {r['false_alarms']}/{r['n_clean']} | "
                             f"{r['latency_lines']['mean']:.1f} | {r['latency_lines']['median']:.1f} | "
                             f"{o['valid']} / {o['premature']} / {o['missed']} |")
        lines.append("")
    return "\n".join(lines)


def main():
    scans = {split: stage2.scan_table(split) for split in SPLITS}
    results, taus = {}, {}
    for method in METHODS:
        preds = {split: predictions(method, split, scans[split]) for split in SPLITS}
        peaks = [float(p.max()) for s, (p, _) in zip(scans["fit"], preds["fit"]) if s["class"] == 0]
        taus[method] = metrics.calibrate_threshold(peaks, D.COMMON["target_far"])
        results[method] = {split: evaluate(scans[split], preds[split], taus[method]) for split in SPLITS}
    for name in D.CONFIGS:
        assert np.isclose(taus[name], D.load_params(ROOT / f"configs/detector_{name}.json")["tau"],
                          rtol=0, atol=1e-12)

    dev = {m: results[m]["dev"] for m in D.CONFIGS}
    best = min(dev, key=lambda m: dev[m]["latency_lines"]["mean"])
    other = next(m for m in dev if m != best)
    selected = other if dev[best]["false_alarms"] > dev[other]["false_alarms"] + 1 else best
    params = json.loads((ROOT / f"configs/detector_{selected}.json").read_text())
    params["selection"] = {"rule": SELECTION_RULE, "selected": selected,
                           "dev_mean_latency": {m: dev[m]["latency_lines"]["mean"] for m in dev},
                           "dev_false_alarms": {m: dev[m]["false_alarms"] for m in dev}}
    D.SELECTED_PATH.write_text(json.dumps(params, indent=1) + "\n")

    comparisons = {split: {f"{selected}_minus_{m}": paired(results, split, selected, m)
                           for m in ("baseline", "null", *[c for c in D.CONFIGS if c != selected])}
                   for split in SPLITS}
    out = {"selected": selected, "selection_rule": SELECTION_RULE, "tau": taus,
           "paired_latency": comparisons, "results": results}
    (ROOT / "reports/stage2_results.json").write_text(json.dumps(out, indent=1) + "\n")
    text = table(results, taus)
    (ROOT / "reports/stage2_comparison.md").write_text(
        "# Stage 2 comparison (provisional thresholds from fitting-clean scans)\n\n" + text)
    print(text)
    print("selected:", selected, "|", params["selection"])
    print(json.dumps(comparisons))


if __name__ == "__main__":
    main()
