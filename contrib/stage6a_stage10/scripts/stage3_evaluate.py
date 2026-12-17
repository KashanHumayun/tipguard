"""Development evaluation and configuration selection of Stage 3.

Compares the NullDetector, the official baseline (Stage 0 predictions), the
Stage 2 CUSUM detector (Stage 2 predictions) and the supervised candidates.
The calibration split and the official validation set are never read.

Writes runs/stage3/<name>/dev/, configs/supervised.json (selected),
reports/stage3_results.json and reports/stage3_comparison.md.
"""

import json

import numpy as np

import stage3_common as C
from spm import ROOT, stage2, supervised as S
import stage2_evaluate as E
from evaluation import metrics

CLASSES = E.CLASSES


def load(folder, scans):
    out = []
    for s in scans:
        with np.load(folder / f"{s['id']}.npz") as z:
            out.append((z["p_deg"], z["class_probs"][-1]))
    return out


def scorable(scans, preds):
    return [{"scan_id": s["id"], "degradation_class": s["class"], "onset_line": s["onset"],
             "n_lines": len(p), "p_deg": p, "final_class_probs": final}
            for s, (p, final) in zip(scans, preds)]


def at_matched_false_alarms(scans, preds, allowed):
    """Diagnostic only: threshold set on these very scans' clean peaks."""
    peaks = sorted((float(p.max()) for s, (p, _) in zip(scans, preds) if not s["class"]), reverse=True)
    tau = float(np.nextafter(peaks[allowed], np.inf))
    r = metrics.score_scans(scorable(scans, preds), tau)
    return {"tau": tau, "latency_mean": r["latency_lines"]["mean"],
            "outcomes": r["trigger_outcomes_degraded"], "macro_f1": r["macro_f1"]}


def bootstrap_f1(results, split, a, b, draws=4000):
    """Scan-level bootstrap of macro-F1(a) - macro-F1(b)."""
    rows = {m: results[m][split]["per_scan"] for m in (a, b)}
    truth = np.array([r["degradation_class"] for r in rows[a]])
    guess = {m: np.array([r["predicted_class"] for r in rows[m]]) for m in rows}
    rng = np.random.default_rng(S.SEED)
    diff = [metrics.macro_f1(truth[i], guess[a][i]) - metrics.macro_f1(truth[i], guess[b][i])
            for i in rng.integers(0, truth.size, (draws, truth.size))]
    return {"difference": metrics.macro_f1(truth, guess[a]) - metrics.macro_f1(truth, guess[b]),
            "bootstrap_95": [float(v) for v in np.percentile(diff, (2.5, 97.5))]}


def select(rule_inputs):
    """rule_inputs: {name: (dev false alarms, dev mean latency)}, standard first."""
    eligible = [n for n, (fa, _) in rule_inputs.items() if fa <= 1]
    if eligible:
        return min(eligible, key=lambda n: rule_inputs[n][1])
    return min(rule_inputs, key=lambda n: rule_inputs[n])


def tables(results, taus, names, label):
    lines = []
    for split in ("fit", "dev", "oof"):
        methods = [m for m in names if split in results[m]]
        lines += [f"## {split}", "",
                  "| Method | tau | FA / clean | Latency mean | median | valid / premature / missed | macro-F1 |",
                  "|---|---|---|---|---|---|---|"]
        for m in methods:
            r, o = results[m][split], results[m][split]["trigger_outcomes_degraded"]
            lines.append(f"| {label[m]} | {taus[m]:.4g} | {r['false_alarms']}/{r['n_clean']} | "
                         f"{r['latency_lines']['mean']:.1f} | {r['latency_lines']['median']:.1f} | "
                         f"{o['valid']} / {o['premature']} / {o['missed']} | {r['macro_f1']:.3f} |")
        lines += ["", "Per class: latency mean / median (valid/premature/missed), F1", "",
                  "| Method | " + " | ".join(CLASSES[1:]) + " | F1 " + " / ".join(CLASSES) + " |",
                  "|---|---|---|---|---|---|"]
        for m in methods:
            r = results[m][split]
            cells = []
            for c in "1234":
                o, q = r["outcomes_by_class"][c], r["latency_lines_by_class"][c]
                cells.append(f"{q['mean']:.0f} / {q['median']:.0f} ({o['valid']}/{o['premature']}/{o['missed']})")
            lines.append(f"| {label[m]} | " + " | ".join(cells) + " | "
                         + " / ".join(f"{v:.2f}" for v in r["f1_by_class"]) + " |")
        lines += ["", "Per pixel pitch", "",
                  "| Method | pitch | FA / clean | Latency mean | median | valid / premature / missed | macro-F1 |",
                  "|---|---|---|---|---|---|---|"]
        for m in methods:
            for pitch in ("1nm", "5nm"):
                r = results[m][split][f"pitch_{pitch}"]
                o = r["trigger_outcomes_degraded"]
                lines.append(f"| {label[m]} | {pitch} | {r['false_alarms']}/{r['n_clean']} | "
                             f"{r['latency_lines']['mean']:.1f} | {r['latency_lines']['median']:.1f} | "
                             f"{o['valid']} / {o['premature']} / {o['missed']} | {r['macro_f1']:.3f} |")
        lines += ["", "Confusion matrices (rows true, columns predicted; order "
                  + ", ".join(CLASSES) + ")", ""]
        for m in methods:
            lines.append(f"- {label[m]}: `{results[m][split]['confusion_true_by_predicted']}`")
        lines.append("")
    return "\n".join(lines)


def main():
    spec = json.loads((ROOT / "configs/stage3_candidates.json").read_text())
    candidates = list(spec["candidates"])
    configs = {n: S.load_config(ROOT / f"configs/stage3_{n}.json") for n in candidates}
    previous = json.loads((ROOT / "reports/stage2_results.json").read_text())
    scans = {split: stage2.scan_table(split) for split in stage2.ALLOWED}

    for name in candidates:  # dev predictions of the frozen candidates
        model = S.TreeModel.load(ROOT / configs[name]["model_file"])
        folder = C.RUNS / name / "dev"
        folder.mkdir(parents=True, exist_ok=True)
        for s in scans["dev"]:
            p, probs = S.run_cached(model, stage2.cached(s["id"])[1], configs[name]["persistence_rows"])
            np.savez_compressed(folder / f"{s['id']}.npz", p_deg=p, class_probs=probs)

    preds, taus, results = {}, {}, {}
    for m, key in (("null", "null"), ("baseline", "baseline"), ("cusum", "cusum")):
        preds[m] = {split: E.predictions(key, split, scans[split]) if key == "null"
                    else load(ROOT / "runs/pred_train" if key == "baseline"
                              else ROOT / f"runs/stage2/cusum/{split}", scans[split])
                    for split in stage2.ALLOWED}
        taus[m] = previous["tau"][key]
    for name in candidates:
        preds[name] = {split: load(C.RUNS / name / split, scans[split]) for split in stage2.ALLOWED}
        taus[name] = configs[name]["tau"]
        # supplementary operating point: threshold and predictions out of fold
        oof = f"{name}_oof_tau"
        preds[oof] = {"dev": preds[name]["dev"], "oof": load(C.RUNS / name / "oof", scans["fit"])}
        taus[oof] = configs[name]["tau_oof"]

    for m in preds:
        results[m] = {split: E.evaluate(scans["fit" if split == "oof" else split], preds[m][split], taus[m])
                      for split in preds[m]}
    # the Stage 2 numbers must be reproduced exactly
    for m in ("null", "baseline", "cusum"):
        for split in stage2.ALLOWED:
            assert results[m][split]["latency_lines"] == previous["results"][m][split]["latency_lines"]

    rule_inputs = {n: (results[n]["dev"]["false_alarms"], results[n]["dev"]["latency_lines"]["mean"])
                   for n in candidates}
    selected = select(rule_inputs)
    config = dict(configs[selected], selection={
        "rule": spec["selection_rule"], "selected": selected,
        "dev_false_alarms_and_latency": rule_inputs})
    C.dump(S.SELECTED_PATH, config)

    paired = {split: {f"{n}_minus_{m}": E.paired(results, split, n, m)
                      for n in candidates for m in ("cusum", "baseline")}
              for split in stage2.ALLOWED}
    f1_paired = {f"{n}_minus_{m}": bootstrap_f1(results, "dev", n, m)
                 for n in candidates for m in ("cusum", "baseline")}
    matched = {m: {str(k): at_matched_false_alarms(scans["dev"], preds[m]["dev"], k) for k in (0, 1)}
               for m in ("cusum", "baseline", *candidates)}

    label = {"null": "NullDetector", "baseline": "Official baseline", "cusum": "CUSUM (Stage 2)"}
    for n in candidates:
        label[n] = f"GBDT {n}"
        label[f"{n}_oof_tau"] = f"GBDT {n}, out-of-fold tau"
    order = ["null", "baseline", "cusum", *candidates, *[f"{n}_oof_tau" for n in candidates]]
    C.dump(ROOT / "reports/stage3_results.json",
           {"selected": selected, "selection_rule": spec["selection_rule"], "tau": taus,
            "paired_latency": paired, "paired_macro_f1_dev": f1_paired,
            "dev_at_matched_false_alarms_diagnostic": matched, "results": results})
    text = tables(results, taus, order, label)
    (ROOT / "reports/stage3_comparison.md").write_text(
        "# Stage 3 comparison\n\n`tau` of CUSUM, baseline, NullDetector and the GBDT rows is the "
        "official rule on the 20 fit-clean scans (in-sample for the GBDT). 'out-of-fold tau' rows "
        "are supplementary. `oof` = fitting scans predicted by models that did not see them.\n\n" + text)
    print(text)
    print("selected:", selected, rule_inputs)
    print(json.dumps({"paired_latency": paired["dev"], "paired_macro_f1_dev": f1_paired,
                      "matched": {m: {k: (round(v["latency_mean"], 1), v["outcomes"]["valid"])
                                      for k, v in r.items()} for m, r in matched.items()}}))


if __name__ == "__main__":
    main()
