"""Development evaluation of the frozen Stage 5 candidates, after the OOF analysis
and selection (stage5_select.py) were final. Nothing is changed afterwards.

Every method uses the threshold from its OOF (or, for the baseline and the Stage 2
CUSUM row, in-sample) fitting-clean peaks; dev full-model predictions.
Writes runs/stage5/{changeonly,local}/dev/, reports/stage5_results.json and
reports/stage5_comparison.md.
"""

import json

import numpy as np

import stage5_common as C
from spm import ROOT, local as L, stage2, supervised as S
import stage2_evaluate as E
import stage3_evaluate as V
from stage4_evaluate import group_bootstrap, operating_curve
import stage4_common as G


def main():
    oof = json.loads((ROOT / "reports/stage5_oof.json").read_text())
    selection = json.loads((ROOT / "reports/stage5_selection.json").read_text())
    scans = {"fit": C.fit_scans(), "dev": stage2.scan_table("dev")}

    trees = S.TreeModel.load(ROOT / "models/stage5_changeonly.npz")
    local = L.load_params(ROOT / "configs/stage5_local.json")
    for s in scans["dev"]:
        base, matrix = stage2.cached(s["id"])
        C.save(C.RUNS / "changeonly" / "dev", s["id"], *S.run_cached(trees, matrix))
        C.save(C.RUNS / "local" / "dev", s["id"], *L.run_cached(local, s["pitch"], base))

    dev_folder = {"baseline": "runs/pred_train", "cusum_oof": "runs/stage2/cusum/dev",
                  "gbdt_A": "runs/stage3/standard/dev", "gbdt_B": "runs/stage3/regularised/dev",
                  "bayes_B": "runs/stage4/B/dev", "changeonly": "runs/stage5/changeonly/dev",
                  "local": "runs/stage5/local/dev"}
    label = dict(oof["labels"])
    label["cusum_oof"] = "CUSUM (OOF tau; dev: full Stage 2 model)"
    label["cusum_stage2"] = "CUSUM, Stage 2 in-sample tau"
    taus = dict(oof["tau"])
    stage2_results = json.loads((ROOT / "reports/stage2_results.json").read_text())
    taus["cusum_stage2"] = stage2_results["tau"]["cusum"]
    preds = {"null": {"dev": E.predictions("null", "dev", scans["dev"])}}
    for m, folder in dev_folder.items():
        preds[m] = {"dev": C.load(ROOT / folder, scans["dev"]),
                    "oof": C.load(ROOT / oof_folder, scans["fit"]) if (oof_folder := {
                        "baseline": "runs/pred_train", "cusum_oof": "runs/stage5/cusum/oof",
                        "gbdt_A": "runs/stage3/standard/oof", "gbdt_B": "runs/stage3/regularised/oof",
                        "bayes_B": "runs/stage4/B/oof", "changeonly": "runs/stage5/changeonly/oof",
                        "local": "runs/stage5/local/oof"}[m]) else None}
    preds["cusum_stage2"] = {"dev": preds["cusum_oof"]["dev"]}
    preds["changeonly"]["fit"] = C.load(C.RUNS / "changeonly" / "fit", scans["fit"])
    preds["local"]["fit"] = C.load(C.RUNS / "local" / "fit", scans["fit"])
    table = {"fit": scans["fit"], "oof": scans["fit"], "dev": scans["dev"]}
    results = {m: {sp: E.evaluate(table[sp], p, taus[m]) for sp, p in v.items()} for m, v in preds.items()}

    previous = json.loads((ROOT / "reports/stage4_results.json").read_text())["results"]
    for m, old in (("baseline", "baseline"), ("cusum_stage2", "cusum"), ("gbdt_A", "gbdt_A"),
                   ("gbdt_B", "gbdt_B"), ("bayes_B", "bayes_B"), ("null", "null")):
        for field in ("latency_lines", "macro_f1", "false_alarm_rate_clean"):
            assert results[m]["dev"][field] == previous[old]["dev"][field], (m, field)
    for m in oof["results"]:
        if "oof" in results[m]:
            assert results[m]["oof"]["latency_lines"] == oof["results"][m]["oof"]["latency_lines"]

    group_of = G.groups()
    paired = {}
    for c in ("changeonly", "local"):
        for m in ("null", "baseline", "cusum_oof", "gbdt_A", "gbdt_B", "bayes_B", "changeonly", "local"):
            if m != c:
                paired[f"{c}_minus_{m}"] = group_bootstrap(results, "dev", c, "dev", m, group_of)
        for m in ("cusum_oof", "gbdt_A"):
            merged = {"a": {"dev": results[c]["dev"]}, "b": {"dev": results[m]["dev"]}}
            paired[f"{c}_minus_{m}"]["macro_f1"] = V.bootstrap_f1(merged, "dev", "a", "b")
    curves = {m: operating_curve(scans["dev"], preds[m]["dev"], range(0, 2)) for m in dev_folder}
    clean_peaks = {m: {s["id"]: float(p.max()) for s, (p, _) in zip(scans["dev"], preds[m]["dev"])
                       if not s["class"]} for m in dev_folder}

    C.dump(ROOT / "reports/stage5_results.json",
           {"selection_outcome": selection["outcome"], "tau": taus, "labels": label,
            "paired_latency_dev": paired, "dev_operating_curves_diagnostic": curves,
            "dev_clean_peaks": clean_peaks, "results": results})
    order = ["null", "baseline", "cusum_oof", "cusum_stage2", "gbdt_A", "gbdt_B", "bayes_B", "changeonly", "local"]
    text = V.tables(results, taus, order, label)
    (ROOT / "reports/stage5_comparison.md").write_text(
        "# Stage 5 comparison\n\n`oof` = 100 fitting scans out of fold (baseline: externally fitted on all 150 "
        "training scans; CUSUM refitted in the same folds). `fit` = in-sample. `dev` = full models on the 25 "
        "development scans, which earlier stages had already examined. Thresholds: official 5 % rule on the "
        "20 fitting-clean OOF peaks, except where marked in-sample. These are exploratory operating points, "
        "not independent false-alarm rates.\n\n" + text)
    print(text)
    for k, v in paired.items():
        print(k, round(v["mean_difference"], 1), [round(x, 1) for x in v["bootstrap_95"]])
    print(json.dumps(clean_peaks, indent=1))


if __name__ == "__main__":
    main()
