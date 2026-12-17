"""Development evaluation of the Bayesian candidate that stage4_fit.py selected,
next to the stored predictions of all earlier methods.

Selection is already final (out-of-fold fitting evidence). The other candidate is
scored on dev only as a supplementary row. No earlier model is refitted; the
calibration split and the official validation set are never read.

Writes runs/stage4/<name>/dev/, reports/stage4_results.json and
reports/stage4_comparison.md.
"""

import json

import numpy as np

import stage4_common as C
from spm import ROOT, bayes as B, stage2, supervised as S
import stage2_evaluate as E
import stage3_evaluate as V
from evaluation import metrics

DRAWS = 20000


def group_bootstrap(results, split_a, a, split_b, b, group_of):
    """Penalised latency of a minus b on the same damaged scans; whole source
    groups are resampled."""
    pick = lambda m, split: {r["scan_id"]: r["latency_lines"] for r in results[m][split]["per_scan"]
                             if r["degradation_class"]}
    x, y = pick(a, split_a), pick(b, split_b)
    assert list(x) == list(y)
    blocks = {}
    for s in x:
        blocks.setdefault(group_of[s], []).append(x[s] - y[s])
    total = np.array([sum(v) for v in blocks.values()], dtype=float)
    size = np.array([len(v) for v in blocks.values()])
    draw = np.random.default_rng(S.SEED).integers(0, len(size), (DRAWS, len(size)))
    means = total[draw].sum(axis=1) / size[draw].sum(axis=1)
    diff = np.array([x[s] - y[s] for s in x], dtype=float)
    return {"n_scans": len(x), "n_groups": len(size), "mean_difference": float(diff.mean()),
            "bootstrap_95": [float(v) for v in np.percentile(means, (2.5, 97.5))],
            "faster": int((diff < 0).sum()), "equal": int((diff == 0).sum()),
            "slower": int((diff > 0).sum())}


def operating_curve(scans, preds, allowed=range(0, 6)):
    """Diagnostic: scores when the threshold lets exactly `k` of these clean scans alarm."""
    peaks = sorted((float(p.max()) for s, (p, _) in zip(scans, preds) if not s["class"]), reverse=True)
    out = {}
    for k in allowed:
        if k >= len(peaks):
            break
        tau = float(np.nextafter(peaks[k], np.inf))
        r = metrics.score_scans(C.scorable(scans, preds), tau)
        out[str(k)] = {"tau": tau, "clean_alarms": int(round(r["false_alarm_rate_clean"] * len(peaks))),
                       "latency_mean": r["latency_lines"]["mean"],
                       "outcomes": r["trigger_outcomes_degraded"]}
    return out


def main():
    selected = json.loads((ROOT / "reports/stage4_fit.json").read_text())["selected"]
    other = next(n for n in C.CANDIDATES if n != selected)
    configs = {n: B.load_params(ROOT / f"configs/stage4_{n}.json") for n in C.CANDIDATES}
    previous = json.loads((ROOT / "reports/stage3_results.json").read_text())
    scans = {split: stage2.scan_table(split) for split in stage2.ALLOWED}

    for name in C.CANDIDATES:
        for s in scans["dev"]:
            C.save(C.RUNS / name / "dev", s["id"],
                   *B.run_cached(configs[name], s["pitch"], *stage2.cached(s["id"])))

    # method: (label, tau, {split: predictions}); split "oof" = fitting scans out of fold
    bayes = lambda n: {"oof": C.load(C.RUNS / n / "oof", scans["fit"]),
                       "fit": C.load(C.RUNS / n / "fit", scans["fit"]),
                       "dev": C.load(C.RUNS / n / "dev", scans["dev"])}
    trees = lambda n: {"oof": C.load(ROOT / f"runs/stage3/{n}/oof", scans["fit"]),
                       "dev": C.load(ROOT / f"runs/stage3/{n}/dev", scans["dev"])}
    stored = lambda folder: {sp: C.load(ROOT / folder.format(sp), scans[sp]) for sp in stage2.ALLOWED}
    old = previous["tau"]
    methods = {
        "null": ("NullDetector", old["null"],
                 {sp: E.predictions("null", sp, scans[sp]) for sp in stage2.ALLOWED}),
        "baseline": ("Official baseline", old["baseline"], stored("runs/pred_train")),
        "cusum": ("CUSUM", old["cusum"], stored("runs/stage2/cusum/{}")),
        "gbdt_B": ("GBDT B, OOF tau", old["regularised_oof_tau"], trees("regularised")),
        "gbdt_A": ("GBDT A, OOF tau (suppl.)", old["standard_oof_tau"], trees("standard")),
        "gbdt_B_stage3_tau": ("GBDT B, in-sample tau (Stage 3)", old["regularised"],
                              {"dev": C.load(ROOT / "runs/stage3/regularised/dev", scans["dev"])}),
        f"bayes_{selected}": (f"Bayes {selected} (selected), OOF tau", configs[selected]["tau"], bayes(selected)),
        f"bayes_{other}": (f"Bayes {other} (suppl.), OOF tau", configs[other]["tau"], bayes(other)),
    }
    table = {"fit": scans["fit"], "oof": scans["fit"], "dev": scans["dev"]}
    label = {m: v[0] for m, v in methods.items()}
    taus = {m: v[1] for m, v in methods.items()}
    results = {m: {sp: E.evaluate(table[sp], p, taus[m]) for sp, p in v[2].items()}
               for m, v in methods.items()}
    # earlier stages must be reproduced exactly
    for m, key, splits in (("null", "null", ("fit", "dev")), ("baseline", "baseline", ("fit", "dev")),
                           ("cusum", "cusum", ("fit", "dev")), ("gbdt_B", "regularised_oof_tau", ("oof", "dev")),
                           ("gbdt_A", "standard_oof_tau", ("oof", "dev")),
                           ("gbdt_B_stage3_tau", "regularised", ("dev",))):
        for sp in splits:
            for field in ("latency_lines", "macro_f1", "false_alarm_rate_clean"):
                assert results[m][sp][field] == previous["results"][key][sp][field], (m, sp, field)

    mine, group_of = f"bayes_{selected}", C.groups()
    paired = {}
    for m in ("null", "baseline", "cusum", "gbdt_B", "gbdt_A"):
        reference = "oof" if "oof" in results[m] else "fit"
        paired[m] = {"fitting": group_bootstrap(results, "oof", mine, reference, m, group_of),
                     "dev": group_bootstrap(results, "dev", mine, "dev", m, group_of)}
    for m in ("cusum", "baseline", "gbdt_B"):
        merged = {"a": {"dev": results[mine]["dev"]}, "b": {"dev": results[m]["dev"]}}
        paired[m]["dev_macro_f1"] = V.bootstrap_f1(merged, "dev", "a", "b")
    curves = {m: {sp: operating_curve(table[sp], methods[m][2][sp])
                  for sp in ("fit" if "oof" not in results[m] else "oof", "dev")}
              for m in ("baseline", "cusum", "gbdt_B", "gbdt_A", mine)}

    C.dump(ROOT / "reports/stage4_results.json",
           {"selected": selected, "tau": taus, "labels": label, "paired_latency_selected_minus": paired,
            "operating_curves_diagnostic": curves, "results": results})
    text = V.tables(results, taus, list(methods), label)
    (ROOT / "reports/stage4_comparison.md").write_text(
        "# Stage 4 comparison\n\nThreshold protocols differ. CUSUM, baseline, NullDetector: official rule "
        "on the 20 fit-clean scans, whose data also set their constants. GBDT and Bayes 'OOF tau': same "
        "rule on out-of-fold predictions of those scans. `fit` = in-sample, `oof` = out of fold, "
        "`dev` = full model on development scans.\n\n" + text)
    print(text)
    print(json.dumps(paired, indent=1))
    for m, c in curves.items():
        for sp, v in c.items():
            print(m, sp, {k: (round(x["latency_mean"]), x["outcomes"]["valid"], x["outcomes"]["premature"])
                          for k, x in v.items()})


if __name__ == "__main__":
    main()
