"""Evaluation of the frozen Stage 5B policy (configs/stage5b_policy.json, written by
stage5b_bo.py). OOF numbers are policy-development results (the policy was selected
on them). Dev is evaluated once here, after freezing; nothing is changed afterwards.

Writes runs/stage5b/policy/{oof,fit,dev}/, reports/stage5b_results.json and
reports/stage5b_comparison.md.
"""

import json

import numpy as np

import stage5_common as C
import stage5b_common as B
import stage2_evaluate as E
import stage3_evaluate as V
from stage4_evaluate import group_bootstrap, operating_curve
import stage4_common as G
from stage5_diagnostics import rank_correlation, separation
from spm import ROOT, fusion as F
from evaluation import metrics

LABEL = {"null": "NullDetector", "baseline": "Official baseline (external fit, all 150 training scans)",
         "cusum_oof": "CUSUM (OOF refits; dev: full Stage 2 model)", "gbdt_A": "GBDT A",
         "changeonly": "Change-only GBDT", "bayes_B": "Bayes B", "policy": "BO fusion policy (5B)"}
OOF = {"baseline": "runs/pred_train", "cusum_oof": "runs/stage5/cusum/oof", "gbdt_A": "runs/stage3/standard/oof",
       "changeonly": "runs/stage5/changeonly/oof", "bayes_B": "runs/stage4/B/oof", "policy": "runs/stage5b/policy/oof"}
DEV = {"baseline": "runs/pred_train", "cusum_oof": "runs/stage2/cusum/dev", "gbdt_A": "runs/stage3/standard/dev",
       "changeonly": "runs/stage5/changeonly/dev", "bayes_B": "runs/stage4/B/dev", "policy": "runs/stage5b/policy/dev"}
ANCHOR_KEY = {"gbdt_A": "gbdt_A", "changeonly": "changeonly", "cusum": "cusum_oof"}


def save_policy_predictions(config):
    banks = {}
    for split in ("oof", "fit", "dev"):
        bank = B.Bank(split)
        preds = bank.reference(config)
        for s, (p, q) in zip(bank.scans, preds):
            C.save(B.RUNS / "policy" / split, s["id"], p, q)
        fast = bank.outputs(config)
        assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1][-1], b[1]) for a, b in zip(preds, fast))
        banks[split] = bank
    return banks


def nested_check(bank, bo, k):
    """Selection-optimism check (no new policy is evaluated beyond the 32 of the BO run).
    For each grouped fold f: threshold = k-th highest clean peak of the other four folds
    (16 clean scans); the policy among the 32 with the lowest latency on the other four
    folds' degraded scans is chosen and applied, with that threshold, to fold f. Fixed
    anchors and the frozen policy are transferred the same way. The BO itself saw all
    folds, so this still flatters the selection slightly."""
    fold_of = C.fold_of()
    scans = bank.scans
    fold = np.array([fold_of[s["id"]] for s in scans])
    outs = [bank.outputs(B.policy(e["w_A"], e["w_C"], e["half_life"])) for e in bo["history"]]

    def threshold_and_latency(i, train):
        sc = [scans[j] for j in train]
        pr = [outs[i][j] for j in train]
        peaks = sorted((float(p.max()) for s, (p, _) in zip(sc, pr) if not s["class"]), reverse=True)
        tau = float(np.nextafter(peaks[k], np.inf))
        return tau, metrics.score_scans(C.scorable(sc, pr), tau)["latency_lines"]["mean"]

    named = {"bo_selection": None, "frozen_policy": bo["selected_index"], "changeonly": 1, "gbdt_A": 0, "cusum": 2}
    collected = {n: {"latencies": [], "false_alarms": 0, "chosen": []} for n in named}
    for f in range(C.N_FOLDS):
        train = np.flatnonzero(fold != f)
        test = np.flatnonzero(fold == f)
        fitted = [threshold_and_latency(i, train) for i in range(len(outs))]
        best = min(range(len(outs)), key=lambda i: (fitted[i][1], i))
        for n, i in named.items():
            i = best if i is None else i
            tau = fitted[i][0]
            rows = metrics.score_scans(C.scorable([scans[j] for j in test], [outs[i][j] for j in test]), tau)["per_scan"]
            collected[n]["latencies"] += [r["latency_lines"] for r in rows if r["degradation_class"]]
            collected[n]["false_alarms"] += sum(r["predicted_onset"] >= 0 for r in rows if not r["degradation_class"])
            collected[n]["chosen"].append(i)
    return {n: {"latency_mean": float(np.mean(v["latencies"])), "false_alarms_of_20": int(v["false_alarms"]),
                "policy_index_per_fold": v["chosen"]} for n, v in collected.items()}


def diagnostics(bank, config, results, bo):
    scans = bank.scans
    w, h = config["weights"], config["half_life"]
    out = {"label": "post-freeze diagnostics on OOF scans, outside the BO budget, not used for selection"}

    ablation = {}
    for drop in F.BASES:
        keep = {b: (0.0 if b == drop else w[b]) for b in F.BASES}
        total = sum(keep.values())
        pol = B.policy(keep["gbdt_A"] / total, keep["changeonly"] / total, h)
        ablation[f"without_{drop}"] = {"weights": pol["weights"],
                                        "points": B.operating_points(scans, bank.outputs(pol))}
    out["leave_one_detector_out"] = ablation
    out["smoothing_only"] = {b: B.operating_points(scans, bank.outputs(B.policy(
        float(b == "gbdt_A"), float(b == "changeonly"), h))) for b in F.BASES}

    rows = {m: {r["scan_id"]: r for r in results[m]["oof"]["per_scan"] if r["degradation_class"]}
            for m in ("gbdt_A", "changeonly", "cusum_oof", "policy")}
    ids = list(rows["policy"])
    oracle = [min(rows[m][s]["latency_lines"] for m in ("gbdt_A", "changeonly", "cusum_oof")) for s in ids]
    valid = {m: {s for s in ids if rows[m][s]["outcome"] == "valid"} for m in rows}
    premature = {m: {s for s in ids if rows[m][s]["outcome"] == "premature"} for m in rows}
    any_anchor = valid["gbdt_A"] | valid["changeonly"] | valid["cusum_oof"]
    out["complementarity_k1"] = {
        "per_scan_best_anchor_mean_latency": float(np.mean(oracle)),
        "valid_by": {m: len(v) for m, v in valid.items()},
        "valid_by_any_anchor": len(any_anchor),
        "valid_only_by_this_anchor": {m: len(valid[m] - set().union(*(valid[o] for o in ("gbdt_A", "changeonly", "cusum_oof") if o != m)))
                                      for m in ("gbdt_A", "changeonly", "cusum_oof")},
        "policy_valid_no_anchor_valid": sorted(valid["policy"] - any_anchor),
        "anchor_valid_policy_not": sorted(any_anchor - valid["policy"]),
        "premature_policy": sorted(premature["policy"]),
        "premature_shared_with_changeonly": len(premature["policy"] & premature["changeonly"]),
        "policy_faster_than_changeonly": sum(rows["policy"][s]["latency_lines"] < rows["changeonly"][s]["latency_lines"] for s in ids),
        "policy_slower_than_changeonly": sum(rows["policy"][s]["latency_lines"] > rows["changeonly"][s]["latency_lines"] for s in ids),
        "valid_only_latency_mean": {m: float(np.mean([rows[m][s]["latency_lines"] for s in valid[m]])) for m in rows},
    }

    clean = [s for s in scans if not s["class"]]
    index = {s["id"]: i for i, s in enumerate(scans)}
    peaks = {b: [float(np.nanmax(bank.u[index[s["id"]], F.WARMUP_ROWS:, j])) for s in clean]
             for j, b in enumerate(F.BASES)}
    policy_peak = [float(F.logit(results["policy"]["oof_preds"][index[s["id"]]][0].max())) for s in clean]
    tau_s = F.logit(config["tau"])
    out["clean_peaks"] = {
        "u_peak_by_scan": {s["id"]: {**{b: peaks[b][i] for b in F.BASES}, "policy_S": policy_peak[i]}
                           for i, s in enumerate(clean)},
        "policy_threshold_S": tau_s,
        "top2_by_method": {**{b: [clean[i]["id"] for i in np.argsort(peaks[b])[::-1][:2]] for b in F.BASES},
                           "policy": [clean[i]["id"] for i in np.argsort(policy_peak)[::-1][:2]]},
        "rank_correlation": {f"{a}_vs_{b}": rank_correlation(peaks[a], peaks[b])
                             for i, a in enumerate(F.BASES) for b in F.BASES[i + 1:]},
    }
    out["nested_selection_check"] = {
        "label": nested_check.__doc__.split("\n")[0].strip(),
        "k1_of_16": nested_check(bank, bo, 1), "k0_of_16": nested_check(bank, bo, 0)}
    objectives = [e["objective"] for e in bo["history"]]
    sobol = [e["objective"] for e in bo["history"] if e["source"] == "sobol"]
    out["bo_landscape"] = {"anchors": objectives[:3], "sobol_min_median_max": [min(sobol), float(np.median(sobol)), max(sobol)],
                           "ei_min_median_max": [min(objectives[11:]), float(np.median(objectives[11:])), max(objectives[11:])],
                           "evaluations_below_strongest_anchor": sum(o < min(objectives[:3]) for o in objectives),
                           "evaluations_within_10_rows_of_best": sum(o <= min(objectives) + 10 for o in objectives)}
    return out


def main():
    config = F.load_config()
    bo = json.loads((ROOT / "reports/stage5b_bo.json").read_text())
    stage5_oof = json.loads((ROOT / "reports/stage5_oof.json").read_text())
    stage5_res = json.loads((ROOT / "reports/stage5_results.json").read_text())
    chosen = bo["history"][bo["selected_index"]]
    assert (config["weights"]["gbdt_A"], config["weights"]["changeonly"], config["half_life"]) == \
        (chosen["w_A"], chosen["w_C"], chosen["half_life"])

    banks = save_policy_predictions(config)
    scans = {"oof": banks["oof"].scans, "dev": banks["dev"].scans}
    preds = {m: {"oof": C.load(ROOT / OOF[m], scans["oof"]), "dev": C.load(ROOT / DEV[m], scans["dev"])} for m in OOF}
    preds["null"] = {"oof": E.predictions("null", "fit", scans["oof"]), "dev": E.predictions("null", "dev", scans["dev"])}
    taus = {m: stage5_oof["tau"][m] for m in OOF if m != "policy"}
    taus["policy"], taus["null"] = config["tau"], 1.0
    results = {m: {sp: E.evaluate(scans[sp], preds[m][sp], taus[m]) for sp in ("oof", "dev")} for m in preds}

    # the policy reproduces its BO record in the official environment; earlier numbers reproduce
    points = {m: B.operating_points(scans["oof"], preds[m]["oof"]) for m in OOF}
    for k in map(str, B.POINTS):
        for f in ("tau", "false_alarms", "latency_mean", "latency_median", "valid", "premature", "missed", "macro_f1"):
            assert points["policy"][k][f] == chosen["points"][k][f], (k, f)
    for m in OOF:
        if m != "policy":
            assert results[m]["oof"]["latency_lines"] == stage5_oof["results"][m]["oof"]["latency_lines"], m
            assert results[m]["dev"]["latency_lines"] == stage5_res["results"][m]["dev"]["latency_lines"], m
            assert results[m]["dev"]["macro_f1"] == stage5_res["results"][m]["dev"]["macro_f1"], m

    group_of = G.groups()
    paired = {"oof": {}, "dev": {}}
    for split in paired:
        for m in ("baseline", "cusum_oof", "gbdt_A", "changeonly", "bayes_B"):
            paired[split][f"policy_minus_{m}"] = group_bootstrap(results, split, "policy", split, m, group_of)
        for m in ("changeonly", "gbdt_A"):
            merged = {"a": {split: results["policy"][split]}, "b": {split: results[m][split]}}
            paired[split][f"policy_minus_{m}"]["macro_f1"] = V.bootstrap_f1(merged, split, "a", "b")

    results["policy"]["oof_preds"] = preds["policy"]["oof"]
    diag = diagnostics(banks["oof"], config, results, bo)
    del results["policy"]["oof_preds"]
    folders_oof = {m: OOF[m] for m in ("gbdt_A", "changeonly", "cusum_oof", "policy")}
    folders_dev = {m: DEV[m] for m in ("gbdt_A", "changeonly", "cusum_oof", "policy")}
    diag["separation_oof"] = separation(scans["oof"], folders_oof)
    diag["separation_dev"] = separation(scans["dev"], folders_dev)

    fallback = bo["strongest_individual"]
    fb = ANCHOR_KEY[fallback]
    dev_higher = results["policy"]["dev"]["latency_lines"]["mean"] > results[fb]["dev"]["latency_lines"]["mean"]
    decision = {"adopted_by_frozen_rule": bo["adopted"], "checks": bo["adoption_checks"], "fallback": fallback,
                "dev_policy_latency_higher_than_fallback": dev_higher,
                "status": ("not adopted; fallback retained" if not bo["adopted"]
                           else "adopted, tentative (dev latency higher than fallback)" if dev_higher
                           else "adopted (dev consistent)")}
    dev_clean = {m: {s["id"]: float(p.max()) for s, (p, _) in zip(scans["dev"], preds[m]["dev"]) if not s["class"]}
                 for m in OOF}
    oof_clean = {m: sorted((float(p.max()) for s, (p, _) in zip(scans["oof"], preds[m]["oof"]) if not s["class"]),
                           reverse=True) for m in OOF}
    # Diagnostics on the frozen predictions (no parameter depends on them):
    # dev scores when exactly k of the 5 dev clean scans alarm, and where each dev
    # clean peak falls among the 20 OOF clean peaks of the same method.
    diag["dev_matched_operating_points"] = {m: operating_curve(scans["dev"], preds[m]["dev"], range(0, 2)) for m in OOF}
    diag["oof_operating_curves"] = {m: {k: {f: v[f] for f in ("latency_mean", "valid", "premature", "missed")}
                                        for k, v in B.operating_points(scans["oof"], preds[m]["oof"], range(6)).items()}
                                    for m in OOF}
    diag["dev_clean_peak_rank_among_oof_clean"] = {
        m: {s: int(sum(v > x for x in oof_clean[m])) for s, v in dev_clean[m].items()} for m in OOF}
    dev_bank = banks["dev"]
    diag["dev_clean_u_peaks"] = {s["id"]: {b: float(np.nanmax(dev_bank.u[i, F.WARMUP_ROWS:, j]))
                                           for j, b in enumerate(F.BASES)}
                                 for i, s in enumerate(dev_bank.scans) if not s["class"]}

    B.dump(ROOT / "reports/stage5b_results.json", {
        "label": "oof = policy development (selected on these scans; optimistic for the policy); dev = 25 scans examined in earlier stages, evaluated once after freezing",
        "policy": {k: config[k] for k in ("weights", "half_life", "tau", "centers")},
        "decision": decision, "tau": taus, "labels": LABEL, "operating_points_oof": points,
        "paired_latency": paired, "diagnostics": diag, "dev_clean_peaks": dev_clean, "results": results})
    order = ["null", "baseline", "cusum_oof", "gbdt_A", "changeonly", "bayes_B", "policy"]
    text = V.tables(results, taus, order, LABEL)
    lines = ["# Stage 5B comparison", "",
             "`oof` = 100 fitting scans out of fold. For the BO policy these are **policy-development results**: its "
             "weights, half-life and threshold were selected on the same scans, so they are optimistic. Baseline: "
             "externally fitted on all 150 training scans. `dev` = full models on the 25 development scans, examined "
             "in earlier stages, evaluated once after the policy was frozen. Thresholds: official 5 % rule on each "
             "method's 20 fitting-clean OOF peaks.", "",
             "## OOF operating points (k clean scans of 20 alarm)", "",
             "| Method | k | latency mean | median | valid / premature / missed | macro-F1 |", "|---|---|---|---|---|---|"]
    for m in OOF:
        for k in map(str, B.POINTS):
            r = points[m][k]
            lines.append(f"| {LABEL[m]} | {k} | {r['latency_mean']:.1f} | {r['latency_median']:.0f} | "
                         f"{r['valid']} / {r['premature']} / {r['missed']} | {r['macro_f1']:.3f} |")
    lines += ["", text]
    (ROOT / "reports/stage5b_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for split in paired:
        for k, v in paired[split].items():
            print(split, k, round(v["mean_difference"], 1), [round(x, 1) for x in v["bootstrap_95"]],
                  v.get("macro_f1", ""))
    print(json.dumps(decision, indent=1))
    print(json.dumps({k: v for k, v in diag.items() if k not in ("clean_peaks",)}, indent=1, default=str))
    print(json.dumps(diag["clean_peaks"]["top2_by_method"]), diag["clean_peaks"]["rank_correlation"])
    print(json.dumps(dev_clean, indent=1))


if __name__ == "__main__":
    main()
