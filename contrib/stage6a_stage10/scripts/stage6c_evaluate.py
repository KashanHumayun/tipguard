"""Stage 6C evaluation: Stage 6A against Stage 6C (augmented change-only component) at
matched empirical operating points (each detector's own tau_0 / tau_1 from its fitting-clean
OOF peaks), on OOF fitting scans, dev (once), the Stage 6B optimisation bank and the fresh
audit bank. Requires configs/stage6c_frozen.json and the recorded banks.

Writes runs/stage6c/fused/{stage6a,stage6c}/{oof,dev}/, reports/stage6c_results.json and
reports/stage6c_comparison.md.
"""

import json
import math

import numpy as np

import stage5_common as C
import stage5b_common as B
import stage6b_common as K
import stage6c_common as P
import stage2_evaluate as E
import stage3_evaluate as V
import stage4_common as G4
from stage4_evaluate import group_bootstrap
from spm import ROOT, fusion as F, stage2

NAMES = {"stage6a": "Stage 6A", "stage6c": "Stage 6C (augmented)"}
CLASSES = ("blunting", "fracture", "double tip", "debris")


def brief(r):
    o = r["trigger_outcomes_degraded"]
    return {"false_alarms": r["false_alarms"], "latency_mean": r["latency_lines"]["mean"],
            "latency_median": r["latency_lines"]["median"], "valid": o["valid"], "premature": o["premature"],
            "missed": o["missed"], "macro_f1": r["macro_f1"],
            "exact_onset": sum(x["degradation_class"] > 0 and x["predicted_onset"] == x["onset_line"] for x in r["per_scan"]),
            "per_class": {c: {"latency_mean": r["latency_lines_by_class"][c]["mean"], **r["outcomes_by_class"][c]} for c in "1234"},
            "f1_by_class": r["f1_by_class"]}


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired booleans; returns (only_a, only_b, p)."""
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * p)


def far_block(hits, scans, tau):
    k = int(hits.sum())
    return {"tau": tau, "alarms": k, "n": len(hits), "far": k / len(hits), "wilson_95": K.wilson(k, len(hits)),
            "by_family": {f: int(sum(h for h, s in zip(hits, scans) if s["family"] == f)) for f in K.FAMILIES},
            "by_pitch": {f"{p:g}nm": int(sum(h for h, s in zip(hits, scans) if s["pitch"] == p)) for p in K.PITCHES}}


def main():
    frozen = json.loads(P.FROZEN.read_text())
    cen = frozen["centers"]
    scans = {"oof": C.fit_scans(), "dev": stage2.scan_table("dev")}
    gs = {sp: K.load_g(sp, scans[sp]) for sp in scans}
    preds, full, out = {}, {}, {"frozen": {n: {k: frozen[n][k] for k in ("tau_0", "tau_1")} for n in NAMES},
                                "centers": cen, "methods": {n: {} for n in NAMES}}
    group_of = G4.groups()
    for n in NAMES:
        pol = P.policy(cen[n])
        for sp in ("oof", "dev"):
            bank = P.CenterBank(scans[sp], P.fit_dev_bases(sp, scans[sp], n == "stage6c"), cen[n])
            pr = K.extend(bank.outputs(pol), gs[sp])
            preds[(n, sp)] = pr
            target = P.RUNS / "fused" / n / sp
            target.mkdir(parents=True, exist_ok=True)
            for s, (p, final) in zip(scans[sp], pr):
                np.savez_compressed(target / f"{s['id']}.npz", p_deg=p, final_class_probs=final)
            out["methods"][n][sp] = {}
            for k in ("0", "1"):
                r = E.evaluate(scans[sp], pr, frozen[n][f"tau_{k}"])
                full[(n, sp, k)] = r
                out["methods"][n][sp][f"tau_{k}"] = brief(r)
        for bank in P.BANKS:
            sc, bases, g = P.sim_bases(bank, n == "stage6c")
            sims = K.extend(P.CenterBank(sc, bases, cen[n]).outputs(pol), g)
            peaks = np.array([p.max() for p, _ in sims])
            out["methods"][n][bank] = {f"tau_{k}": far_block(peaks >= frozen[n][f"tau_{k}"], sc, frozen[n][f"tau_{k}"]) for k in ("0", "1")}
            out["methods"][n][bank]["_peaks"] = peaks.tolist()
            out["methods"][n][bank]["_scans"] = sc
    # paired tests on the same simulated scans
    out["mcnemar"] = {}
    for bank in P.BANKS:
        for k in ("0", "1"):
            a = np.array(out["methods"]["stage6a"][bank]["_peaks"]) >= frozen["stage6a"][f"tau_{k}"]
            c = np.array(out["methods"]["stage6c"][bank]["_peaks"]) >= frozen["stage6c"][f"tau_{k}"]
            only_a, only_c, p = mcnemar(a, c)
            out["mcnemar"][f"{bank}/tau_{k}"] = {"alarm_only_stage6a": only_a, "alarm_only_stage6c": only_c, "p_exact_two_sided": p}
    # paired latency
    out["paired"] = {}
    for sp in ("oof", "dev"):
        for k in ("0", "1"):
            res = {"a": {sp: full[("stage6c", sp, k)]}, "b": {sp: full[("stage6a", sp, k)]}}
            r = group_bootstrap(res, sp, "a", sp, "b", group_of)
            r["macro_f1"] = V.bootstrap_f1(res, sp, "a", "b")
            out["paired"][f"{sp}/tau_{k}"] = r
    # component level: change-only alone at its own OOF thresholds (persistence 1)
    comp = {}
    for n, folder_oof, folder_dev in (("changeonly", ROOT / B.SPEC["base_detectors"]["changeonly"]["oof"], ROOT / B.SPEC["base_detectors"]["changeonly"]["dev"]),
                                      ("changeonly_aug", P.RUNS / "changeonly_aug/oof", P.RUNS / "changeonly_aug/dev")):
        oof = C.load(folder_oof, scans["oof"])
        dev = C.load(folder_dev, scans["dev"])
        comp[n] = {}
        for k in (0, 1):
            tau = K.threshold(scans["oof"], oof, k)
            comp[n][f"tau_{k}"] = {"tau": tau, "oof": K.point(scans["oof"], oof, tau), "dev": K.point(scans["dev"], dev, tau)}
            for bank in P.BANKS:
                sc, bases, _ = P.sim_bases(bank, n == "changeonly_aug")
                hits = np.array([b[1][0][F.WARMUP_ROWS:].max() >= tau for b in bases])
                comp[n][f"tau_{k}"][bank] = {"alarms": int(hits.sum()), "far": float(hits.mean())}
    out["component_changeonly"] = comp
    # diagnostic: matched simulated FAR (6 of 120 optimisation-bank alarms)
    diag = {}
    for n in NAMES:
        peaks = sorted(out["methods"][n]["optimisation"]["_peaks"], reverse=True)
        tau = float(np.nextafter(peaks[6], np.inf))
        a2 = np.array(out["methods"][n]["audit2"]["_peaks"]) >= tau
        diag[n] = {"tau": tau, "oof": K.point(scans["oof"], preds[(n, "oof")], tau), "audit2_alarms": int(a2.sum())}
    out["diagnostic_matched_simulated_far"] = diag
    # adoption (pre-declared)
    m6a, m6c = out["methods"]["stage6a"], out["methods"]["stage6c"]
    au_a, au_c = m6a["audit2"]["tau_1"]["far"], m6c["audit2"]["tau_1"]["far"]
    out["adoption"] = {
        "audit_far_tau1_reduced_by_8_points": au_c <= au_a - 0.08 + 1e-12,
        "audit_mcnemar_p_below_0.05": out["mcnemar"]["audit2/tau_1"]["p_exact_two_sided"] < 0.05,
        "optimisation_far_tau1_lower": m6c["optimisation"]["tau_1"]["far"] < m6a["optimisation"]["tau_1"]["far"],
        "oof_latency_tau0_within_10": m6c["oof"]["tau_0"]["latency_mean"] <= m6a["oof"]["tau_0"]["latency_mean"] + 10,
        "oof_latency_tau1_within_10": m6c["oof"]["tau_1"]["latency_mean"] <= m6a["oof"]["tau_1"]["latency_mean"] + 10,
        "dev_no_added_false_alarm": m6c["dev"]["tau_1"]["false_alarms"] <= m6a["dev"]["tau_1"]["false_alarms"],
        "dev_no_added_premature": m6c["dev"]["tau_1"]["premature"] <= m6a["dev"]["tau_1"]["premature"]}
    out["adoption"]["adopt"] = all(out["adoption"].values())
    out["adoption"]["decision"] = "adopt Stage 6C" if out["adoption"]["adopt"] else "retain Stage 6A"
    for n in NAMES:
        for bank in P.BANKS:
            out["methods"][n][bank].pop("_scans")
    K.dump(ROOT / "reports/stage6c_results.json", out)
    md = table(out)
    (ROOT / "reports/stage6c_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def table(out):
    m = out["methods"]
    L = ["# Stage 6C comparison", "",
         "Stage 6A vs Stage 6C (change-only component retrained with 48 matched counterfactual pairs; fusion weights, "
         "half-life, GBDT A, CUSUM and geometric alarm unchanged). Matched empirical operating points: each detector at its "
         "own tau_0 / tau_1 (0 / 1 of the 20 fitting-clean OOF peaks alarm), applied unchanged to dev and the simulation banks.", "",
         "## Simulated clean false-alarm rate (120 clean scans per bank)", "",
         "| Bank | tau | Stage 6A | Stage 6C | alarm only 6A / only 6C | exact McNemar p |", "|---|---|---|---|---|---|"]
    for bank in P.BANKS:
        for k in ("0", "1"):
            a, c = m["stage6a"][bank][f"tau_{k}"], m["stage6c"][bank][f"tau_{k}"]
            t = out["mcnemar"][f"{bank}/tau_{k}"]
            L.append(f"| {bank} | tau_{k} | {a['alarms']}/120 = {a['far']:.1%} [{a['wilson_95'][0]:.1%}, {a['wilson_95'][1]:.1%}] | "
                     f"{c['alarms']}/120 = {c['far']:.1%} [{c['wilson_95'][0]:.1%}, {c['wilson_95'][1]:.1%}] | "
                     f"{t['alarm_only_stage6a']} / {t['alarm_only_stage6c']} | {t['p_exact_two_sided']:.3g} |")
    for split, title in (("oof", "OOF fitting scans (100)"), ("dev", "Dev (25, evaluated once)")):
        L += ["", f"## {title}", "",
              "| Detector | tau | clean FA | latency mean / median | valid / premature / missed | exact onset | macro-F1 |",
              "|---|---|---|---|---|---|---|"]
        for n, lab in NAMES.items():
            for k in ("0", "1"):
                d = m[n][split][f"tau_{k}"]
                L.append(f"| {lab} | tau_{k} = {out['frozen'][n][f'tau_{k}']:.4g} | {d['false_alarms']} | "
                         f"{d['latency_mean']:.1f} / {d['latency_median']:.1f} | {d['valid']} / {d['premature']} / {d['missed']} | "
                         f"{d['exact_onset']} | {d['macro_f1']:.3f} |")
        L += ["", "Per class at tau_1: latency mean (valid/premature/missed)", "",
              "| Detector | " + " | ".join(CLASSES) + " |", "|---|---|---|---|---|"]
        for n, lab in NAMES.items():
            pc = m[n][split]["tau_1"]["per_class"]
            L.append(f"| {lab} | " + " | ".join(f"{pc[c]['latency_mean']:.0f} ({pc[c]['valid']}/{pc[c]['premature']}/{pc[c]['missed']})"
                                                for c in "1234") + " |")
    L += ["", "## Paired differences, Stage 6C minus Stage 6A (grouped bootstrap)", "",
          "| Split / tau | latency difference [95 %] | faster / slower | macro-F1 difference [95 %] |", "|---|---|---|---|"]
    for key, v in out["paired"].items():
        L.append(f"| {key} | {v['mean_difference']:+.1f} [{v['bootstrap_95'][0]:+.1f}, {v['bootstrap_95'][1]:+.1f}] | "
                 f"{v['faster']} / {v['slower']} | {v['macro_f1']['difference']:+.3f} "
                 f"[{v['macro_f1']['bootstrap_95'][0]:+.3f}, {v['macro_f1']['bootstrap_95'][1]:+.3f}] |")
    L += ["", "## Change-only component alone (own OOF thresholds, persistence 1)", "",
          "| Model | tau | OOF latency (prem/missed) | dev latency (clean FA, prem) | opt-bank FAR | audit FAR |", "|---|---|---|---|---|---|"]
    for n, v in out["component_changeonly"].items():
        for k in ("0", "1"):
            d = v[f"tau_{k}"]
            L.append(f"| {n} | tau_{k} = {d['tau']:.4g} | {d['oof']['latency_mean']:.1f} ({d['oof']['premature']}/{d['oof']['missed']}) | "
                     f"{d['dev']['latency_mean']:.1f} ({d['dev']['false_alarms']}, {d['dev']['premature']}) | "
                     f"{d['optimisation']['alarms']}/120 | {d['audit2']['alarms']}/120 |")
    L += ["", "## Diagnostic: matched simulated FAR (threshold letting 6 of 120 optimisation-bank scans alarm)", "",
          "| Detector | tau | OOF latency | OOF valid / premature / missed | fitting-clean alarms | audit alarms |", "|---|---|---|---|---|---|"]
    for n, d in out["diagnostic_matched_simulated_far"].items():
        o = d["oof"]
        L.append(f"| {NAMES[n]} | {d['tau']:.4g} | {o['latency_mean']:.1f} | {o['valid']} / {o['premature']} / {o['missed']} | "
                 f"{o['false_alarms']} | {d['audit2_alarms']}/120 |")
    L += ["", "## Adoption (pre-declared, configs/stage6c_spec.json)", "", "```", json.dumps(out["adoption"], indent=1), "```"]
    return L


if __name__ == "__main__":
    main()
