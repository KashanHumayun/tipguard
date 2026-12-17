"""Stage 6B evaluation of the four frozen comparators (all with the Stage 6A geometric
alarm): OOF fitting scans, dev (once), optimisation bank and the one-time audit bank.
Requires configs/stage6b_frozen.json and the recorded audit bank.

Writes runs/stage6b/policies/<name>/{oof,dev}/, reports/stage6b_results.json and
reports/stage6b_comparison.md.
"""

import json
import math

import numpy as np

import stage5_common as C
import stage5b_common as B
import stage6b_common as K
import stage2_evaluate as E
import stage4_common as G4
import stage3_evaluate as V
from stage4_evaluate import group_bootstrap
from spm import ROOT, stage2

NAMES = ("stage6a", "fixed_60_40", "risk_aware_bo", "sobol")
LABELS = {"stage6a": "Stage 6A (5B + G)", "fixed_60_40": "Fixed 60/40 + G", "risk_aware_bo": "Risk-aware BO + G",
          "sobol": "Sobol (equal budget) + G"}
TAU_STAGE6 = json.loads((ROOT / "configs/stage6_thresholds.json").read_text())["tau"]["policy"]


def brief(r):
    o = r["trigger_outcomes_degraded"]
    return {"false_alarms": r["false_alarms"], "latency_mean": r["latency_lines"]["mean"],
            "latency_median": r["latency_lines"]["median"], "valid": o["valid"], "premature": o["premature"],
            "missed": o["missed"], "macro_f1": r["macro_f1"],
            "exact_onset": sum(x["degradation_class"] > 0 and x["predicted_onset"] == x["onset_line"] for x in r["per_scan"]),
            "per_class": {c: {"latency_mean": r["latency_lines_by_class"][c]["mean"], **r["outcomes_by_class"][c]} for c in "1234"},
            "f1_by_class": r["f1_by_class"]}


def far_block(preds, scans, tau):
    hits = [bool(p.max() >= tau) for p, _ in preds]
    k = sum(hits)
    out = {"tau": tau, "alarms": k, "n": len(hits), "far": k / len(hits), "wilson_95": K.wilson(k, len(hits)),
           "by_family": {f: sum(h for h, s in zip(hits, scans) if s["family"] == f) for f in K.FAMILIES},
           "by_pitch": {f"{p:g}nm": sum(h for h, s in zip(hits, scans) if s["pitch"] == p) for p in K.PITCHES},
           "alarmed": [s["id"] for h, s in zip(hits, scans) if h]}
    return out


def main():
    frozen = json.loads(K.FROZEN.read_text())
    comps = {n: v for n, v in frozen["comparators"].items() if v is not None}
    banks = {"oof": B.Bank("oof"), "dev": B.Bank("dev")}
    gs = {sp: K.load_g(sp, banks[sp].scans) for sp in banks}
    sims = {}
    for bank in ("optimisation", "audit"):
        sc, bases, g = K.load_sim(bank)
        sims[bank] = (sc, K.ArrayBank(sc, bases), g)
    group_of = G4.groups()
    out = {"frozen": frozen, "tau_stage6_reference": TAU_STAGE6, "methods": {}}
    full = {}
    for n, c in comps.items():
        pol = B.policy(c["w_A"], c["w_C"], c["half_life"])
        m = {"policy": pol["weights"] | {"half_life": pol["half_life"]}, "tau_0": c["tau_0"], "tau_1": c["tau_1"]}
        for sp in ("oof", "dev"):
            preds = K.extend(banks[sp].outputs(pol), gs[sp])
            target = K.RUNS / "policies" / n / sp
            target.mkdir(parents=True, exist_ok=True)
            for s, (p, final) in zip(banks[sp].scans, preds):
                np.savez_compressed(target / f"{s['id']}.npz", p_deg=p, final_class_probs=final)
            m[sp] = {}
            for k in ("0", "1"):
                r = E.evaluate(banks[sp].scans, preds, c[f"tau_{k}"])
                full[(n, sp, k)] = r
                m[sp][f"tau_{k}"] = brief(r)
            m[sp]["R"] = K.risk(m[sp]["tau_0"]["latency_mean"], m[sp]["tau_1"]["latency_mean"])
        for bank, (sc, ab, g) in sims.items():
            preds = K.extend(ab.outputs(pol), g)
            m[bank] = {f"tau_{k}": far_block(preds, sc, c[f"tau_{k}"]) for k in ("0", "1")}
            if n == "stage6a":
                m[bank]["tau_stage6_reference"] = far_block(preds, sc, TAU_STAGE6)
        assert abs(m["optimisation"]["tau_1"]["far"] - c["r"]) < 1e-12
        out["methods"][n] = m
    paired = {}
    for n in comps:
        if n == "stage6a":
            continue
        for sp in ("oof", "dev"):
            for k in ("0", "1"):
                results = {"a": {sp: full[(n, sp, k)]}, "b": {sp: full[("stage6a", sp, k)]}}
                r = group_bootstrap(results, sp, "a", sp, "b", group_of)
                r["macro_f1"] = V.bootstrap_f1(results, sp, "a", "b")
                paired[f"{n}_minus_stage6a/{sp}/tau_{k}"] = r
    out["paired"] = paired
    nested = frozen["nested_pooled"]
    out["nested"] = nested
    a, ref = out["methods"].get("risk_aware_bo"), out["methods"]["stage6a"]
    if a is None:
        adoption = {"feasible_incumbent": False, "adopt": False}
    else:
        adoption = {"feasible_incumbent": True,
                    "audit_far_tau1_at_most_0.05": a["audit"]["tau_1"]["far"] <= K.FAR_LIMIT + 1e-12,
                    "nested_R_lower_than_stage6a": nested["risk_aware_bo"]["R"] < nested["stage6a"]["R"],
                    "dev_no_added_false_alarm": a["dev"]["tau_1"]["false_alarms"] <= ref["dev"]["tau_1"]["false_alarms"],
                    "dev_no_added_premature": a["dev"]["tau_1"]["premature"] <= ref["dev"]["tau_1"]["premature"]}
        adoption["adopt"] = all(adoption.values())
    adoption["decision"] = ("adopt risk-aware BO + geometric as primary" if adoption["adopt"]
                            else "retain Stage 6A (BO + geometric) as primary; change-only GBDT fallback")
    out["adoption"] = adoption
    K.dump(ROOT / "reports/stage6b_results.json", out)
    (ROOT / "reports/stage6b_comparison.md").write_text("\n".join(table(out)) + "\n")
    print("\n".join(table(out)))


def table(out):
    L = ["# Stage 6B comparison", "",
         "All four comparators carry the Stage 6A geometric alarm (2 nm). tau_0 / tau_1: thresholds letting 0 / 1 of the "
         "20 fitting-clean OOF peaks alarm (tau_1 = official 5 % rule), applied unchanged to dev and the simulation banks. "
         "R = 0.25 (J0 + J1) + 0.5 max(J0, J1). OOF and optimisation-bank numbers are in-sample for the searches.", "",
         "| Comparator | w_A / w_C / w_U | h | OOF J0 | OOF J1 | OOF R | OOF prem / missed (tau_1) | OOF F1 (tau_1) | opt-bank FAR tau_1 | audit FAR tau_1 [95 %] | audit FAR tau_0 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in out["methods"].items():
        p = m["policy"]
        o1 = m["oof"]["tau_1"]
        au = m["audit"]["tau_1"]
        L.append(f"| {LABELS[n]} | {p['gbdt_A']:.3f} / {p['changeonly']:.3f} / {p['cusum']:.3f} | {p['half_life']:.2f} | "
                 f"{m['oof']['tau_0']['latency_mean']:.1f} | {o1['latency_mean']:.1f} | {m['oof']['R']:.1f} | "
                 f"{o1['premature']} / {o1['missed']} | {o1['macro_f1']:.3f} | {m['optimisation']['tau_1']['alarms']}/120 | "
                 f"{au['alarms']}/120 [{au['wilson_95'][0]:.3f}, {au['wilson_95'][1]:.3f}] | {m['audit']['tau_0']['alarms']}/120 |")
    L += ["", "## Nested grouped evaluation (searches rerun in each outer fold)", "",
          "| Comparator | outer J0 | outer J1 | outer R | clean FA tau_0 / tau_1 (of 20) | premature / missed tau_1 |", "|---|---|---|---|---|---|"]
    for n, v in out["nested"].items():
        L.append(f"| {LABELS[n]} | {v['J0']:.1f} | {v['J1']:.1f} | {v['R']:.1f} | {v['false_alarms_0_of_20']} / {v['false_alarms_1_of_20']} | "
                 f"{v['premature_1']} / {v['missed_1']} |")
    L += ["", "## Dev (25 scans, evaluated once; OOF thresholds)", "",
          "| Comparator | tau | clean FA (of 5) | latency mean / median | valid / premature / missed | exact onset | macro-F1 |",
          "|---|---|---|---|---|---|---|"]
    for n, m in out["methods"].items():
        for k in ("0", "1"):
            d = m["dev"][f"tau_{k}"]
            L.append(f"| {LABELS[n]} | tau_{k} = {m[f'tau_{k}']:.4g} | {d['false_alarms']} | {d['latency_mean']:.1f} / {d['latency_median']:.1f} | "
                     f"{d['valid']} / {d['premature']} / {d['missed']} | {d['exact_onset']} | {d['macro_f1']:.3f} |")
    L += ["", "## OOF per operating point", "",
          "| Comparator | tau | clean FA (of 20) | latency mean / median | valid / premature / missed | exact onset | macro-F1 |",
          "|---|---|---|---|---|---|---|"]
    for n, m in out["methods"].items():
        for k in ("0", "1"):
            d = m["oof"][f"tau_{k}"]
            L.append(f"| {LABELS[n]} | tau_{k} = {m[f'tau_{k}']:.4g} | {d['false_alarms']} | {d['latency_mean']:.1f} / {d['latency_median']:.1f} | "
                     f"{d['valid']} / {d['premature']} / {d['missed']} | {d['exact_onset']} | {d['macro_f1']:.3f} |")
    L += ["", "## Paired differences against Stage 6A (grouped bootstrap)", "",
          "| Comparison | mean latency difference [95 %] | faster / slower | macro-F1 difference [95 %] |", "|---|---|---|---|"]
    for key, v in out["paired"].items():
        L.append(f"| {key} | {v['mean_difference']:+.1f} [{v['bootstrap_95'][0]:+.1f}, {v['bootstrap_95'][1]:+.1f}] | {v['faster']} / {v['slower']} | "
                 f"{v['macro_f1']['difference']:+.3f} [{v['macro_f1']['bootstrap_95'][0]:+.3f}, {v['macro_f1']['bootstrap_95'][1]:+.3f}] |")
    L += ["", "## Adoption (pre-declared, configs/stage6b_spec.json)", "", "```", json.dumps(out["adoption"], indent=1), "```"]
    return L


if __name__ == "__main__":
    main()
