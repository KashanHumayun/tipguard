"""Stage 6A comparison: frozen Stage 5B policy against Stage 5B + geometric alarm.

OOF fitting scans first (policy OOF predictions + G of the raw scans), then the dev scans
once (full-model policy predictions + G). The rule has no fitted parameter (margin 2 nm and
score 0.999 fixed by the specification), so nothing is selected here.

Operating points: unchanged Stage 5B threshold; recalibrated k = 0 and k = 1 of the 20
fitting-clean OOF peaks; the Stage 6 calibrated threshold as a reference number.
Writes runs/stage6a/extension/{oof,dev}/, reports/stage6a_results.json and
reports/stage6a_comparison.md. Label metadata are used for analysis only.
"""

import json
import math

import numpy as np

import stage5_common as C
import stage2_evaluate as E
import stage3_evaluate as V
from stage4_evaluate import group_bootstrap
import stage4_common as G4
from stage5_diagnostics import rank_correlation
from spm import ROOT, data, fusion as F, geometric as GEO, stage2
from evaluation import metrics

SPEC = json.loads((ROOT / "configs/stage6a_spec.json").read_text())
CONFIG = json.loads((ROOT / "configs/stage6a_geometric.json").read_text())
TAU_5B = CONFIG["tau_unchanged_stage5b"]
TAU_STAGE6 = json.loads((ROOT / "configs/stage6_thresholds.json").read_text())["tau"]["policy"]
POLICY = {"oof": "runs/stage5b/policy/oof", "dev": "runs/stage5b/policy/dev"}
CLASSES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")


def load_g(split, scans):
    folder = ROOT / "runs/stage6a/g" / ("fit" if split == "oof" else "dev")
    out = []
    for s in scans:
        with np.load(folder / f"{s['id']}.npz") as z:
            out.append(z["G"])
    return out


def predictions(split, scans):
    base, ext, gs = [], [], load_g(split, scans)
    target = ROOT / "runs/stage6a/extension" / split
    for s, g in zip(scans, gs):
        with np.load(ROOT / POLICY[split] / f"{s['id']}.npz") as z:
            p, q = z["p_deg"], z["class_probs"]
        p2, q2 = GEO.run_cached(p, q, g)
        assert np.all(p2 >= p) and np.allclose(q2.sum(axis=1), 1, atol=1e-12) and np.allclose(q2[:, 0], 1 - p2, atol=1e-12)
        fired = np.asarray(g) > GEO.MARGIN_NM
        assert np.array_equal(p2[~fired], p[~fired]) and np.array_equal(q2[~fired], q[~fired])
        for t in np.flatnonzero(fired):  # conditional class distribution unchanged
            np.testing.assert_allclose(F.conditional(q2[t]), F.conditional(q[t]), atol=1e-12)
        C.save(target, s["id"], p2, q2)
        base.append((p, q[-1]))
        ext.append((p2, q2[-1]))
    return base, ext, gs


def threshold_at(scans, preds, k):
    peaks = sorted((float(p.max()) for s, (p, _) in zip(scans, preds) if not s["class"]), reverse=True)
    return float(np.nextafter(peaks[k], np.inf)) if k < len(peaks) else math.inf


def summary(scans, preds, tau):
    r = E.evaluate(scans, preds, tau)
    rows = r["per_scan"]
    exact = [x for x in rows if x["degradation_class"] and x["predicted_onset"] == x["onset_line"]]
    r["exact_onset"] = len(exact)
    r["exact_onset_by_class"] = {str(c): sum(x["degradation_class"] == c for x in exact) for c in range(1, 5)}
    return r


def brief(r):
    o = r["trigger_outcomes_degraded"]
    return {"tau": r["tau"], "false_alarms": r["false_alarms"], "latency_mean": r["latency_lines"]["mean"],
            "latency_median": r["latency_lines"]["median"], "valid": o["valid"], "premature": o["premature"],
            "missed": o["missed"], "exact_onset": r["exact_onset"], "macro_f1": r["macro_f1"]}


def compare(split, scans, base, ext, k_points):
    out = {"methods": {"stage5b": {}, "stage6a": {}}}
    taus = {"unchanged_stage5b": (TAU_5B, TAU_5B), "stage6_calibrated_reference": (TAU_STAGE6, TAU_STAGE6)}
    for k in k_points:
        taus[f"k{k}"] = (threshold_at(scans, base, k), threshold_at(scans, ext, k))
    full = {}
    for point, (ta, tb) in taus.items():
        for name, preds, tau in (("stage5b", base, ta), ("stage6a", ext, tb)):
            r = summary(scans, preds, tau)
            full[(name, point)] = r
            out["methods"][name][point] = brief(r) | {"per_class": {
                c: {"latency_mean": r["latency_lines_by_class"][c]["mean"], "latency_median": r["latency_lines_by_class"][c]["median"],
                    **r["outcomes_by_class"][c], "exact_onset": r["exact_onset_by_class"][c]} for c in "1234"},
                "f1_by_class": r["f1_by_class"], "pitch": {p: brief_pitch(r[f"pitch_{p}"]) for p in ("1nm", "5nm")},
                "confusion": r["confusion_true_by_predicted"]}
    return out, full


def brief_pitch(r):
    o = r["trigger_outcomes_degraded"]
    return {"false_alarms": r["false_alarms"], "latency_mean": r["latency_lines"]["mean"],
            "valid": o["valid"], "premature": o["premature"], "missed": o["missed"]}


def paired(full, point, split, group_of):
    results = {"a": {split: full[("stage6a", point)]}, "b": {split: full[("stage5b", point)]}}
    out = group_bootstrap(results, split, "a", split, "b", group_of)
    out["macro_f1"] = V.bootstrap_f1(results, split, "a", "b")
    return out


def g_diagnostics(scans, gs, labels):
    nominal, at_onset, after = [], {}, {}
    per_scan = {}
    for s, g in zip(scans, gs):
        end = s["onset"] if s["class"] else len(g)
        nom = g[1:end]
        nominal.append((s, nom))
        e = labels[s["id"]]
        per_scan[s["id"]] = {"class": s["class"], "pitch": s["pitch"], "max_G_nominal": float(nom.max()),
                             "q999_G_nominal": float(np.quantile(nom, 0.999)),
                             "fired_in_warmup": int(np.sum(g[1:96] > GEO.MARGIN_NM)),
                             "line_noise": e["confounders"]["line_noise_nm"], "sensor_noise": e["confounders"]["sensor_noise_nm"],
                             "drift_settle_abs": abs(e["confounders"]["drift_settle_nm"]) / e["confounders"]["drift_settle_lines"],
                             "parachute": e["confounders"]["parachute_nm_per_px"] * 2 / e["line_rate_hz"],
                             "source": e["sample_source"]}
        if s["class"]:
            c = str(s["class"])
            at_onset.setdefault(c, []).append(float(g[s["onset"]]))
            after.setdefault(c, []).append(int(np.sum(g[s["onset"] + 1:] > GEO.MARGIN_NM)))
            per_scan[s["id"]].update({"G_at_onset": float(g[s["onset"]]), "fired_after_onset_rows": after[c][-1],
                                      "tip_params": e["tip_params"]})
    out = {"per_scan": per_scan}
    for pitch in (1.0, 5.0):
        vals = np.concatenate([n for s, n in nominal if s["pitch"] == pitch])
        out[f"nominal_rows_{pitch:g}nm"] = {"n_rows": int(vals.size), "max": float(vals.max()),
                                            "q999": float(np.quantile(vals, 0.999)), "q99": float(np.quantile(vals, 0.99)),
                                            "median": float(np.median(vals)), "share_above_0": float(np.mean(vals > 0)),
                                            "margin_to_alarm_nm": float(GEO.MARGIN_NM - vals.max())}
    rows = list(per_scan.values())
    mx = [r["max_G_nominal"] for r in rows]
    out["max_nominal_G_rank_correlation"] = {k: rank_correlation([r[k] for r in rows], mx)
                                             for k in ("line_noise", "sensor_noise", "drift_settle_abs", "parachute", "pitch")}
    out["max_nominal_G_by_source"] = {src: float(max(r["max_G_nominal"] for r in rows if r["source"] == src))
                                      for src in sorted({r["source"] for r in rows})}
    out["G_at_onset_by_class"] = {c: {"n": len(v), "fired": int(sum(x > GEO.MARGIN_NM for x in v)),
                                      "median": float(np.median(v)), "max": float(max(v))} for c, v in sorted(at_onset.items())}
    out["post_onset_fired_rows_by_class"] = {c: {"scans_with_any": int(sum(x > 0 for x in v)), "total_rows": int(sum(v))}
                                             for c, v in sorted(after.items())}
    frac = [r for r in rows if r["class"] == 2]
    mode = lambda tp: "plateau only" if tp["radius_nm"] == 2.0 else ("radius only" if tp["plateau_radius_nm"] == 0 else "both")
    out["fracture_by_mode"] = {m: {"n": sum(mode(r["tip_params"]) == m for r in frac),
                                   "fired_at_onset": sum(mode(r["tip_params"]) == m and r["G_at_onset"] > GEO.MARGIN_NM for r in frac)}
                               for m in ("radius only", "plateau only", "both")}
    deb = [r for r in rows if r["class"] == 4]
    out["debris_by_shape"] = {}
    for r in deb:
        cell = out["debris_by_shape"].setdefault(r["tip_params"]["debris_shape_id"], {"n": 0, "fired_at_onset": 0})
        cell["n"] += 1
        cell["fired_at_onset"] += int(r["G_at_onset"] > GEO.MARGIN_NM)
    return out


def table(split, comp):
    lines = [f"## {split}", "",
             "| Operating point | Detector | tau | clean FA | latency mean | median | valid / premature / missed | exact onset | macro-F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for point in comp["methods"]["stage5b"]:
        for name, label in (("stage5b", "Stage 5B"), ("stage6a", "5B + geometric")):
            r = comp["methods"][name][point]
            lines.append(f"| {point} | {label} | {r['tau']:.6g} | {r['false_alarms']} | {r['latency_mean']:.1f} | "
                         f"{r['latency_median']:.1f} | {r['valid']} / {r['premature']} / {r['missed']} | {r['exact_onset']} | {r['macro_f1']:.3f} |")
    lines += ["", "Per class at the unchanged threshold: latency mean / median (valid/premature/missed; exact onset)", "",
              "| Detector | " + " | ".join(CLASSES[1:]) + " | F1 by class |", "|---|---|---|---|---|---|"]
    for name, label in (("stage5b", "Stage 5B"), ("stage6a", "5B + geometric")):
        r = comp["methods"][name]["unchanged_stage5b"]
        cells = [f"{v['latency_mean']:.0f} / {v['latency_median']:.0f} ({v['valid']}/{v['premature']}/{v['missed']}; {v['exact_onset']})"
                 for v in r["per_class"].values()]
        lines.append(f"| {label} | " + " | ".join(cells) + " | " + " / ".join(f"{x:.2f}" for x in r["f1_by_class"]) + " |")
    lines += ["", "Per pitch at the unchanged threshold", "", "| Detector | pitch | clean FA | latency mean | valid / premature / missed |",
              "|---|---|---|---|---|"]
    for name, label in (("stage5b", "Stage 5B"), ("stage6a", "5B + geometric")):
        for p, r in comp["methods"][name]["unchanged_stage5b"]["pitch"].items():
            lines.append(f"| {label} | {p} | {r['false_alarms']} | {r['latency_mean']:.1f} | {r['valid']} / {r['premature']} / {r['missed']} |")
    return lines + [""]


def main():
    labels = data.label_entries("train")
    group_of = G4.groups()
    out = {"spec": SPEC["rule"], "tau_unchanged": TAU_5B, "tau_stage6_reference": TAU_STAGE6,
           "bo_output_ceiling": 1 / (1 + math.exp(-F.CLIP))}
    md = ["# Stage 6A comparison", "",
          "Frozen Stage 5B policy against Stage 5B + geometric alarm (G > 2 nm -> p = max(p, 0.999)). `oof`: 100 fitting "
          "scans (policy OOF predictions; G from raw rows). `dev`: 25 scans examined in earlier stages, evaluated once. "
          "k0 / k1: thresholds recalibrated on each detector's own 20 fitting-clean OOF peaks (dev: same thresholds). "
          "Stage 6 calibrated threshold shown as a reference number only.", ""]
    oof_taus = {}
    for split in ("oof", "dev"):
        scans = C.fit_scans() if split == "oof" else stage2.scan_table("dev")
        base, ext, gs = predictions(split, scans)
        if split == "oof":
            comp, full = compare(split, scans, base, ext, (0, 1))
            oof_taus = {p: (comp["methods"]["stage5b"][p]["tau"], comp["methods"]["stage6a"][p]["tau"]) for p in ("k0", "k1")}
        else:  # dev: the OOF-derived thresholds, no recalibration on dev
            comp, full = {"methods": {"stage5b": {}, "stage6a": {}}}, {}
            taus = {"unchanged_stage5b": (TAU_5B, TAU_5B), "stage6_calibrated_reference": (TAU_STAGE6, TAU_STAGE6),
                    "k0": oof_taus["k0"], "k1": oof_taus["k1"]}
            for point, (ta, tb) in taus.items():
                for name, preds, tau in (("stage5b", base, ta), ("stage6a", ext, tb)):
                    r = summary(scans, preds, tau)
                    full[(name, point)] = r
                    comp["methods"][name][point] = brief(r) | {"per_class": {
                        c: {"latency_mean": r["latency_lines_by_class"][c]["mean"], "latency_median": r["latency_lines_by_class"][c]["median"],
                            **r["outcomes_by_class"][c], "exact_onset": r["exact_onset_by_class"][c]} for c in "1234"},
                        "f1_by_class": r["f1_by_class"], "pitch": {p: brief_pitch(r[f"pitch_{p}"]) for p in ("1nm", "5nm")},
                        "confusion": r["confusion_true_by_predicted"]}
        comp["paired_extension_minus_5b"] = {p: paired(full, p, split, group_of) for p in ("unchanged_stage5b", "k0", "k1")}
        comp["per_scan_latency_change_unchanged_tau"] = {
            a["scan_id"]: {"stage5b": a["latency_lines"], "stage6a": b["latency_lines"], "outcome_5b": a["outcome"], "outcome_6a": b["outcome"]}
            for a, b in zip(full[("stage5b", "unchanged_stage5b")]["per_scan"], full[("stage6a", "unchanged_stage5b")]["per_scan"])
            if a["degradation_class"] and a["latency_lines"] != b["latency_lines"]}
        comp["g_diagnostics"] = g_diagnostics(scans, gs, labels)
        comp["clean_peaks"] = {"stage5b": {s["id"]: float(p.max()) for s, (p, _) in zip(scans, base) if not s["class"]},
                               "stage6a": {s["id"]: float(p.max()) for s, (p, _) in zip(scans, ext) if not s["class"]}}
        out[split] = comp
        md += table(split, comp)
    d = out["oof"]["g_diagnostics"]
    nominal_ok = all(r["max_G_nominal"] <= GEO.MARGIN_NM for r in d["per_scan"].values())
    m5, m6 = out["oof"]["methods"]["stage5b"], out["oof"]["methods"]["stage6a"]
    lower = {p: m6[p]["latency_mean"] < m5[p]["latency_mean"] for p in ("unchanged_stage5b", "k0", "k1")}
    dv5, dv6 = out["dev"]["methods"]["stage5b"]["unchanged_stage5b"], out["dev"]["methods"]["stage6a"]["unchanged_stage5b"]
    dev_ok = dv6["false_alarms"] <= dv5["false_alarms"] and dv6["premature"] <= dv5["premature"]
    out["adoption"] = {"no_firing_on_nominal_rows_oof": nominal_ok, "oof_latency_lower": lower,
                       "dev_no_added_false_or_premature_alarm": dev_ok,
                       "adopt": bool(nominal_ok and all(lower.values()) and dev_ok)}
    out["threshold_effectiveness"] = {
        "alarm_score_above_all_thresholds": all(GEO.ALARM_SCORE >= r["tau"] for sp in ("oof", "dev")
                                                for r in out[sp]["methods"]["stage6a"].values()),
        "bo_ceiling_below_alarm_score": out["bo_output_ceiling"] < GEO.ALARM_SCORE,
        "clean_peaks_unchanged_oof": out["oof"]["clean_peaks"]["stage5b"] == out["oof"]["clean_peaks"]["stage6a"],
        "recalibrated_thresholds_equal": {p: oof_taus[p][0] == oof_taus[p][1] for p in oof_taus}}
    C.dump(ROOT / "reports/stage6a_results.json", out)
    md += ["## Adoption (frozen rule, configs/stage6a_spec.json)", "", "```", json.dumps(out["adoption"], indent=1), "```", ""]
    (ROOT / "reports/stage6a_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for sp in ("oof", "dev"):
        for p, v in out[sp]["paired_extension_minus_5b"].items():
            print(sp, p, round(v["mean_difference"], 2), [round(x, 2) for x in v["bootstrap_95"]], v["faster"], v["slower"],
                  round(v["macro_f1"]["difference"], 3), [round(x, 3) for x in v["macro_f1"]["bootstrap_95"]])
    print(json.dumps(out["threshold_effectiveness"], indent=1))
    print(json.dumps({k: v for k, v in d.items() if k != "per_scan"}, indent=1))


if __name__ == "__main__":
    main()
