"""Stage 9: evaluate the pre-declared criteria and draw the diagnostic figures.

Reads reports/stage9_{math_check,train_oracle,synth,causal_cost}.json and runs/stage9/*.
Writes reports/stage9_results.json, reports/stage9_tables.md and reports/figures/stage9_*.png.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_common as C
import stage9_synth as Y

J = lambda n: json.loads((C.REPORTS / n).read_text())
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b0b0b0"
THR, CTRL_LO, CTRL_HI = 0.2, 0.7, 1.3
KINDS = ("sound", "naive", "maxima", "oracle_R")


def share(flags):
    flags = list(flags)
    return {"k": int(sum(flags)), "n": len(flags), "share": (sum(flags) / len(flags)) if flags else None}


def crit(rows, kind="sound", block="observed"):
    """C1 / C2 over a list of double-tip records (already restricted to the wanted stratum)."""
    t = [r[block][kind]["true"]["ratio"] for r in rows]
    c = [r[block][kind]["control_summary_ratio"] for r in rows]
    return {"C1_true_ratio_below_0.2": share(x is not None and x < THR for x in t),
            "true_lag_uninformative": share(x is None for x in t),
            "C2_original_control_within_30pct": share(x is not None and CTRL_LO <= x <= CTRL_HI for x in c),
            "C2_revised_control_at_least_0.7": share(x is not None and x >= CTRL_LO for x in c),
            "control_summary_quantiles": q([x for x in c if x is not None]),
            "true_ratio_max": max([x for x in t if x is not None], default=None)}


def q(v):
    v = np.array(v, dtype=float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "min": float(v.min()), "q10": float(np.quantile(v, 0.1)), "median": float(np.median(v)),
            "q90": float(np.quantile(v, 0.9)), "max": float(v.max())}


def event_at_true(r, block="oracle", kind="sound"):
    b = r[block][kind]
    t, c = b["true"]["ratio"], b["control_summary_ratio"]
    return bool(t is not None and t < THR and c is not None and c >= CTRL_LO)


def contrast(r, block, kind="sound"):
    b = r[block][kind]
    t, c = b["true"]["ratio"], b["control_summary_ratio"]
    return None if t is None or c is None or c <= 0 else t / c


# ----------------------------------------------------------------------------- official train
tr = J("stage9_train_oracle.json")["scans"]
obs = [r for r in tr if r["observable"]]
unobs = [r for r in tr if not r["observable"]]
res = {"train": {"n": len(tr), "n_observable": len(obs), "unobservable_ids": [r["scan_id"] for r in unobs]}}
T = res["train"]
T["all_observable"] = {k: crit(obs, k) for k in KINDS}
T["by_pitch"] = {str(p): crit([r for r in obs if r["pitch"] == p]) for p in (1.0, 5.0)}
T["by_strength"] = {s: crit([r for r in obs if r["strength"] == s]) for s in ("weak", "strong")}
cats = sorted({r["category"] for r in obs})
T["by_category"] = {c: crit([r for r in obs if r["category"] == c]) for c in cats}
T["unobservable"] = [{"scan_id": r["scan_id"], "pre_viol": r["observed"]["sound"]["true"]["pre_viol"],
                      "post_viol": r["observed"]["sound"]["true"]["post_viol"]} for r in unobs]
T["failures_C1_sound"] = [{"scan_id": r["scan_id"], "category": r["category"], "pitch": r["pitch"], "dz": r["dz"], "eps": r["eps"],
                           "du": r["du"], "dv": r["dv"], "pre_viol": r["observed"]["sound"]["true"]["pre_viol"],
                           "ratio": r["observed"]["sound"]["true"]["ratio"],
                           "oracle_R_pre_viol": r["observed"]["oracle_R"]["true"]["pre_viol"],
                           "ghost_share": (r.get("replay") or {}).get("ghost_share")}
                          for r in obs if not (r["observed"]["sound"]["true"]["ratio"] is not None
                                               and r["observed"]["sound"]["true"]["ratio"] < THR)]
rep = [r for r in tr if "twin" in r]
T["replayable"] = len(rep)
T["noise_free_observable"] = crit([r for r in rep if r["observable"]], block="noise_free")
tw = [r for r in rep if r["observable"]]
T["twins"] = {
    "n": len(tw),
    "twin_true_ratio": q([r["twin"]["sound"]["true"]["ratio"] for r in tw if r["twin"]["sound"]["true"]["ratio"] is not None]),
    "twin_control_summary": q([r["twin"]["sound"]["control_summary_ratio"] for r in tw if r["twin"]["sound"]["control_summary_ratio"] is not None]),
    "twin_events_at_true_lag": share(event_at_true(r, "twin") for r in tw),
    "double_events_at_true_lag": share(event_at_true(r, "observed") for r in tw),
    "twin_contrast": q([x for x in (contrast(r, "twin") for r in tw) if x is not None]),
    "double_contrast": q([x for x in (contrast(r, "observed") for r in tw) if x is not None]),
    "max_pre_row_difference_nm": max(r["twin_pre_rows_max_abs_diff"] for r in rep)}
# tip effect on control lags with the sample held fixed: post rate (double) / post rate (twin), per control lag
eff = []
for r in tw:
    a, b = r["observed"]["sound"]["control_post_rates"], r["twin"]["sound"]["control_post_rates"]
    pv = r["twin"]["sound"]["control_pre_viol"]
    v = [x / y for x, y, n in zip(a, b, pv) if y and y > 0 and n >= 20]
    if v:
        eff.append({"scan_id": r["scan_id"], "category": r["category"], "pitch": r["pitch"], "median": float(np.median(v)),
                    "min": float(min(v)), "max": float(max(v))})
T["tip_effect_on_control_lags"] = {"per_scan": eff, "median_quantiles": q([e["median"] for e in eff]),
                                   "by_category": {c: q([e["median"] for e in eff if e["category"] == c]) for c in sorted({e["category"] for e in eff})}}
lev = [x for r in rep for x in r["level_error"]]
T["level_error_nm"] = {k: float(max(x[k] for x in lev)) for k in lev[0]}
T["sigma_hat_minus_true"] = q([r["sigma_hat"] - r["sigma_true"] for r in tr])

# tolerance (grid design)
tol = defaultdict(lambda: defaultdict(list))
for r in obs:
    if r["observed"]["sound"]["true"]["ratio"] is None:
        continue
    for k, v in r["tolerance_sound"].items():
        if v is not None:
            tol[str(r["pitch"])][k].append(v)
T["tolerance"] = {p: {k: {"n": len(v), "median": float(np.median(v)), "share_below_0.2": float(np.mean(np.array(v) < THR))}
                      for k, v in sorted(d.items())} for p, d in tol.items()}

# ----------------------------------------------------------------------------- synthetic
sy = J("stage9_synth.json")["scans"]
S = res["synthetic"] = {"n_scans": len(sy), "n_scenes": len(sy) // 2}
A_d = [r for r in sy if r["set"] == "A" and r["tip"] == "double"]
A_h = [r for r in sy if r["set"] == "A" and r["tip"] == "healthy"]
B_d = [r for r in sy if r["set"] == "B" and r["tip"] == "double"]
B_h = [r for r in sy if r["set"] == "B" and r["tip"] == "healthy"]
isobs = lambda r: r["observability"]["observable"]
A_do = [r for r in A_d if isobs(r)]
S["set_A"] = {
    "n_pairs": len(A_d), "n_observable": len(A_do),
    "strength_counts": {s: sum(r["observability"]["strength"] == s for r in A_d) for s in ("unobservable", "weak", "strong")},
    "double_observable": {k: crit(A_do, k, "oracle") for k in KINDS},
    "double_by_pitch": {str(p): crit([r for r in A_do if r["pitch"] == p], block="oracle") for p in (1.0, 5.0)},
    "double_by_category": {c: crit([r for r in A_do if r["kind"] == c], block="oracle") for c in (*Y.KINDS, "grating")},
    "double_by_strength": {s: crit([r for r in A_do if r["observability"]["strength"] == s], block="oracle") for s in ("weak", "strong")},
    "double_unobservable_true_lag": share(r["oracle"]["sound"]["true"]["ratio"] is not None and r["oracle"]["sound"]["true"]["ratio"] < THR
                                          for r in A_d if not isobs(r)),
    "healthy_twin_true_ratio": q([r["oracle"]["sound"]["true"]["ratio"] for r in A_h if r["oracle"]["sound"]["true"]["ratio"] is not None]),
    "healthy_twin_control_summary": q([r["oracle"]["sound"]["control_summary_ratio"] for r in A_h if r["oracle"]["sound"]["control_summary_ratio"] is not None]),
    "healthy_twin_contrast": q([x for x in (contrast(r, "oracle") for r in A_h) if x is not None]),
    "double_contrast_observable": q([x for x in (contrast(r, "oracle") for r in A_do) if x is not None]),
    "C3_matched_healthy_events_at_true_lag": share(event_at_true(r) for r in A_h),
    "double_events_at_true_lag_observable": share(event_at_true(r) for r in A_do),
}
S["set_B"] = {}
for sc in Y.P["synthetic"]["set_B_scenarios"]:
    d = [r for r in B_d if r["scenario"] == sc]
    h = [r for r in B_h if r["scenario"] == sc]
    do = [r for r in d if isobs(r)]
    S["set_B"][sc] = {"n": len(h), "double_observable": len(do),
                      "double_C1": crit(do, block="oracle")["C1_true_ratio_below_0.2"] if do else None,
                      "double_events_at_true_lag": share(event_at_true(r) for r in do),
                      "healthy_events_at_true_lag": share(event_at_true(r) for r in h),
                      "healthy_true_ratio": q([r["oracle"]["sound"]["true"]["ratio"] for r in h if r["oracle"]["sound"]["true"]["ratio"] is not None]),
                      "healthy_control_summary": q([r["oracle"]["sound"]["control_summary_ratio"] for r in h if r["oracle"]["sound"]["control_summary_ratio"] is not None])}


def blind_block(rows):
    return {"n": len(rows), "any_event": share(r["blind"]["any_event"] for r in rows),
            "median_event_lags": float(np.median([r["blind"]["n_event_lags"] for r in rows])) if rows else None,
            "median_informative_hypotheses": float(np.median([r["blind"]["n_informative"] for r in rows])) if rows else None}


Bl = S["blind"] = {}
Bl["healthy_stationary"] = blind_block(A_h)
Bl["healthy_stationary_by_category"] = {c: blind_block([r for r in A_h if r["kind"] == c]) for c in (*Y.KINDS, "grating")}
Bl["healthy_by_scenario"] = {sc: blind_block([r for r in B_h if r["scenario"] == sc]) for sc in Y.P["synthetic"]["set_B_scenarios"]}
in_dist = A_h + [r for r in B_h if r["scenario"] != "bead_lattice"]
Bl["C3_blind_in_distribution_healthy"] = blind_block(in_dist)
Bl["double_stationary_observable"] = {
    "n": len(A_do),
    "event_at_true_hypothesis": share(r["blind"]["true_hyp"]["event"] for r in A_do),
    "event_near_true_lag_any_dz": share(r["blind"]["true_hyp"]["event_any_dz_near_lag"] for r in A_do),
    "any_event": share(r["blind"]["any_event"] for r in A_do),
    "by_pitch": {str(p): share(r["blind"]["true_hyp"]["event_any_dz_near_lag"] for r in A_do if r["pitch"] == p) for p in (1.0, 5.0)},
    "median_event_lags": float(np.median([r["blind"]["n_event_lags"] for r in A_do]))}
Bl["blind_seconds_per_scan"] = {str(p): float(np.median([r["blind_seconds"] for r in sy if r["pitch"] == p])) for p in (1.0, 5.0)}

# ----------------------------------------------------------------------------- official train, blind grid (supplement)
def opt(name):
    try:
        return J(name)
    except FileNotFoundError:
        return None


tb = opt("stage9_train_blind.json")
if tb:
    TB = res["train_blind"] = {"pseudo_onsets_clean": tb["pseudo_onsets_clean"]}
    sc = tb["scans"]
    clean = [r for r in sc if r["class"] == 0]

    def clean_block(rows):
        runs = [x for r in rows for x in r["runs"]]
        return {"scans": len(rows), "runs_with_event": share(x["any_event"] for x in runs),
                "scans_with_event": share(any(x["any_event"] for x in r["runs"]) for r in rows),
                "median_event_lags_when_any": (float(np.median([x["n_event_lags"] for x in runs if x["any_event"]]))
                                               if any(x["any_event"] for x in runs) else None)}
    TB["clean"] = {"all": clean_block(clean),
                   "by_pitch": {str(p): clean_block([r for r in clean if r["pitch"] == p]) for p in (1.0, 5.0)},
                   "by_source": {s: clean_block([r for r in clean if (r["source"] == "analytic") == (s == "analytic")])
                                 for s in ("analytic", "real_derived")},
                   "by_category": {c: clean_block([r for r in clean if r["category"] == c]) for c in sorted({r["category"] for r in clean})}}
    TB["degraded"] = {}
    for cls in (1, 2, 3, 4):
        rows = [r for r in sc if r["class"] == cls]
        TB["degraded"][rows[0]["class_name"]] = {
            "scans": len(rows), "any_event": share(r["runs"][0]["any_event"] for r in rows),
            "by_pitch": {str(p): share(r["runs"][0]["any_event"] for r in rows if r["pitch"] == p) for p in (1.0, 5.0)},
            "median_event_lags_when_any": (float(np.median([r["runs"][0]["n_event_lags"] for r in rows if r["runs"][0]["any_event"]]))
                                           if any(r["runs"][0]["any_event"] for r in rows) else None)}
    dt = [r for r in sc if r["class"] == 3]
    dto = [r for r in dt if r["first_observable_line"] >= 0]
    TB["double_tip"] = {
        "observable": len(dto),
        "event_at_true_hypothesis": share(r["runs"][0]["true_hyp"]["event"] for r in dto),
        "event_near_true_lag_any_dz": share(r["runs"][0]["true_hyp"]["event_any_dz_near_lag"] for r in dto),
        "by_pitch": {str(p): share(r["runs"][0]["true_hyp"]["event_any_dz_near_lag"] for r in dto if r["pitch"] == p) for p in (1.0, 5.0)},
        "any_event": share(r["runs"][0]["any_event"] for r in dto),
        "unobservable_any_event": share(r["runs"][0]["any_event"] for r in dt if r["first_observable_line"] < 0),
        "per_scan": [{"scan_id": r["scan_id"], "pitch": r["pitch"], "category": r["category"],
                      "observable": r["first_observable_line"] >= 0, "n_event_lags": r["runs"][0]["n_event_lags"],
                      "event_lags_near_true": r["runs"][0].get("event_lags_near_true"),
                      **{k: r["runs"][0]["true_hyp"][k] for k in ("ratio", "control", "pre_viol", "event", "event_any_dz_near_lag", "lag_error_px")}}
                     for r in dt]}

# ----------------------------------------------------------------------------- diagnosis (exploratory): groups, not pixels
dg = opt("stage9_diagnose.json")
BINS = ((1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 10 ** 9))
bin_name = lambda b: f"{b[0]}" if b[0] == b[1] else (f"{b[0]}+" if b[1] > 10 ** 6 else f"{b[0]}–{b[1]}")
if dg:
    G = res["diagnosis"] = {"note": dg["note"]}
    n_hyp = {1.0: 1236 * 7, 5.0: 196 * 7}
    # healthy tip, stationary synthetic surfaces, thinned lag grid
    hyp = [dict(t, kind=s["kind"], pitch=s["pitch"], scene=s["scene_id"]) for s in dg["synth_A"] for t in s["healthy"]["thin"]]
    inf = [h for h in hyp if h["pixel_ratio"] is not None]
    G["healthy_thin_grid"] = {"hypotheses": len(hyp), "informative": len(inf),
                              "pixel_ratio_below_0.2": share(h["pixel_ratio"] < THR for h in inf), "by_groups_pre": {}, "by_category_pitch": {}}
    for b in BINS:
        sel = [h for h in inf if b[0] <= h["groups_pre"] <= b[1]]
        G["healthy_thin_grid"]["by_groups_pre"][bin_name(b)] = {
            "pixel_ratio_below_0.2": share(h["pixel_ratio"] < THR for h in sel),
            "no_group_after": share(h["groups_post"] == 0 for h in sel),
            "null_probability_no_group_after": float(np.mean([(1 - h["f_post"]) ** h["groups_pre"] for h in sel])) if sel else None}
    for kind in (*Y.KINDS, "grating"):
        for p in (1.0, 5.0):
            sel = [h for h in inf if h["kind"] == kind and h["pitch"] == p]
            pv = [h["p_binomial_lower"] for h in hyp if h["kind"] == kind and h["pitch"] == p and h["p_binomial_lower"] is not None]
            G["healthy_thin_grid"]["by_category_pitch"][f"{kind}_{p:.0f}nm"] = {
                "informative": len(sel), "median_groups_pre": float(np.median([h["groups_pre"] for h in sel])) if sel else None,
                "pixel_ratio_below_0.2": share(h["pixel_ratio"] < THR for h in sel),
                "binomial_p_below_0.05": share(x < 0.05 for x in pv), "binomial_p_below_0.001": share(x < 0.001 for x in pv)}
    pv_all = [h["p_binomial_lower"] for h in hyp if h["p_binomial_lower"] is not None]
    G["healthy_thin_grid"]["binomial_null_calibration"] = {"p_below_0.05": share(x < 0.05 for x in pv_all),
                                                           "p_below_0.01": share(x < 0.01 for x in pv_all),
                                                           "p_below_0.001": share(x < 0.001 for x in pv_all)}
    # double tips at the true lag
    obs_ids = {r["scene_id"] for r in A_do}

    def dt_block(rows, key=lambda r: r["double"]):
        rows = list(rows)
        g = [key(r)["groups_pre"] for r in rows]
        pvals = [key(r)["p_binomial_lower"] for r in rows]
        return {"n": len(rows), "groups_pre": q(g),
                "groups_pre_bins": {bin_name(b): int(sum(b[0] <= x <= b[1] for x in g)) for b in ((0, 0), *BINS)},
                "groups_post_zero": share(key(r)["groups_post"] == 0 for r in rows),
                "p_below_0.05": share(x is not None and x < 0.05 for x in pvals),
                "p_below_bonferroni": share(x is not None and x < 0.05 / n_hyp[r["pitch"]] for x, r in zip(pvals, rows))}
    tro = [r for r in dg["train"] if r["observable"]]
    G["train_double_true_lag"] = dt_block(tro)
    G["train_double_true_lag_by_pitch"] = {str(p): dt_block([r for r in tro if r["pitch"] == p]) for p in (1.0, 5.0)}
    syo = [r for r in dg["synth_A"] if r["scene_id"] in obs_ids]
    G["synth_double_true_lag"] = dt_block(syo, key=lambda r: r["double"]["true"])
    G["synth_double_true_lag_by_pitch"] = {str(p): dt_block([r for r in syo if r["pitch"] == p], key=lambda r: r["double"]["true"]) for p in (1.0, 5.0)}
    tw_ = [r for r in tro if "twin" in r]
    G["train_twin_rows_until_k_groups"] = {
        str(k): {"reached": share(r["twin_rows_to_k_groups"][str(k)] is not None for r in tw_),
                 "rows": q([r["twin_rows_to_k_groups"][str(k)] for r in tw_ if r["twin_rows_to_k_groups"][str(k)] is not None])}
        for k in (1, 3, 5, 10)}
    G["train_per_scan"] = [{"scan_id": r["scan_id"], "pitch": r["pitch"], "category": r["category"], "observable": r["observable"],
                            "onset": r["onset"], "groups_pre": r["double"]["groups_pre"], "groups_post": r["double"]["groups_post"],
                            "p_binomial_lower": r["double"]["p_binomial_lower"],
                            "twin_groups_post": r.get("twin", {}).get("groups_post"),
                            "twin_rows_to_k_groups": r.get("twin_rows_to_k_groups")} for r in dg["train"]]

# ----------------------------------------------------------------------------- criteria
c1 = T["all_observable"]["sound"]["C1_true_ratio_below_0.2"]
c2o = T["all_observable"]["sound"]["C2_original_control_within_30pct"]
c2r = T["all_observable"]["sound"]["C2_revised_control_at_least_0.7"]
c3m = S["set_A"]["C3_matched_healthy_events_at_true_lag"]
c3b = Bl["C3_blind_in_distribution_healthy"]["any_event"]
res["criteria"] = {
    "C1": {"value": c1, "threshold": ">= 0.70", "pass": c1["share"] >= 0.70},
    "C1_synthetic_set_A": {"value": S["set_A"]["double_observable"]["sound"]["C1_true_ratio_below_0.2"],
                           "pass": S["set_A"]["double_observable"]["sound"]["C1_true_ratio_below_0.2"]["share"] >= 0.70},
    "C2_original": {"value": c2o, "threshold": ">= 0.70", "pass": c2o["share"] >= 0.70},
    "C2_revised": {"value": c2r, "threshold": ">= 0.70", "pass": c2r["share"] >= 0.70},
    "C3_matched": {"value": c3m, "threshold": "<= 0.05", "pass": c3m["share"] <= 0.05},
    "C3_blind": {"value": c3b, "threshold": "<= 0.05", "pass": c3b["share"] <= 0.05},
}
res["math_check"] = J("stage9_math_check.json")["summary"]
try:
    res["causal_cost"] = J("stage9_causal_cost.json")["scans"]
except FileNotFoundError:
    res["causal_cost"] = None
C.dump(C.REPORTS / "stage9_results.json", res)

# ----------------------------------------------------------------------------- tables
f = lambda v, d=2: "n/a" if v is None else f"{v:.{d}f}"
sh = lambda s: "n/a" if not s or s["n"] == 0 else f"{s['k']}/{s['n']}"
L = ["# Stage 9 tables (generated by scripts/stage9_report.py)", "",
     "## Official TRAIN double tips, oracle lag, sound statistic", "",
     "| Scan | Pitch | Sample | Observability | Lag (nm) | dz (nm) | eps (nm) | Pre-onset violations | Post-onset violations | Post/pre at true lag | Post/pre at control lags (median) | Healthy twin: true lag | Healthy twin: controls |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in tr:
    o = r["observed"]["sound"]
    t = r.get("twin", {}).get("sound")
    L.append(f"| {r['scan_id'][-3:]} | {r['pitch']:.0f} | {r['category']} ({r['source']}) | {r['strength']}, max D {r['max_abs_D_nm']:.1f} | "
             f"{r['lag_nm']:.1f} | {r['dz']:.2f} | {r['eps']:.2f} | {o['true']['pre_viol']:.0f} | {o['true']['post_viol']:.0f} | "
             f"{f(o['true']['ratio'], 3)} | {f(o['control_summary_ratio'])} | {f(t['true']['ratio']) if t else '–'} | "
             f"{f(t['control_summary_ratio']) if t else '–'} |")
L += ["", "## Criterion 1 by stratum (official TRAIN, observable scans)", "",
      "| Stratum | Scans | True-lag ratio < 0.2 | True lag uninformative | Control ratio within ±30 % | Control ratio ≥ 0.7 |", "|---|---|---|---|---|---|"]
for name, c in ([("all, sound", T["all_observable"]["sound"]), ("all, naive (review, all pixels)", T["all_observable"]["naive"]),
                 ("all, maxima (review, peaks)", T["all_observable"]["maxima"]), ("all, oracle radius", T["all_observable"]["oracle_R"])]
                + [(f"{p} nm/px", T["by_pitch"][p]) for p in ("1.0", "5.0")]
                + [(s, T["by_strength"][s]) for s in ("weak", "strong")] + [(c, T["by_category"][c]) for c in cats]):
    L.append(f"| {name} | {c['C1_true_ratio_below_0.2']['n']} | {sh(c['C1_true_ratio_below_0.2'])} | {sh(c['true_lag_uninformative'])} | "
             f"{sh(c['C2_original_control_within_30pct'])} | {sh(c['C2_revised_control_at_least_0.7'])} |")
L += ["", "## Synthetic Set A (stationary surfaces), oracle lag, sound statistic", "",
      "| Stratum | Observable double tips | True-lag ratio < 0.2 | Uninformative | Event at true lag |", "|---|---|---|---|---|"]
SA = S["set_A"]
rowsA = [("all", A_do)] + [(f"{p:.0f} nm/px", [r for r in A_do if r["pitch"] == p]) for p in (1.0, 5.0)] \
    + [(s, [r for r in A_do if r["observability"]["strength"] == s]) for s in ("weak", "strong")] \
    + [(c, [r for r in A_do if r["kind"] == c]) for c in (*Y.KINDS, "grating")]
for name, rows in rowsA:
    c = crit(rows, block="oracle")
    L.append(f"| {name} | {len(rows)} | {sh(c['C1_true_ratio_below_0.2'])} | {sh(c['true_lag_uninformative'])} | {sh(share(event_at_true(r) for r in rows))} |")
L += ["", "## Blind grid: scans with at least one event (pre-declared rule)", "",
      "| Scans | Tip | n | Any event | Median number of event lags |", "|---|---|---|---|---|"]
L.append(f"| Set A stationary | healthy | {len(A_h)} | {sh(Bl['healthy_stationary']['any_event'])} | {f(Bl['healthy_stationary']['median_event_lags'], 0)} |")
L.append(f"| Set A stationary, observable | double | {len(A_do)} | {sh(Bl['double_stationary_observable']['any_event'])} | {f(Bl['double_stationary_observable']['median_event_lags'], 0)} |")
for sc in Y.P["synthetic"]["set_B_scenarios"]:
    h = Bl["healthy_by_scenario"][sc]
    d = blind_block([r for r in B_d if r["scenario"] == sc])
    L.append(f"| Set B {sc} | healthy | {h['n']} | {sh(h['any_event'])} | {f(h['median_event_lags'], 0)} |")
    L.append(f"| Set B {sc} | double | {d['n']} | {sh(d['any_event'])} | {f(d['median_event_lags'], 0)} |")
(C.REPORTS / "stage9_tables.md").write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- figures
def style(ax):
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=SUB, labelsize=8)


plt.rcParams.update({"font.size": 9, "axes.edgecolor": SUB, "axes.labelcolor": INK, "text.color": INK})
FLOOR = 1e-3                                             # ratios of zero are drawn at this floor

# Fig 1: official train, true lag vs control lags vs healthy twin
order = sorted(obs, key=lambda r: (r["category"], r["pitch"], r["scan_id"]))
fig, ax = plt.subplots(figsize=(11, 4.6))
for i, r in enumerate(order):
    o = r["observed"]["sound"]
    for c in o["control_ratios"]:
        if c is not None:
            ax.scatter(i, max(c, FLOOR), s=10, color=ORANGE, alpha=0.35, zorder=2, linewidths=0)
    if o["control_summary_ratio"] is not None:
        ax.scatter(i, max(o["control_summary_ratio"], FLOOR), s=46, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3)
    t = o["true"]["ratio"]
    if t is not None:
        ax.scatter(i, max(t, FLOOR), s=58, color=BLUE, marker="D", edgecolor="white", linewidth=1.2, zorder=4)
    else:
        ax.text(i, FLOOR * 1.25, "no pre-onset\nviolations", rotation=90, ha="center", va="bottom", fontsize=7, color=SUB)
    tw_ = r.get("twin", {}).get("sound", {}).get("true", {}).get("ratio")
    if tw_ is not None:
        ax.scatter(i, max(tw_, FLOOR), s=40, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=3)
ax.axhline(THR, color=SUB, lw=1, ls=(0, (4, 3)))
ax.text(len(order) - 0.4, THR * 1.12, "criterion 1: 0.2", ha="right", fontsize=8, color=SUB)
ax.set_yscale("log")
ax.set_ylim(FLOOR * 0.7, 60)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([f"{r['scan_id'][-3:]}\n{r['category'][:9]}\n{r['pitch']:.0f} nm" for r in order], fontsize=7)
ax.set_ylabel("violation rate after onset / before onset")
ax.set_title("Official training double tips (26 observable): the true lag collapses, control lags do not", loc="left", fontsize=10)
style(ax)
h = [plt.Line2D([], [], marker="D", ls="", color=BLUE, markeredgecolor="white", markersize=8, label="double tip, true lag (zero drawn at 0.001)"),
     plt.Line2D([], [], marker="o", ls="", color=ORANGE, markeredgecolor="white", markersize=8, label="double tip, control lags (median; small dots: each lag)"),
     plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", color=INK, markersize=7, label="healthy-tip twin, true lag")]
ax.legend(handles=h, loc="upper left", frameon=False, fontsize=8, ncol=3)
fig.tight_layout()
fig.savefig(C.FIGURES / "stage9_train_true_vs_control.png", dpi=160)
plt.close(fig)

# Fig 2: violation rate against row for four training scans (double tip and healthy twin)
pick = [s for s in ("scan_train_070", "scan_train_097", "scan_train_072", "scan_train_129") if (C.RUNS / "train_oracle" / f"{s}.npz").exists()]
fig, axes = plt.subplots(len(pick), 1, figsize=(10, 2.1 * len(pick)), sharex=True)
byid = {r["scan_id"]: r for r in tr}
for ax, sid in zip(np.atleast_1d(axes), pick):
    z = np.load(C.RUNS / "train_oracle" / f"{sid}.npz")
    r = byid[sid]
    W = 16

    def smooth(cnt, tot):
        k = np.ones(W)
        return np.convolve(cnt, k, "same") / np.maximum(np.convolve(tot, k, "same"), 1)
    ax.plot(smooth(z["sound_ctrl_cnt"], z["sound_ctrl_tot"]) * 100, color=ORANGE, lw=1.6, label="double tip, control lags")
    if "twin_sound_true_cnt" in z:
        ax.plot(smooth(z["twin_sound_true_cnt"], z["twin_sound_true_tot"]) * 100, color=INK, lw=1.2, ls=(0, (3, 2)), label="healthy twin, true lag")
    ax.plot(smooth(z["sound_true_cnt"], z["sound_true_tot"]) * 100, color=BLUE, lw=2, label="double tip, true lag")
    ax.axvline(r["onset"], color=SUB, lw=1, ls=(0, (4, 3)))
    ax.set_ylabel("violating pixels (%)", fontsize=8)
    ax.set_title(f"{sid[-3:]}: {r['category']}, {r['pitch']:.0f} nm/px, lag ({r['du']}, {r['dv']}) px, dz {r['dz']:.2f} nm, onset row {r['onset']}",
                 loc="left", fontsize=9)
    style(ax)
np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
np.atleast_1d(axes)[-1].set_xlabel("scan row (16-row running mean; dashed line: labelled onset)")
fig.tight_layout()
fig.savefig(C.FIGURES / "stage9_rate_vs_row.png", dpi=160)
plt.close(fig)

# Fig 3: synthetic Set A, lag contrast (true-lag ratio / control ratio) for double tips and their healthy twins
fig, ax = plt.subplots(figsize=(9.5, 4.2))
cats_a = (*Y.KINDS, "grating")
rng = np.random.default_rng(0)
for ci, c in enumerate(cats_a):
    for rows, col, off, mk in ((A_h, INK, -0.17, "o"), (A_d, BLUE, 0.17, "D")):
        for r in rows:
            if r["kind"] != c:
                continue
            x = contrast(r, "oracle")
            if x is None:
                continue
            face = col if (rows is A_h or isobs(r)) else "none"
            ax.scatter(ci + off + rng.uniform(-0.1, 0.1), max(x, FLOOR), s=30, marker=mk, facecolor=face if rows is A_d else "none",
                       edgecolor=col, linewidth=1.1, zorder=3, alpha=0.9)
ax.axhline(1, color=SUB, lw=1)
ax.set_yscale("log")
ax.set_ylim(FLOOR * 0.7, 30)
ax.set_xticks(range(len(cats_a)))
ax.set_xticklabels([c.replace("_", " ") for c in cats_a])
ax.set_ylabel("lag contrast: true-lag ratio / control-lag ratio")
ax.set_title("Synthetic matched pairs: the same lag on the same surface, healthy tip (circles) vs double tip (diamonds)", loc="left", fontsize=10)
style(ax)
h = [plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", color=INK, markersize=7, label="healthy-tip twin"),
     plt.Line2D([], [], marker="D", ls="", color=BLUE, markersize=7, label="double tip, observable (zero drawn at 0.001)"),
     plt.Line2D([], [], marker="D", ls="", markerfacecolor="none", color=BLUE, markersize=7, label="double tip, unobservable")]
ax.legend(handles=h, loc="upper right", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(C.FIGURES / "stage9_synth_contrast.png", dpi=160)
plt.close(fig)

# Fig 4: blind grid, share of scans with at least one event
labels, hv, dv_ = [], [], []
labels.append("stationary"); hv.append(Bl["healthy_stationary"]["any_event"]); dv_.append(blind_block(A_d)["any_event"])
for sc in Y.P["synthetic"]["set_B_scenarios"]:
    labels.append(sc.replace("_", " ")); hv.append(Bl["healthy_by_scenario"][sc]["any_event"])
    dv_.append(blind_block([r for r in B_d if r["scenario"] == sc])["any_event"])
fig, ax = plt.subplots(figsize=(9.5, 4))
x = np.arange(len(labels))
for vals, col, off, name in ((hv, ORANGE, -0.2, "healthy tip"), (dv_, BLUE, 0.2, "double tip")):
    ax.bar(x + off, [100 * v["share"] for v in vals], 0.36, color=col, zorder=3, label=name)
    for xi, v in zip(x + off, vals):
        ax.text(xi, 100 * v["share"] + 2, f"{v['k']}/{v['n']}", ha="center", fontsize=8, color=INK)
ax.axhline(5, color=SUB, lw=1, ls=(0, (4, 3)))
ax.text(len(labels) - 0.5, 7, "5 %", ha="right", fontsize=8, color=SUB)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 118)
ax.set_ylabel("scans with at least one event (%)")
ax.set_title("Blind grid with the known change row: which scans show lag-specific evidence", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
style(ax)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(C.FIGURES / "stage9_blind_events.png", dpi=160)
plt.close(fig)

# Fig 5: tolerance to lag and dz error
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for p, col, mk in (("1.0", BLUE, "o"), ("5.0", ORANGE, "s")):
    d = T["tolerance"].get(p, {})
    lag_err = {1: [], 2: [], 3: []}
    for k, v in d.items():
        if k.startswith("lag"):
            e = max(abs(int(t)) for t in k[3:].split(","))
            lag_err[e].append(v["median"])
    axes[0].plot([0, 1, 2, 3], [0] + [float(np.mean(lag_err[e])) for e in (1, 2, 3)], color=col, marker=mk, lw=2, label=f"{float(p):.0f} nm/px")
    dz = sorted((float(k[2:]), v["median"]) for k, v in d.items() if k.startswith("dz"))
    xs = [z for z, _ in dz if z < 0] + [0.0] + [z for z, _ in dz if z > 0]
    ys = [m for z, m in dz if z < 0] + [0.0] + [m for z, m in dz if z > 0]
    axes[1].plot(xs, ys, color=col, marker=mk, lw=2, label=f"{float(p):.0f} nm/px")
for ax, xl in zip(axes, ("lag error (pixels)", "dz error (nm)")):
    ax.axhline(THR, color=SUB, lw=1, ls=(0, (4, 3)))
    ax.set_xlabel(xl)
    style(ax)
axes[0].set_ylabel("median post/pre ratio at the perturbed hypothesis")
axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("How exact must the hypothesis be? (official training scans)", loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(C.FIGURES / "stage9_tolerance.png", dpi=160)
plt.close(fig)

# Fig 6: lag-space maps (post/pre ratio, best dz) for a double tip, its healthy twin and a healthy sample change
def lag_map(tag):
    z = np.load(C.RUNS / "synth" / f"{tag}.npz")
    lags = [tuple(x) for x in z["lags"]]
    pitch = 1.0 if max(abs(l[0]) for l in lags) > 8 else 5.0
    r, cs, ev = Y.blind_events(z["pre_v"], z["pre_t"], z["post_v"], z["post_t"], lags, pitch)
    with np.errstate(all="ignore"):
        best = np.nanmin(r, axis=1)
    return lags, best, ev.any(axis=1)


def choose(rows, cond):
    for r in rows:
        if cond(r):
            return r
    return None


ex_d = choose(A_d, lambda r: r["pitch"] == 5.0 and r["kind"] == "beads" and isobs(r) and r["blind"]["true_hyp"]["event"])
ex_s = choose(B_h, lambda r: r["pitch"] == 5.0 and r["scenario"] == "to_grating")
ex_l = choose(B_h, lambda r: r["pitch"] == 5.0 and r["scenario"] == "bead_lattice")
panels = [(ex_d, "double", "double tip on beads"), (ex_d, "healthy", "its healthy-tip twin"),
          (ex_s, "healthy", "healthy tip, sample\nturns into a grating"), (ex_l, "healthy", "healthy tip, beads\nturn into a lattice")]
panels = [p for p in panels if p[0] is not None]
if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.7))
    for ax, (r, tip, title) in zip(np.atleast_1d(axes), panels):
        lags, best, ev = lag_map(f"{r['scene_id']}_{tip}")
        L_ = np.array(lags)
        img = np.full((17, 17), np.nan)
        img[L_[:, 1] + 8, L_[:, 0] + 8] = np.log10(np.clip(best, 1e-2, 1e2))
        cmap = plt.get_cmap("RdBu").copy()
        cmap.set_bad("#d9d9d9")
        im = ax.imshow(np.ma.masked_invalid(img), origin="lower", extent=(-8.5, 8.5, -8.5, 8.5), cmap=cmap, vmin=-2, vmax=2)
        ax.scatter(L_[ev, 0], L_[ev, 1], s=22, facecolor="none", edgecolor=INK, linewidth=1.0)
        if tip == "double" or title.startswith("its"):
            ax.scatter([r["du"]], [r["dv"]], marker="+", s=90, color=INK, linewidth=1.4)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlabel("du (pixels)")
        ax.tick_params(colors=SUB, labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel("dv (pixels)")
    cb = fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), shrink=0.8, pad=0.02)
    cb.set_label("log10 of post/pre violation ratio (smallest over dz)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Lag space at 5 nm/px (grey: no pre-onset violations; circles: events; cross: true lag)", x=0.01, ha="left", fontsize=10)
    fig.savefig(C.FIGURES / "stage9_lag_maps.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

print(json.dumps(res["criteria"], indent=1))
