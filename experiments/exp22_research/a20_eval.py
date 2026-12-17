"""A20 evaluation (prereg 50eaf03), official evaluation.metrics throughout. Reads a20_stream_{synthG,obsG}.npz only.
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/a20_eval.py"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED; SEED = 2026121722; N = 1024
ARMS = ("CN1", "V1", "V2", "V1s", "V2s")
TAU_OF = {"CN1": "CN1", "V1": "V1", "V2": "V2", "V1s": "V1", "V2s": "V2"}   # safety scores use their model's V threshold
COL = {"CN1": "p", "V1": "V1", "V2": "V2", "V1s": "V1s", "V2s": "V2s"}


def load(name):
    man = {m["scan_id"]: m for m in json.loads((DP / "synth" / name / f"manifest_{name}.json").read_text())}
    a = dict(np.load(DP / "exp22" / f"a20_stream_{name}.npz"))
    es = [man[str(s)] for s in a["ids"]]
    return es, a


def first(x):
    h = np.flatnonzero(x); return int(h[0]) if h.size else -1


def records(es, a, arm, idx):
    return [dict(scan_id=es[i]["scan_id"], degradation_class=es[i]["degradation_class"], onset_line=es[i]["onset_line"], n_lines=N,
                 p_deg=a[COL[arm]][i], final_class_probs=a["q_final"][i]) for i in idx]


def boot(d):
    d = np.asarray(d, float); rng = np.random.default_rng(SEED)
    bs = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(4000)])
    return round(float(d.mean()), 3), [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def main():
    es, a = load("synthG"); eo, b = load("obsG")
    clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]; deg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
    halves = [clean[0::2], clean[1::2]]
    peaks = {arm: a[COL[arm]].max(1) for arm in ARMS}
    out = dict(n_synthG=len(es), n_clean=len(clean), n_degraded=len(deg), n_obsG=len(eo), primary={}, secondary={}, obsG={}, paired={})
    lat_deg = {}
    hidx = [i for i, e in enumerate(eo) if e["scenario"] in ("S1", "S2", "S3")]
    s46 = [i for i, e in enumerate(eo) if e["scenario"] in ("S4", "S5", "S6")]
    s0 = [i for i, e in enumerate(eo) if e["scenario"] == "S0"]
    for arm in ARMS:
        folds, L, obs = [], [], []
        for f in (0, 1):
            cal, held = halves[f], halves[1 - f]
            tau = metrics.calibrate_threshold([float(peaks[TAU_OF[arm]][i]) for i in cal], 0.05)
            r = metrics.score_scans(records(es, a, arm, deg + held), tau, 0.05)
            folds.append(dict(tau=tau, far_heldout=r["false_alarm_rate_clean"], mean=r["latency_lines"]["mean"], median=r["latency_lines"]["median"],
                              outcomes=r["trigger_outcomes_degraded"], macro_f1=r["macro_f1"]))
            L.append(np.array([metrics.latency(first(a[COL[arm]][i] >= tau), es[i]["onset_line"], N)[0] for i in deg], float))
            pb = b[COL[arm]].max(1)
            ro = metrics.score_scans(records(eo, b, arm, s46 + s0), tau, 0.05)
            obs.append(dict(healthy_S1_S3=int(sum(pb[i] >= tau for i in hidx)),
                            by_scenario={s: int(sum(pb[i] >= tau for i in hidx if eo[i]["scenario"] == s)) for s in ("S1", "S2", "S3")},
                            S0_alarms=int(sum(pb[i] >= tau for i in s0)), S4_S6_valid=ro["trigger_outcomes_degraded"]["valid"],
                            S4_S6_mean_latency=ro["latency_lines"]["mean"]))
        lat_deg[arm] = (L[0] + L[1]) / 2
        avg = lambda k: float(np.mean([x[k] for x in folds]))  # noqa: E731
        out["primary"][arm] = dict(mean_latency=round(float(lat_deg[arm].mean()), 2), median_latency=float(np.median(lat_deg[arm])),
                                   far_heldout=round(avg("far_heldout"), 4), macro_f1=round(avg("macro_f1"), 4),
                                   valid=avg_o(folds, "valid"), premature=avg_o(folds, "premature"), missed=avg_o(folds, "missed"),
                                   by_class={c: round(float(lat_deg[arm][[j for j, i in enumerate(deg) if es[i]["degradation_class"] == c]].mean()), 1) for c in (1, 2, 3, 4)},
                                   by_pitch={p: round(float(lat_deg[arm][[j for j, i in enumerate(deg) if es[i]["pixel_size_nm"] == p]].mean()), 1) for p in (1.0, 5.0)},
                                   folds=folds)
        out["obsG"][arm] = dict(healthy_S1_S3=float(np.mean([o["healthy_S1_S3"] for o in obs])), S0_alarms=float(np.mean([o["S0_alarms"] for o in obs])),
                                S4_S6_valid=float(np.mean([o["S4_S6_valid"] for o in obs])), S4_S6_mean_latency=round(float(np.mean([o["S4_S6_mean_latency"] for o in obs])), 2),
                                folds=obs)
        # secondary: tau from all 200 clean (A12 protocol) and strict
        for nm, far in (("all200_5pct", 0.05), ("strict", 0.0)):
            pk = [float(peaks[TAU_OF[arm]][i]) for i in clean]
            tau = metrics.calibrate_threshold(pk, 0.05) if far else float(np.nextafter(max(pk), np.inf))
            r = metrics.score_scans(records(es, a, arm, deg + clean), tau, 0.05)
            out["secondary"].setdefault(nm, {})[arm] = dict(tau=tau, mean=r["latency_lines"]["mean"], outcomes=r["trigger_outcomes_degraded"],
                                                            clean_alarms=int(round(r["false_alarm_rate_clean"] * len(clean))), macro_f1=round(r["macro_f1"], 4))
    for arm in ARMS[1:]:
        d = lat_deg[arm] - lat_deg["CN1"]
        out["paired"][arm] = dict(delta=boot(d), better_tied_worse=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())])
    P, O = out["primary"], out["obsG"]
    out["reproduction"] = {}
    for arm in ("V1", "V2"):
        c = dict(latency_lower_ci_upper_lt0=bool(out["paired"][arm]["delta"][1][1] < 0),
                 far_heldout_le_CN1_plus_2p5pp=bool(P[arm]["far_heldout"] <= P["CN1"]["far_heldout"] + 0.025),
                 obs_healthy_le_CN1_plus_3=bool(O[arm]["healthy_S1_S3"] <= O["CN1"]["healthy_S1_S3"] + 3))
        c["reproduces"] = all(c.values()); out["reproduction"][arm] = c
    for arm in ("V1s", "V2s"):
        c = dict(fewer_obs_healthy=bool(O[arm]["healthy_S1_S3"] < O["CN1"]["healthy_S1_S3"]), fewer_premature=bool(P[arm]["premature"] < P["CN1"]["premature"]))
        c["reproduces_safety_claim"] = all(c.values()); out["reproduction"][arm] = c
    # runtime (detector + probes, per row)
    md, mp = np.concatenate([a["ms_det"].ravel(), b["ms_det"].ravel()]), np.concatenate([a["ms_probe"].ravel(), b["ms_probe"].ravel()])
    out["runtime_ms_per_row"] = dict(detector_median=float(np.median(md)), detector_p99=float(np.percentile(md, 99)), detector_max=float(md.max()),
                                     probes_both_median=float(np.median(mp)), probes_both_p99=float(np.percentile(mp, 99)), probes_both_max=float(mp.max()),
                                     note="8 parallel workers; probes timed separately on the same rows")
    out["seam40_diagnostic"] = seam_diag(es, a, eo, b, out)
    (paths.RESULTS / "metrics" / "exp22_a20_replication.json").write_text(json.dumps(out, indent=1, default=float))
    show = {k: out[k] for k in ("paired", "reproduction", "runtime_ms_per_row")}
    show["primary"] = {k: {kk: v[kk] for kk in ("mean_latency", "far_heldout", "premature", "missed", "macro_f1")} for k, v in P.items()}
    show["obsG"] = {k: {kk: v[kk] for kk in ("healthy_S1_S3", "S0_alarms", "S4_S6_valid")} for k, v in O.items()}
    print(json.dumps(show, indent=1, default=float))


def avg_o(folds, k):
    return float(np.mean([f["outcomes"][k] for f in folds]))


def seam_diag(es, a, eo, b, out):
    """Physical-driven weak events (<0.90, physical > prime) on healthy scans or pre-onset rows."""
    tau_all = out["secondary"]["all200_5pct"]["CN1"]["tau"]
    ev = []
    for setn, E, A in (("synthG", es, a), ("obsG", eo, b)):
        for i, e in enumerate(E):
            healthy = e["degradation_class"] == 0
            lim = N if healthy else max(e["onset_line"], 0)
            ph, pr = A["physical"][i][:lim], A["prime"][i][:lim]
            rows = np.flatnonzero((ph > 0) & (ph < 0.90) & (ph > pr))
            if rows.size == 0:
                continue
            seam_only = bool(all(A["R"][i][y] >= 40 and not A["dt1"][i][y] and not A["n1"][i][y] and A["g"][i][y] <= 2 for y in rows))
            trig = first(A["p"][i] >= tau_all)
            sets_trigger = bool(trig >= 0 and trig < lim and A["physical"][i][trig] > A["prime"][i][trig])
            ev.append(dict(set=setn, scan=e["scan_id"], healthy=healthy, cat=e["sample_category"], scen=e.get("scenario"), pitch=e["pixel_size_nm"],
                           n_rows=int(rows.size), max_score=float(ph[rows].max()), seam_only=seam_only, sets_first_CN1_trigger_at_tau_all=sets_trigger))
    tot = Counter((e["set"], e["cat"]) for e in ev)
    base = Counter(("synthG", e["sample_category"]) for e in es) + Counter(("obsG", e["sample_category"]) for e in eo)
    return dict(n_scans_with_events=len(ev), seam_only=sum(e["seam_only"] for e in ev), healthy_scans=sum(e["healthy"] for e in ev),
                set_first_trigger=sum(e["sets_first_CN1_trigger_at_tau_all"] for e in ev),
                by_set_category={f"{k[0]}:{k[1]}": f"{v}/{base[k]}" for k, v in sorted(tot.items())},
                by_scenario=dict(Counter(e["scen"] for e in ev if e["set"] == "obsG")), by_pitch=dict(Counter(e["pitch"] for e in ev)),
                events=ev)


if __name__ == "__main__":
    main()
