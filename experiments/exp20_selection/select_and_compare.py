"""EXP20: choose CUSUM k on synthB (pre-declared selection set), then compare candidates.

  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp20_selection/select_and_compare.py

Selection rule (unchanged from exp09/10, only the set changes): tau = official calibrate_threshold on the
synthB clean peaks (100 clean -> 5 may alarm); choose k in {0, 1, 2} with the lowest synthB mean latency;
ties -> fewer premature. Also reported: synthB at a strict tau (0 clean alarms), for information.
Candidates: exp10_hard (single), bag9 (exp19), bagD (exp18 variant D), exp14_switch (single).
Then, at the selected k: official CV (leaderboard tau, strict tau), obsTest (tau from official-train clean),
paired bagD vs bag9 (official, bootstrap) and McNemar on obsTest.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
import obs_eval as O  # noqa: E402
from gate import paired, strict_cv  # noqa: E402
from src import paths  # noqa: E402
from src.evaluation.cv_eval import _rows  # noqa: E402
from src.models.learned_detector import cusum_scores, llr_from_proba, to_p  # noqa: E402

metrics = O.metrics


def llr_stream(mem, X_by):
    return {s: np.mean([llr_from_proba(m.predict_proba(X)[:, 1], prior) for m, prior in mem], axis=0) for s, X in X_by.items()}


def P_of(L, k):
    return {s: to_p(cusum_scores(v, k, 5.0), 10.0) for s, v in L.items()}


def synth_score(es, P, strict=False):
    peaks = sorted((float(P[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0), reverse=True)
    tau = float(np.nextafter(peaks[0], np.inf)) if strict else metrics.calibrate_threshold(peaks, 0.05)
    lat, oc = [], {"valid": 0, "premature": 0, "missed": 0}
    for e in es:
        if e["degradation_class"] > 0:
            l, o = metrics.latency(metrics.predicted_onset(P[e["scan_id"]], tau), e["onset_line"], 1024)
            lat.append(l); oc[o] += 1
    return dict(tau=tau, mean=float(np.mean(lat)), **oc)


def main():
    es_b, X_b = O.load("synthB")
    assert len(es_b) == 500, len(es_b)
    es_t, X_t = O.load("train")
    es_o, X_o = O.load("obsTest")
    ents = {e["scan_id"]: e for e in es_t}
    out, keep = {}, {}
    for name in ("exp10_hard", "bag9", "bagD", "exp14_switch"):
        mem, _ = O.members(name)
        Lb, Lt, Lo = llr_stream(mem, X_b), llr_stream(mem, X_t), llr_stream(mem, X_o)
        sel = {k: synth_score(es_b, P_of(Lb, k)) for k in (0.0, 1.0, 2.0)}
        sel_strict = {k: synth_score(es_b, P_of(Lb, k), strict=True) for k in (0.0, 1.0, 2.0)}
        k = min(sel, key=lambda kk: (sel[kk]["mean"], sel[kk]["premature"]))
        Pt, Po = P_of(Lt, k), P_of(Lo, k)
        df = _rows(Pt, None); d, cl = df[df.cls > 0], df[df.cls == 0]
        lat_m1 = dict(zip(d.scan_id, d.latency.astype(float)))
        lat_s, st = strict_cv(Pt, ents)
        tau_off = metrics.calibrate_threshold([Pt[e["scan_id"]].max() for e in es_t if e["degradation_class"] == 0], 0.05)
        R = O.outcomes(es_o, Po, tau_off)
        out[name] = dict(selected_k=k, synthB=sel, synthB_strict=sel_strict,
                         official_m1=dict(mean=float(d.latency.mean()), median=float(d.latency.median()), n_fa=int(cl.false_alarm.sum()),
                                          valid=int((d.outcome == "valid").sum()), premature=int((d.outcome == "premature").sum()),
                                          missed=int((d.outcome == "missed").sum()),
                                          dbl_valid=int(((d.cls == 3) & (d.outcome == "valid")).sum()),
                                          by_pitch={str(p): float(g.latency.mean()) for p, g in d.groupby("pitch")}),
                         official_strict=st, obsTest=dict(tau=float(tau_off), scenarios=O.summarise(es_o, R)))
        keep[name] = (lat_m1, lat_s, R)
        print(f"{name:12s} synthB k0/1/2 = " + " / ".join(f"{sel[x]['mean']:.1f}" for x in (0.0, 1.0, 2.0)) +
              f"  -> k={k} | official LB FA {out[name]['official_m1']['n_fa']} {out[name]['official_m1']['valid']}/"
              f"{out[name]['official_m1']['premature']}/{out[name]['official_m1']['missed']} mean {out[name]['official_m1']['mean']:.1f} "
              f"| strict {st['mean']:.1f} | obsTest " + " ".join(
                  f"{sc}:{v['alarms']}" if "alarms" in v else f"{sc}:{v['valid']}/{v['premature']}/{v['missed']}"
                  for sc, v in out[name]["obsTest"]["scenarios"].items()), flush=True)
    comp = {}
    for a, b in (("bagD", "bag9"), ("bag9", "exp10_hard"), ("bagD", "exp10_hard"), ("exp14_switch", "bag9")):
        A, B = keep[a], keep[b]
        healthy = [e["scan_id"] for e in es_o if e["degradation_class"] == 0 and e["scenario"] != "S0"]
        deg = [e["scan_id"] for e in es_o if e["degradation_class"] > 0]
        comp[f"{a}-{b}"] = dict(official_m1=paired(A[0], B[0]), official_strict=paired(A[1], B[1]),
                                obs_healthy_alarm=O.mcnemar([B[2][i]["alarm"] for i in healthy], [A[2][i]["alarm"] for i in healthy]),
                                obs_degraded_valid=O.mcnemar([B[2][i]["out"] == "valid" for i in deg], [A[2][i]["out"] == "valid" for i in deg]),
                                obs_degraded_premature=O.mcnemar([B[2][i]["out"] == "premature" for i in deg], [A[2][i]["out"] == "premature" for i in deg]))
        print(f"{a} - {b}: {comp[f'{a}-{b}']}", flush=True)
    (paths.RESULTS / "metrics" / "exp20_selection.json").write_text(json.dumps(dict(candidates=out, paired=comp), indent=1, default=float))


if __name__ == "__main__":
    main()
