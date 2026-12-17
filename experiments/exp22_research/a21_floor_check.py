"""A21 (exploratory, not pre-registered): fresh check of GPT's 'Floor' rule from TipGuard_stability.zip
(zip sha d585f21d...). Floor = max(prime if prime >= 0.6396508465648582 else 0, physical). GPT fixed the floor
before synthG/obsG existed (92.5th pct of 400 old B/D/E healthy peaks). Same 2-fold held-out protocol as A20.
Reads only the cached A20 streams; frozen model untouched.
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/a21_floor_check.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a20_eval as E  # noqa: E402

FLOOR = 0.6396508465648582


def main():
    es, a = E.load("synthG"); eo, b = E.load("obsG")
    for A in (a, b):
        assert np.array_equal(np.maximum(A["prime"], A["physical"]), A["p"])
        A["Floor"] = np.maximum(np.where(A["prime"] >= FLOOR, A["prime"], 0.0), A["physical"])
    E.COL["Floor"] = "Floor"
    clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]; deg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]
    halves = [clean[0::2], clean[1::2]]
    hidx = [i for i, e in enumerate(eo) if e["scenario"] in ("S1", "S2", "S3")]
    s46 = [i for i, e in enumerate(eo) if e["scenario"] in ("S4", "S5", "S6")]
    s0 = [i for i, e in enumerate(eo) if e["scenario"] == "S0"]
    out, lat = {}, {}
    for arm in ("CN1", "Floor"):
        col = E.COL[arm]; pk = a[col].max(1); pb = b[col].max(1); folds = []; L = []
        for f in (0, 1):
            cal, held = halves[f], halves[1 - f]
            tau = E.metrics.calibrate_threshold([float(pk[i]) for i in cal], 0.05)
            r = E.metrics.score_scans(E.records(es, a, arm, deg + held), tau, 0.05)
            ro = E.metrics.score_scans(E.records(eo, b, arm, s46 + s0), tau, 0.05)
            L.append(np.array([E.metrics.latency(E.first(a[col][i] >= tau), es[i]["onset_line"], E.N)[0] for i in deg], float))
            folds.append(dict(tau=tau, n_cal_positive=int(sum(pk[i] > 0 for i in cal)), far_heldout=r["false_alarm_rate_clean"],
                              outcomes=r["trigger_outcomes_degraded"], macro_f1=r["macro_f1"],
                              obs_healthy=int(sum(pb[i] >= tau for i in hidx)), obs_S0=int(sum(pb[i] >= tau for i in s0)),
                              obs_S4_S6_valid=ro["trigger_outcomes_degraded"]["valid"]))
        lat[arm] = (L[0] + L[1]) / 2
        m = lambda k: float(np.mean([x[k] for x in folds]))  # noqa: E731
        mo = lambda k: float(np.mean([x["outcomes"][k] for x in folds]))  # noqa: E731
        out[arm] = dict(mean_latency=round(float(lat[arm].mean()), 2), far_heldout=m("far_heldout"), premature=mo("premature"),
                        missed=mo("missed"), valid=mo("valid"), macro_f1=round(m("macro_f1"), 4), obs_healthy_S1_S3=m("obs_healthy"),
                        obs_S0=m("obs_S0"), obs_S4_S6_valid=m("obs_S4_S6_valid"), folds=folds)
    d = lat["Floor"] - lat["CN1"]
    out["paired_Floor_minus_CN1"] = dict(delta=E.boot(d), better_tied_worse=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())])
    # GPT's own primary go criteria, transplanted: >=5 lines saved, CI upper < 0, no more premature, no more held-out clean alarms
    P = out
    out["gpt_primary_criteria"] = dict(saves_5=bool(-d.mean() >= 5), ci_upper_lt0=bool(out["paired_Floor_minus_CN1"]["delta"][1][1] < 0),
                                      premature_not_up=bool(P["Floor"]["premature"] <= P["CN1"]["premature"]),
                                      far_not_up=bool(P["Floor"]["far_heldout"] <= P["CN1"]["far_heldout"]))
    (E.paths.RESULTS / "metrics" / "exp22_a21_floor_check.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "folds"} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1, default=float))
    for arm in ("CN1", "Floor"):
        print(arm, [(round(x["tau"], 4), x["n_cal_positive"]) for x in out[arm]["folds"]])


if __name__ == "__main__":
    main()
