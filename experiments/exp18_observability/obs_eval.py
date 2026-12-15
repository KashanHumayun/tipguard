"""EXP18 stage 2: evaluate detectors on the fresh observability scenarios (obsTest, S0-S6).

  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/obs_eval.py [names...]

Detectors (frozen; each = one LLR stream, a bag = mean of member LLRs; k as stored or chosen on synthA):
  exp09, exp10_hard, exp14_switch, bag9 (exp19), and bagD (exp18 variant D, if its models exist).
Two thresholds, both from data never used for training and not from official val:
  tau_synthA  = official calibrate_threshold on the 20 synthA clean peaks (allows 1)
  tau_offtrain = official calibrate_threshold on the 30 official-train clean peaks (allows 1)
Per scenario: healthy-tip alarm rate (S0-S3) or valid/premature/missed + mean latency (S4-S6, all and observable only).
Paired comparisons vs exp10_hard: exact McNemar on alarm / valid-detection indicators.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import cusum_scores, llr_from_proba, to_p  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
FEATS = DP / "exp09" / "feats"
CLIP, S0 = 5.0, 10.0


def load(set_name):
    es = json.loads((FEATS / set_name / "_entries.json").read_text())
    X = {}
    for e in es:
        with np.load(FEATS / set_name / f"{e['scan_id']}.npz") as a:
            X[e["scan_id"]] = a["X"].astype(np.float64)
    return es, X


def members(name):
    if name == "exp09":
        o = pickle.loads((DP / "exp09/model_full.pkl").read_bytes()); return [(o["model"], o["params"]["prior"])], o["params"]["k"]
    if name == "exp10_hard":
        o = pickle.loads((DP / "exp10/model_exp10_n3000_hard.pkl").read_bytes()); return [(o["model"], o["params"]["prior"])], o["params"]["k"]
    if name == "exp14_switch":
        o = pickle.loads((DP / "exp14/model_exp14_hard_switch.pkl").read_bytes()); return [(o["model"], o["params"]["prior"])], o["params"]["k"]
    if name == "bag9":
        ms = [pickle.loads((DP / f"exp19/model_seed{s}.pkl").read_bytes()) for s in range(9)]
        return [(m["model"], m["prior"]) for m in ms], 0.0  # k = 0 chosen on synthA in exp19
    if name == "bagD":
        fs = sorted((DP / "exp18").glob("modelD_seed*.pkl"))
        ms = [pickle.loads(f.read_bytes()) for f in fs]
        return [(m["model"], m["prior"]) for m in ms], json.loads((DP / "exp18/bagD_k.json").read_text())["k"]
    raise KeyError(name)


def stream(mem, X_by, k):
    out = {}
    for s, X in X_by.items():
        llr = np.mean([llr_from_proba(m.predict_proba(X)[:, 1], prior) for m, prior in mem], axis=0)
        out[s] = to_p(cusum_scores(llr, k, CLIP), S0)
    return out


def outcomes(es, P, tau):
    r = {}
    for e in es:
        t = metrics.predicted_onset(P[e["scan_id"]], tau)
        if e["degradation_class"] == 0:
            r[e["scan_id"]] = dict(alarm=t >= 0)
        else:
            lat, o = metrics.latency(t, e["onset_line"], 1024)
            fo = e.get("first_observable_line")
            r[e["scan_id"]] = dict(lat=lat, out=o, observable=fo is not None and 0 <= fo < 1024)
    return r


def summarise(es, R):
    out = {}
    for sc in sorted({e["scenario"] for e in es}):
        ids = [e["scan_id"] for e in es if e["scenario"] == sc]
        rr = [R[i] for i in ids]
        if "alarm" in rr[0]:
            out[sc] = dict(n=len(rr), alarms=int(sum(x["alarm"] for x in rr)))
        else:
            ob = [x for x in rr if x["observable"]]
            out[sc] = dict(n=len(rr), valid=sum(x["out"] == "valid" for x in rr), premature=sum(x["out"] == "premature" for x in rr),
                           missed=sum(x["out"] == "missed" for x in rr), mean=float(np.mean([x["lat"] for x in rr])),
                           n_observable=len(ob), valid_observable=sum(x["out"] == "valid" for x in ob),
                           mean_observable=float(np.mean([x["lat"] for x in ob])) if ob else None)
    return out


def mcnemar(a, b):
    n01, n10 = int(sum((not x) and y for x, y in zip(a, b))), int(sum(x and (not y) for x, y in zip(a, b)))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(only_b=n01, only_a=n10, p=float(p))


def main():
    names = sys.argv[1:] or ["exp09", "exp10_hard", "exp14_switch", "bag9"]
    es_o, X_o = load("obsTest")
    es_a, X_a = load("synthA")
    es_t, X_t = load("train")
    res, raw = {}, {}
    for n in names:
        mem, k = members(n)
        Pa, Pt, Po = stream(mem, X_a, k), stream(mem, X_t, k), stream(mem, X_o, k)
        taus = dict(tau_synthA=metrics.calibrate_threshold([Pa[e["scan_id"]].max() for e in es_a if e["degradation_class"] == 0], 0.05),
                    tau_offtrain=metrics.calibrate_threshold([Pt[e["scan_id"]].max() for e in es_t if e["degradation_class"] == 0], 0.05))
        res[n] = {}
        for tn, tau in taus.items():
            R = outcomes(es_o, Po, tau)
            raw[(n, tn)] = R
            res[n][tn] = dict(tau=float(tau), scenarios=summarise(es_o, R))
            line = " ".join(f"{sc}:{v['alarms']}/{v['n']}" if "alarms" in v else
                            f"{sc}:{v['valid']}/{v['premature']}/{v['missed']} m{v['mean']:.0f} obs{v['valid_observable']}/{v['n_observable']}"
                            for sc, v in res[n][tn]["scenarios"].items())
            print(f"{n:12s} {tn:12s} tau {tau:.3f} | {line}", flush=True)
        np.savez_compressed(DP / "exp18" / f"pdeg_obsTest_{n}.npz", **{s: p.astype(np.float32) for s, p in Po.items()})
    ref = "exp10_hard"
    comp = {}
    if ref in names:
        for n in names:
            if n == ref:
                continue
            for tn in ("tau_synthA", "tau_offtrain"):
                A, B = raw[(ref, tn)], raw[(n, tn)]
                healthy = [e["scan_id"] for e in es_o if e["degradation_class"] == 0 and e["scenario"] != "S0"]
                deg = [e["scan_id"] for e in es_o if e["degradation_class"] > 0]
                comp[f"{n}|{tn}"] = dict(
                    healthy_S1_S3_alarm=mcnemar([A[i]["alarm"] for i in healthy], [B[i]["alarm"] for i in healthy]),
                    degraded_valid=mcnemar([A[i]["out"] == "valid" for i in deg], [B[i]["out"] == "valid" for i in deg]))
                print(n, tn, comp[f"{n}|{tn}"])
    out = paths.RESULTS / "metrics" / "exp18_obs_eval.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.setdefault("results", {}).update(res)
    prev.setdefault("paired_vs_exp10_hard", {}).update(comp)
    out.write_text(json.dumps(prev, indent=1, default=float))


if __name__ == "__main__":
    main()
