"""EXP18 stage 1: observability-aware evidence gating applied post hoc to the FROZEN exp10_hard model.
No retraining. Per-line LLR from the frozen model is modified before the CUSUM, using causal
informativeness indicators that are already model inputs (exp09 feature columns).

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/gate.py [--sets obsTest]

Variants (principle: failure to certify a sharp tip is not evidence of blunting):
  G0          none (must reproduce exp10_hard exactly)
  B_line      censor: positive LLR -> 0 on lines whose certificate is uninformative (nan)
  B_win{t}    censor: positive LLR -> 0 when the 16-line informative fraction inf_cert < t
  A_warm{n}   empty reference (ref_inf_cert < 0.2): positive LLR -> 0 until n lines after the first
              line with inf_cert >= 0.5 (a warm-up; the reference itself is NOT updated)
  AB{n}_{t}   A_warm{n} and B_win{t}
  V_veto{q}   one-sided absolute prior: positive LLR -> 0 on lines whose certificate (an UPPER bound
              on apex radius) is within the healthy-tip range: cert <= q-th percentile of healthy-tip
              certificates at that pitch (estimated on synthTrain clean scans, never on official data)
Selection: synthA only (tau from synthA clean; lowest mean latency, ties -> fewer premature).
Evaluation: official train with the shared CV harness (leaderboard tau m=1, strict m=0), paired vs G0.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.evaluation.cv_eval import _rows, evaluate, fold_of  # noqa: E402
from src.models.learned_detector import FEATURE_COLUMNS, cusum_scores, llr_from_proba, to_p  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

C = {n: i for i, n in enumerate(FEATURE_COLUMNS)}
FEATS = paths.DATA_PROCESSED / "exp09" / "feats"
OUT = paths.DATA_PROCESSED / "exp18"
OUT.mkdir(parents=True, exist_ok=True)
MET = paths.RESULTS / "metrics"
REF = 103


def load(set_name):
    es = json.loads((FEATS / set_name / "_entries.json").read_text())
    X = {}
    for e in es:
        with np.load(FEATS / set_name / f"{e['scan_id']}.npz") as a:
            X[e["scan_id"]] = a["X"].astype(np.float64)
    return es, X


def healthy_cert_quantiles(qs=(50, 75, 90)):
    es, X = load("synthTrain")
    out = {}
    for pitch in (1.0, 5.0):
        v = np.concatenate([np.exp(X[e["scan_id"]][REF:, C["log_cert"]]) for e in es
                            if e["degradation_class"] == 0 and float(e["pixel_size_nm"]) == pitch])
        v = v[np.isfinite(v)]
        out[pitch] = {q: float(np.percentile(v, q)) for q in qs}
    return out


def gate(llr, X, pitch, variant, hq):
    g = llr.copy()
    pos = g > 0
    cert = np.exp(X[:, C["log_cert"]])
    inf = X[:, C["inf_cert"]]
    mask = np.zeros_like(pos)
    kind, *par = variant.split(":")
    if kind in ("B_line",):
        mask |= ~np.isfinite(cert)
    if kind in ("B_win", "AB"):
        mask |= inf < float(par[-1])
    if kind in ("A_warm", "AB"):
        if X[REF, C["ref_inf_cert"]] < 0.2:
            hit = np.flatnonzero((np.arange(len(inf)) >= REF) & (inf >= 0.5))
            until = (hit[0] + int(par[0])) if hit.size else len(inf)
            mask[:until] = True
    if kind == "V_veto":
        mask |= np.isfinite(cert) & (cert <= hq[pitch][int(par[0])])
    g[pos & mask] = 0.0
    return g


def pdeg(llr_by, X_by, es, variant, hq, prm):
    return {e["scan_id"]: to_p(cusum_scores(gate(llr_by[e["scan_id"]], X_by[e["scan_id"]], float(e["pixel_size_nm"]), variant, hq),
                                            prm["k"], prm["clip"]), prm["s0"]) for e in es}


def score_synth(es, P):
    peaks = [float(P[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0]
    tau = metrics.calibrate_threshold(peaks, 0.05)
    recs = [dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"], n_lines=1024,
                 p_deg=P[e["scan_id"]], final_class_probs=np.array([0, .25, .25, .25, .25])) for e in es]
    r = metrics.score_scans(recs, tau)
    return dict(tau=tau, far=r["false_alarm_rate_clean"], mean=r["latency_lines"]["mean"], **r["trigger_outcomes_degraded"])


def strict_cv(P, ents):
    folds = fold_of()
    clean = {s for s, e in ents.items() if e["degradation_class"] == 0}
    taus = {f: float(np.nextafter(max(float(P[s].max()) for s, ff in folds.items() if ff != f and s in clean), np.inf)) for f in range(5)}
    lat, fa, outc = {}, 0, {"valid": 0, "premature": 0, "missed": 0}
    for s, e in ents.items():
        t = metrics.predicted_onset(P[s], taus[folds[s]])
        if s in clean:
            fa += t >= 0
        else:
            lat[s], o = metrics.latency(t, e["onset_line"], 1024)
            outc[o] += 1
    return lat, dict(n_fa=int(fa), mean=float(np.mean(list(lat.values()))), **outc)


def paired(a, b, seed=20261215):
    x = np.array([a[s] - b[s] for s in a])
    rng = np.random.default_rng(seed)
    bs = [rng.choice(x, x.size).mean() for _ in range(2000)]
    return float(x.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=[])
    a = ap.parse_args()
    obj = pickle.loads((paths.DATA_PROCESSED / "exp10" / "model_exp10_n3000_hard.pkl").read_bytes())
    model, prm = obj["model"], obj["params"]
    hq = healthy_cert_quantiles()
    print("healthy cert quantiles (nm):", hq, flush=True)

    def llr_of(X_by):
        return {s: llr_from_proba(model.predict_proba(X)[:, 1], prm["prior"]) for s, X in X_by.items()}

    es_a, X_a = load("synthA"); L_a = llr_of(X_a)
    es_t, X_t = load("train"); L_t = llr_of(X_t)
    ents = {e["scan_id"]: e for e in es_t}

    variants = (["G0:", "B_line:"] + [f"B_win:{t}" for t in (0.25, 0.5, 0.75)] + [f"A_warm:{n}" for n in (32, 64, 128)]
                + [f"AB:{n}:{t}" for n in (64,) for t in (0.25, 0.5, 0.75)] + [f"V_veto:{q}" for q in (50, 75, 90)])
    res = {}
    ref_P = None
    for v in variants:
        Pa = pdeg(L_a, X_a, es_a, v, hq, prm)
        Pt = pdeg(L_t, X_t, es_t, v, hq, prm)
        if v == "G0:":
            stored = np.load(paths.DATA_PROCESSED / "exp10" / "pdeg_exp10_n3000_hard.npz")
            dmax = max(float(np.max(np.abs(Pt[s] - stored[s]))) for s in stored.files)
            print("G0 reproduces exp10_hard p_deg, max abs diff:", dmax, flush=True)
            assert dmax < 1e-5
            ref_P = Pt
        rep = evaluate(f"exp18_{v}", Pt, None, write=False)
        df = _rows(Pt, None)
        lat_m1 = {r.scan_id: float(r.latency) for r in df.itertuples() if r.cls > 0}
        lat_s, strict = strict_cv(Pt, ents)
        res[v] = dict(synthA=score_synth(es_a, Pa), official=rep["all"], by_class=rep["by_class"], by_pitch=rep["by_pitch"],
                      strict=strict, _lat_strict=lat_s, _lat_m1=lat_m1)
        o = rep["all"]
        print(f"{v:12s} synthA {res[v]['synthA']['mean']:.1f} ({res[v]['synthA']['valid']}/{res[v]['synthA']['premature']}/{res[v]['synthA']['missed']}) | "
              f"official FA {o['n_false_alarms']} {o['valid']}/{o['premature']}/{o['missed']} mean {o['latency_mean']:.1f} | "
              f"strict FA {strict['n_fa']} {strict['valid']}/{strict['premature']}/{strict['missed']} mean {strict['mean']:.1f} | "
              f"dbl {rep['by_class']['double_tip']['valid']}", flush=True)
        np.savez_compressed(OUT / f"pdeg_train_{v.replace(':', '_')}.npz", **{s: p.astype(np.float32) for s, p in Pt.items()})
    for v in variants:
        res[v]["strict_paired_vs_G0"] = paired(res[v]["_lat_strict"], res["G0:"]["_lat_strict"])
        res[v]["m1_paired_vs_G0"] = paired(res[v]["_lat_m1"], res["G0:"]["_lat_m1"])
    sel = min((v for v in variants), key=lambda v: (res[v]["synthA"]["mean"], res[v]["synthA"]["premature"]))
    print("selected on synthA:", sel)
    for v in variants:
        print(f"{v:12s} paired vs G0  m1: {res[v]['m1_paired_vs_G0'][0]:+.1f} {np.round(res[v]['m1_paired_vs_G0'][1], 1)}  strict: {res[v]['strict_paired_vs_G0'][0]:+.1f} {np.round(res[v]['strict_paired_vs_G0'][1], 1)}")
    for v in variants:
        res[v].pop("_lat_strict"); res[v].pop("_lat_m1")
    (MET / "exp18_gate_summary.json").write_text(json.dumps(dict(healthy_cert_quantiles_nm=hq, selected_on_synthA=sel, results=res),
                                                           indent=1, default=float))


if __name__ == "__main__":
    main()
