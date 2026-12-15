"""EXP14: train exp14_hard_switch (exp10 protocol + synthSwitch), official-train eval, paired bootstrap, switchTest.
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp14_switch/train_eval.py
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/exp10_scale"))
import train_eval as t10  # noqa: E402  (exp10 protocol functions reused verbatim)
from src import paths  # noqa: E402
from src.evaluation.cv_eval import evaluate, build_leaderboard, LB_DIR  # noqa: E402
from evaluation import metrics  # noqa: E402

CFG = json.loads((Path(__file__).parent / "config.json").read_text())
OUT = paths.DATA_PROCESSED / "exp14"; OUT.mkdir(parents=True, exist_ok=True)
MET = paths.RESULTS / "metrics"
NAME = "exp14_hard_switch"
BOOT_SEED, NB = 20261215, 2000


def pdeg(model, prior, k, data):
    return t10.pdeg_all(t10.llr_all(model, prior, data), k)


def tau_synthA(p_a, es_a):
    return metrics.calibrate_threshold([float(p_a[e["scan_id"]].max()) for e in es_a if e["degradation_class"] == 0], 0.05)


def wilson(x, n, z=1.96):
    if n == 0:
        return [None, None]
    p = x / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def mcnemar_exact(b, c):
    from scipy.stats import binomtest
    return 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)


def paired_boot(a, b, rng_seed=BOOT_SEED):
    """a,b: per-scan arrays (same order); returns mean(a-b) and 95% bootstrap CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(rng_seed)
    bs = [rng.choice(d, d.size).mean() for _ in range(NB)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def official_paired(ref):
    a = pd.read_csv(LB_DIR / f"{NAME}_per_scan.csv").set_index("scan_id")
    b = pd.read_csv(LB_DIR / f"{ref}_per_scan.csv").set_index("scan_id")
    d = a[a.cls > 0].index
    out = {}
    m, ci = paired_boot(a.loc[d, "latency"], b.loc[d, "latency"])
    out["mean_latency_diff_lines"] = dict(delta=m, ci95=ci, n=len(d))
    cl = a[a.cls == 0].index
    fa, fb = a.loc[cl, "false_alarm"].astype(bool), b.loc[cl, "false_alarm"].astype(bool)
    out["false_alarms"] = dict(a=int(fa.sum()), b=int(fb.sum()), n=len(cl), a_only=int((fa & ~fb).sum()), b_only=int((~fa & fb).sum()))
    out["by_pitch"] = {}
    for p in (1.0, 5.0):
        ix = [s for s in d if a.loc[s, "pitch"] == p]
        out["by_pitch"][f"{p:g}nm"] = dict(zip(("delta", "ci95"), paired_boot(a.loc[ix, "latency"], b.loc[ix, "latency"])), n=len(ix))
    dt = [s for s in d if a.loc[s, "cls"] == 3]
    out["double_tip"] = dict(zip(("delta", "ci95"), paired_boot(a.loc[dt, "latency"], b.loc[dt, "latency"])), n=len(dt),
                             valid_a=int((a.loc[dt, "outcome"] == "valid").sum()), valid_b=int((b.loc[dt, "outcome"] == "valid").sum()))
    return out


def switch_eval(es, p, tau):
    rows = []
    for e in es:
        pp = p[e["scan_id"]]
        trig = metrics.predicted_onset(pp, tau)
        r = dict(scan_id=e["scan_id"], switch_type=e["switch_type"], pitch=e["pixel_size_nm"], deg=e["degradation_class"] > 0,
                 cls=e["degradation_class"], onset=e["onset_line"], switch_row=e["switch_row"], trig=trig, peak=float(pp.max()))
        if r["deg"]:
            r["latency"], r["outcome"] = metrics.latency(trig, r["onset"], pp.size)
        else:
            r["alarm"] = trig >= 0
            r["alarm_after_switch"] = trig >= e["switch_row"]
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_switch(df):
    out = {}
    cl = df[~df.deg]
    def rate(g):
        x, n = int(g.alarm.sum()), len(g)
        return dict(alarms=x, n=n, rate=x / n if n else None, wilson95=wilson(x, n))
    out["clean_all"] = rate(cl)
    out["clean_by_type"] = {t: rate(g) for t, g in cl.groupby("switch_type")}
    out["clean_by_pitch"] = {f"{p:g}nm": rate(g) for p, g in cl.groupby("pitch")}
    out["clean_by_type_pitch"] = {f"{t}|{p:g}nm": rate(g) for (t, p), g in cl.groupby(["switch_type", "pitch"])}
    d = df[df.deg]
    o = d.outcome.value_counts()
    out["deg"] = dict(n=len(d), valid=int(o.get("valid", 0)), premature=int(o.get("premature", 0)), missed=int(o.get("missed", 0)),
                      latency_mean=float(d.latency.mean()), latency_median=float(d.latency.median()),
                      valid_latency_median=float(d[d.outcome == "valid"].latency.median()) if (d.outcome == "valid").any() else None,
                      valid_wilson95=wilson(int(o.get("valid", 0)), len(d)))
    return out


def main():
    t0 = time.perf_counter()
    sets = CFG["training"][NAME]
    loaded = {s: t10.load_set(s) for s in sets}
    assert len(loaded["synthSwitch"][0]) == 400, "synthSwitch features incomplete"
    es_a, d_a = t10.load_set("synthA")
    es_t, d_t = t10.load_set("train")
    es_s, d_s = t10.load_set("switchTest")
    assert len(es_t) == 150 and len(es_s) == 80
    # --- train exp14 (mirrors exp10 run_one)
    es = [e for s in sets for e in loaded[s][0]]
    data = {}
    for s in sets:
        data.update(loaded[s][1])
    tt = time.perf_counter()
    model, prior, nrows = t10.fit(es, data)
    train_s = time.perf_counter() - tt
    print(f"{NAME}: {len(es)} scans / {nrows} lines, prior {prior:.3f}, {train_s:.0f}s", flush=True)
    llr_a, llr_t = t10.llr_all(model, prior, d_a), t10.llr_all(model, prior, d_t)
    sel = {k: t10.score_set(es_a, t10.pdeg_all(llr_a, k)) for k in CFG["cusum"]["k_candidates"]}
    for k, s in sel.items():
        print(f"synthA k={k}: FAR {s['false_alarm_rate_clean']:.2f} {s['trigger_outcomes_degraded']} lat {s['latency_lines']['mean']:.1f}", flush=True)
    best_k = min(sel, key=lambda k: (sel[k]["latency_lines"]["mean"], sel[k]["trigger_outcomes_degraded"]["premature"]))
    p_t = t10.pdeg_all(llr_t, best_k)
    rep = evaluate(NAME, p_t, None, ms_per_line=8.97, trained=False, config_path="experiments/exp14_switch/config.json",
                   notes=f"HGB (exp09/exp10 hyperparameters) trained on {'+'.join(sets)} = {len(es)} synthetic scans only "
                         f"(synthSwitch = counterfactual surface-switch scans); k={best_k} selected on synthA; CUSUM clip 5, s0 10.")
    (OUT / f"model_{NAME}.pkl").write_bytes(pickle.dumps(dict(model=model, params=dict(
        prior=prior, k=best_k, clip=CFG["cusum"]["clip"], s0=CFG["cusum"]["s0"]), n_train_scans=len(es), sets=sets)))
    np.savez_compressed(OUT / f"pdeg_{NAME}.npz", **{s: v.astype(np.float32) for s, v in p_t.items()})
    build_leaderboard()
    print(NAME, json.dumps(rep["all"]), rep["delta_mean_latency_vs_baseline"], rep["delta_95ci"], flush=True)
    paired = {ref: official_paired(ref) for ref in ("exp10_n3000_hard", "exp09_synth_hgb")}
    # --- exp10_n3000_hard model: load pickle (or retrain)
    pk = paths.DATA_PROCESSED / "exp10" / "model_exp10_n3000_hard.pkl"
    M10 = pickle.loads(pk.read_bytes())
    models = {"exp10_n3000_hard": (M10["model"], M10["params"]["prior"], M10["params"]["k"]), NAME: (model, prior, best_k)}
    sw, a_stats = {}, {}
    for name, (m, pr, k) in models.items():
        p_a = pdeg(m, pr, k, d_a)
        tau = tau_synthA(p_a, es_a)
        p_s = pdeg(m, pr, k, d_s)
        df = switch_eval(es_s, p_s, tau)
        df.to_csv(MET / f"exp14_switchTest_{name}_per_scan.csv", index=False)
        sw[name] = dict(k=k, tau=float(tau), **summarize_switch(df))
        a_stats[name] = t10.score_set(es_a, p_a)
        sw[name]["synthA"] = {x: a_stats[name][x] for x in ("tau", "false_alarm_rate_clean", "trigger_outcomes_degraded", "latency_lines", "latency_lines_valid_triggers_only")}
        print(name, "tau", tau, "clean alarm", sw[name]["clean_all"], flush=True)
    # paired McNemar on clean switch scans
    A = pd.read_csv(MET / "exp14_switchTest_exp10_n3000_hard_per_scan.csv"); B = pd.read_csv(MET / f"exp14_switchTest_{NAME}_per_scan.csv")
    cm = (A.deg == False)
    a, b = A[cm].set_index("scan_id").alarm.astype(bool), B[cm].set_index("scan_id").alarm.astype(bool)
    only_a, only_b = int((a & ~b.loc[a.index]).sum()), int((~a & b.loc[a.index]).sum())
    mc = dict(exp10_only_alarm=only_a, exp14_only_alarm=only_b, both=int((a & b.loc[a.index]).sum()), p_exact=mcnemar_exact(only_a, only_b))
    dm = (A.deg == True)
    la, lb = A[dm].set_index("scan_id"), B[dm].set_index("scan_id")
    mcv = dict(exp10_only_valid=int(((la.outcome == "valid") & (lb.loc[la.index].outcome != "valid")).sum()),
               exp14_only_valid=int(((la.outcome != "valid") & (lb.loc[la.index].outcome == "valid")).sum()))
    mcv["p_exact"] = mcnemar_exact(mcv["exp10_only_valid"], mcv["exp14_only_valid"])
    summary = dict(selected_k=best_k, n_train_scans=len(es), n_train_lines=nrows, prior=prior, train_seconds=train_s,
                   synthA_by_k={str(k): v for k, v in sel.items()}, official=rep, paired_vs=paired, switchTest=sw,
                   mcnemar_clean_alarm=mc, mcnemar_deg_valid=mcv, total_seconds=time.perf_counter() - t0)
    (MET / "exp14_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("done", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
