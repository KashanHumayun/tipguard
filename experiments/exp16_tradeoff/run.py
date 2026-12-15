"""EXP16: invariance-sensitivity trade-off, 6 cells x 3 seeds at fixed N=3000.
  cd <repo> && OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp16_tradeoff/run.py
Resumable: per-model results cached in data/processed/exp16/model_<cell>_s<seed>.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/exp10_scale"))
import train_eval as t10  # noqa  (exp10)
import importlib.util
spec = importlib.util.spec_from_file_location("t14", ROOT / "experiments/exp14_switch/train_eval.py")
t14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t14)
from src import paths  # noqa
from src.evaluation import cv_eval  # noqa
from evaluation import metrics  # noqa

HERE = Path(__file__).parent
CFG = json.loads((HERE / "config.json").read_text())
OUT = paths.DATA_PROCESSED / "exp16"; OUT.mkdir(parents=True, exist_ok=True)
MET = paths.RESULTS / "metrics"; FIG = paths.RESULTS / "figures"; FIG.mkdir(parents=True, exist_ok=True)
NB, BSEED = CFG["bootstrap"]["n"], CFG["bootstrap"]["seed"]
CELLS, SEEDS = list(CFG["cells"]), CFG["seeds"]


def strict_rows(p):
    """Official-train rows with per-fold tau allowing 0 of the training-fold clean scans."""
    folds, ents = cv_eval.fold_of(), {e["scan_id"]: e for e in cv_eval.labels("train")}
    taus = {}
    for f in range(cv_eval.N_FOLDS):
        pk = [float(np.max(p[s])) for s, ff in folds.items() if ff != f and ents[s]["degradation_class"] == 0]
        taus[f] = float(np.nextafter(max(pk), np.inf))
    rows = []
    for sid, f in folds.items():
        e, pp = ents[sid], np.asarray(p[sid], float)
        trig = metrics.predicted_onset(pp, taus[f])
        r = dict(scan_id=sid, fold=f, cls=e["degradation_class"], pitch=e["pixel_size_nm"], trig=trig, tau=taus[f])
        if r["cls"] == 0: r["false_alarm"] = trig >= 0
        else: r["latency"], r["outcome"] = metrics.latency(trig, e["onset_line"], pp.size)
        rows.append(r)
    return pd.DataFrame(rows)


def summ(df):
    d, cl = df[df.cls > 0], df[df.cls == 0]
    o = d.outcome.value_counts(); dt = d[d.cls == 3]
    out = dict(mean=float(d.latency.mean()), median=float(d.latency.median()), FA=int(cl.false_alarm.sum()), n_clean=len(cl),
               valid=int(o.get("valid", 0)), prem=int(o.get("premature", 0)), miss=int(o.get("missed", 0)),
               dt_valid=int((dt.outcome == "valid").sum()), dt_n=len(dt))
    out["pitch"] = {f"{p:g}nm": dict(mean=float(g.latency.mean()), FA=int(df[(df.cls == 0) & (df.pitch == p)].false_alarm.sum()),
                                      valid=int((g.outcome == "valid").sum()), prem=int((g.outcome == "premature").sum()),
                                      miss=int((g.outcome == "missed").sum())) for p, g in d.groupby("pitch")}
    return out


def build_set(cell, seed, pool, W, H):
    c = CFG["cells"][cell]
    rng = np.random.default_rng(seed)
    ps = rng.permutation(len(pool))[:c["S"]]
    pw = rng.permutation(len(W))[:c["W"]]
    return [pool[i] for i in ps] + (H if c["H"] else []) + [W[i] for i in pw]


def main():
    t0 = time.perf_counter()
    L = {s: t10.load_set(s) for s in ("synthTrain", "synthTrain2", "synthHard", "synthSwitch")}
    pool = L["synthTrain"][0] + L["synthTrain2"][0]
    assert len(pool) == 3000 and len(L["synthHard"][0]) == 400 and len(L["synthSwitch"][0]) == 400
    data = {}
    for v in L.values(): data.update(v[1])
    es_a, d_a = t10.load_set("synthA"); es_t, d_t = t10.load_set("train"); es_s, d_s = t10.load_set("switchTest")
    assert len(es_t) == 150 and len(es_s) == 80
    for cell in CELLS:
        for seed in SEEDS:
            f = OUT / f"model_{cell}_s{seed}.json"
            if f.exists(): continue
            es = build_set(cell, seed, pool, L["synthSwitch"][0], L["synthHard"][0])
            assert len(es) == CFG["N"] and len({e["scan_id"] for e in es}) == CFG["N"]
            tt = time.perf_counter()
            model, prior, nrows = t10.fit(es, data)
            llr_a, llr_t, llr_s = (t10.llr_all(model, prior, d) for d in (d_a, d_t, d_s))
            sel = {k: t10.score_set(es_a, t10.pdeg_all(llr_a, k)) for k in t10.CFG["cusum"]["k_candidates"]}
            k = min(sel, key=lambda k: (sel[k]["latency_lines"]["mean"], sel[k]["trigger_outcomes_degraded"]["premature"]))
            p_t = t10.pdeg_all(llr_t, k)
            rep = cv_eval.evaluate(f"exp16_{cell}_s{seed}", p_t, None, trained=False, write=False)
            df_lb = cv_eval._rows(p_t, None); df_st = strict_rows(p_t)
            p_a = t10.pdeg_all(llr_a, k); tau_a = t14.tau_synthA(p_a, es_a)
            sw = t14.switch_eval(es_s, t10.pdeg_all(llr_s, k), tau_a)
            res = dict(cell=cell, seed=seed, k=k, n_lines=nrows, train_s=time.perf_counter() - tt,
                       synthA_mean_latency=sel[k]["latency_lines"]["mean"], synthA_trig=sel[k]["trigger_outcomes_degraded"],
                       official_lb=summ(df_lb), official_strict=summ(df_st), strict_taus=sorted(set(df_st.tau)),
                       official_lb_check_mean=rep["all"]["latency_mean"], tau_synthA=float(tau_a),
                       switchTest=t14.summarize_switch(sw))
            assert abs(res["official_lb"]["mean"] - res["official_lb_check_mean"]) < 1e-9
            df_lb.assign(strict_latency=df_st.latency.values, strict_outcome=df_st.outcome.values, strict_fa=df_st.false_alarm.values).to_csv(OUT / f"per_scan_{cell}_s{seed}.csv", index=False)
            sw.to_csv(OUT / f"switch_{cell}_s{seed}.csv", index=False)
            f.write_text(json.dumps(res, indent=1, default=float))
            print(cell, seed, "k", k, "lb", round(res["official_lb"]["mean"], 1), "strict", round(res["official_strict"]["mean"], 1),
                  "swAlarm", res["switchTest"]["clean_all"]["alarms"], f"{res['train_s']:.0f}s", flush=True)
    analyse(t0)


def boot(fn_vals, n, rng):
    """fn_vals: callable(idx)->stat ; returns percentile CI over resampled index."""
    bs = [fn_vals(rng.integers(0, n, n)) for _ in range(NB)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def analyse(t0):
    R = {(c, s): json.loads((OUT / f"model_{c}_s{s}.json").read_text()) for c in CELLS for s in SEEDS}
    def pers(c, s): return pd.read_csv(OUT / f"per_scan_{c}_s{s}.csv").set_index("scan_id")
    def sw(c, s): return pd.read_csv(OUT / f"switch_{c}_s{s}.csv").set_index("scan_id")
    # per-cell per-scan arrays averaged over seeds
    deg_ids = pers("base", 0).query("cls>0").index; clean_ids = sw("base", 0).query("deg==False").index
    LB = {c: np.mean([pers(c, s).loc[deg_ids, "latency"].to_numpy(float) for s in SEEDS], 0) for c in CELLS}
    ST = {c: np.mean([pers(c, s).loc[deg_ids, "strict_latency"].to_numpy(float) for s in SEEDS], 0) for c in CELLS}
    AL = {c: np.mean([sw(c, s).loc[clean_ids, "alarm"].astype(float).to_numpy() for s in SEEDS], 0) for c in CELLS}
    def ms(vals): return dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)), values=[float(v) for v in vals])
    cells = {}
    for c in CELLS:
        g = lambda f: [f(R[c, s]) for s in SEEDS]
        cells[c] = dict(
            lb_mean=ms(g(lambda r: r["official_lb"]["mean"])), strict_mean=ms(g(lambda r: r["official_strict"]["mean"])),
            lb_median=ms(g(lambda r: r["official_lb"]["median"])),
            FA_lb=ms(g(lambda r: r["official_lb"]["FA"])), FA_strict=ms(g(lambda r: r["official_strict"]["FA"])),
            prem_lb=ms(g(lambda r: r["official_lb"]["prem"])), miss_lb=ms(g(lambda r: r["official_lb"]["miss"])),
            prem_strict=ms(g(lambda r: r["official_strict"]["prem"])), miss_strict=ms(g(lambda r: r["official_strict"]["miss"])),
            dt_valid_lb=ms(g(lambda r: r["official_lb"]["dt_valid"])), dt_valid_strict=ms(g(lambda r: r["official_strict"]["dt_valid"])),
            sw_alarm_rate=ms(g(lambda r: r["switchTest"]["clean_all"]["rate"])),
            sw_alarm_catswitch=ms(g(lambda r: r["switchTest"]["clean_by_type"]["category_switch"]["rate"]) if "category_switch" in R[c, 0]["switchTest"]["clean_by_type"] else g(lambda r: float("nan"))),
            sw_deg_valid=ms(g(lambda r: r["switchTest"]["deg"]["valid"])), sw_deg_prem=ms(g(lambda r: r["switchTest"]["deg"]["premature"])),
            sw_deg_miss=ms(g(lambda r: r["switchTest"]["deg"]["missed"])), sw_deg_lat=ms(g(lambda r: r["switchTest"]["deg"]["latency_mean"])),
            synthA_lat=ms(g(lambda r: r["synthA_mean_latency"])), k=g(lambda r: r["k"]),
            switch_alarm_by_type_seedmean={t: float(np.mean([R[c, s]["switchTest"]["clean_by_type"][t]["rate"] for s in SEEDS])) for t in R[c, 0]["switchTest"]["clean_by_type"]})
    # seed-paired differences
    def paired(a, b, key):
        d = [key(R[a, s]) - key(R[b, s]) for s in SEEDS]; return dict(per_seed=d, mean=float(np.mean(d)), sd=float(np.std(d, ddof=1)))
    keys = dict(lb=lambda r: r["official_lb"]["mean"], strict=lambda r: r["official_strict"]["mean"], sw=lambda r: r["switchTest"]["clean_all"]["rate"])
    pairs = [("hard", "base"), ("switch", "base"), ("hard_switch", "hard"), ("hard_switch", "switch"), ("hard_switch", "base"),
             ("hard_w100", "hard"), ("hard_w200", "hard")]
    paired_d = {f"{a}-{b}": {k: paired(a, b, f) for k, f in keys.items()} for a, b in pairs}
    # main effects / interaction with scan-level bootstrap
    eff = {}
    def effects(V):
        return dict(hard=lambda i: (V["hard"][i].mean() + V["hard_switch"][i].mean() - V["base"][i].mean() - V["switch"][i].mean()) / 2,
                    switch=lambda i: (V["switch"][i].mean() + V["hard_switch"][i].mean() - V["base"][i].mean() - V["hard"][i].mean()) / 2,
                    interaction=lambda i: (V["hard_switch"][i].mean() - V["hard"][i].mean()) - (V["switch"][i].mean() - V["base"][i].mean()))
    for name, V in (("official_lb_latency", LB), ("official_strict_latency", ST), ("switchTest_clean_alarm_rate", AL)):
        n = len(next(iter(V.values()))); rng = np.random.default_rng(BSEED); eff[name] = {}
        for en, fn in effects(V).items():
            full = fn(np.arange(n)); ci = boot(fn, n, rng)
            eff[name][en] = dict(est=float(full), ci95=ci, excludes0=bool(ci[0] > 0 or ci[1] < 0))
    # dose curve
    dose_cells = [("hard", 0), ("hard_w100", 100), ("hard_w200", 200), ("hard_switch", 400)]
    dose = [dict(cell=c, w=w, sw_alarm=cells[c]["sw_alarm_rate"]["mean"], lb_mean=cells[c]["lb_mean"]["mean"], strict_mean=cells[c]["strict_mean"]["mean"],
                 sw_catswitch=cells[c]["switch_alarm_by_type_seedmean"].get("category_switch")) for c, w in dose_cells]
    # trend: OLS slope of per-seed latency on W
    ws = np.array([w for _, w in dose_cells for _ in SEEDS], float)
    for key, nm in (("lb", "official_lb"), ("strict", "official_strict")):
        y = np.array([R[c, s][nm]["mean"] for c, _ in dose_cells for s in SEEDS])
        dose_slope = float(np.polyfit(ws, y, 1)[0] * 100); dose.append({f"slope_{key}_lines_per_100W": dose_slope})
    summary = dict(cells=cells, paired=paired_d, effects=eff, dose=dose,
                   resolution_note="official resolution ~65 lines mean latency; training-draw noise ~30 lines",
                   total_train_seconds=float(sum(r["train_s"] for r in R.values())), analysis_seconds=time.perf_counter() - t0)
    (MET / "exp16_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, key, lab in ((axs[0], "official_lb", "official mean latency, leaderboard tau (lines)"), (axs[1], "official_strict", "official mean latency, strict tau (lines)")):
        xs, ys = [], []
        for c, w in dose_cells:
            x = [100 * R[c, s]["switchTest"]["clean_all"]["rate"] for s in SEEDS]; y = [R[c, s][key]["mean"] for s in SEEDS]
            ax.scatter(x, y, s=22, alpha=.6, color="#1f77b4"); xs.append(np.mean(x)); ys.append(np.mean(y))
        ax.plot(xs, ys, "-o", color="#d62728", ms=6)
        for (c, w), x, y in zip(dose_cells, xs, ys): ax.annotate(f"W={w}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xlabel("switchTest clean-tip alarm rate (%)"); ax.set_ylabel(lab); ax.grid(alpha=.3)
    fig.suptitle("EXP16 dose curve (with synthHard): points = seeds, red = cell means"); fig.tight_layout()
    fig.savefig(FIG / "exp16_tradeoff.png", dpi=150)
    print(json.dumps(dict(effects=eff, dose=dose), indent=1, default=float))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyse": analyse(time.perf_counter())
    else: main()
