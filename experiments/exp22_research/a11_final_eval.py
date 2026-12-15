"""A11 final evaluation of the frozen fusion vs bagD under preregistration section 2 (single use of synthC).

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r2_cache.py synthC --final   (sealed-set evidence cache)
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp22_research/a11_final_eval.py
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
import r13_survival as R  # noqa: E402
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
import obs_eval as O  # noqa: E402
from gate import strict_cv  # noqa: E402
DP = paths.DATA_PROCESSED
FZ = json.loads((ROOT / "experiments" / "exp22_research" / "FUSION_FREEZE.json").read_text())
B_N, B_SEED = 2000, 20261215


def check_freeze():
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()  # noqa: E731
    for name, h in FZ["sha256"].items():
        f = DP / ("final" if name.endswith(".pkl") else "exp22") / name
        assert sha(f) == h, f"frozen artefact changed: {name}"


class FrozenPrep(R.Prep):
    def __init__(self):
        with np.load(DP / "exp22" / "fusion_prep.npz") as a:
            self.mu, self.sd = a["mu"].astype(np.float32), a["sd"].astype(np.float32)


def evidence(name):
    """dict scan_id -> (x_bagD, x_fused); entries."""
    es, X = R.load([name]); X = FrozenPrep()(X, es)
    nets = []
    for s in (0, 1, 2):
        n = R.Net(83); n.load_state_dict(torch.load(DP / "exp22" / f"r13_standard_{s}.pt")); nets.append(n.eval())
    with torch.no_grad():
        Lg = np.mean([R.llr_from_proba(1 / (1 + np.exp(-n(torch.from_numpy(X)).double().numpy())), FZ["prior"]) for n in nets], axis=0)
    with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
        Lb = {e["scan_id"]: a[e["scan_id"]].astype(np.float64) for e in es}
    P = lambda x: (lambda S: S / (S + R.H))(R.cusum_scores(x, R.K, R.CLIP))  # noqa: E731
    Pb = {e["scan_id"]: P(Lb[e["scan_id"]]) for e in es}
    Pf = {e["scan_id"]: P(0.5 * (Lb[e["scan_id"]] + Lg[i])) for i, e in enumerate(es)}
    return es, Pb, Pf


def boot(diff):
    rng = np.random.default_rng(B_SEED); d = np.asarray(diff)
    bs = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(B_N)]
    return round(float(d.mean()), 2), [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]


def synth_lat(es, P, strict):
    arr = [P[e["scan_id"]] for e in es]
    s, lat = R.score(es, arr, strict=strict)
    return s, {es[i]["scan_id"]: v for i, v in lat.items()}


def main():
    check_freeze()
    res = {"freeze": FZ["name"]}
    # ---- synthC (single use)
    es, Pb, Pf = evidence("synthC")
    out = {}
    for strict in (False, True):
        sb, lb = synth_lat(es, Pb, strict); sf, lf = synth_lat(es, Pf, strict)
        d, ci = boot([lf[s] - lb[s] for s in lb])
        out["strict" if strict else "m5"] = dict(bagD=sb, fusion=sf, delta=d, ci=ci)
    by = {}
    for c in (1, 2, 3, 4):
        ids = [e["scan_id"] for e in es if e["degradation_class"] == c]
        by[str(c)] = dict(bagD=round(float(np.mean([synth_lat(es, Pb, False)[1][s] for s in ids])), 1),
                          fusion=round(float(np.mean([synth_lat(es, Pf, False)[1][s] for s in ids])), 1))
    out["by_class"] = by
    out["superiority"] = bool(out["m5"]["delta"] <= -10 and out["m5"]["ci"][1] < 0)
    out["strict_noninf"] = bool(out["strict"]["ci"][1] < 10)
    res["synthC"] = out
    print("synthC", json.dumps(out), flush=True)
    # ---- official CV (confirmatory)
    et, Pbt, Pft = evidence("train")
    ents = {e["scan_id"]: e for e in et}
    db, df = cv_eval._rows(Pbt, None), cv_eval._rows(Pft, None)
    deg_b = db[db.cls > 0].set_index("scan_id"); deg_f = df[df.cls > 0].set_index("scan_id")
    d, ci = boot((deg_f.latency - deg_b.latency).values)
    lsb, ssb = strict_cv(Pbt, ents); lsf, ssf = strict_cv(Pft, ents)
    ds, cis = boot([lsf[s] - lsb[s] for s in lsb])
    real = deg_b.index[deg_b.source != "analytic"]
    cv = dict(bagD=dict(mean=round(float(deg_b.latency.mean()), 2), fa=int(db[db.cls == 0].false_alarm.sum()), **deg_b.outcome.value_counts().to_dict()),
              fusion=dict(mean=round(float(deg_f.latency.mean()), 2), fa=int(df[df.cls == 0].false_alarm.sum()), **deg_f.outcome.value_counts().to_dict()),
              delta=d, ci=ci, strict_bagD=ssb, strict_fusion=ssf, strict_delta=ds, strict_ci=cis,
              real_derived=dict(n=len(real), bagD=round(float(deg_b.loc[real].latency.mean()), 1), fusion=round(float(deg_f.loc[real].latency.mean()), 1)),
              analytic=dict(bagD=round(float(deg_b[deg_b.source == "analytic"].latency.mean()), 1), fusion=round(float(deg_f[deg_f.source == "analytic"].latency.mean()), 1)))
    cv["checks"] = dict(mean_noninf=bool(ci[1] < 20), fa_ok=bool(cv["fusion"]["fa"] <= cv["bagD"]["fa"] + 1),
                        premature_ok=bool(cv["fusion"].get("premature", 0) <= cv["bagD"].get("premature", 0) + 2),
                        strict_noninf=bool(cis[1] < 25), real_derived_ok=bool(cv["real_derived"]["fusion"] - cv["real_derived"]["bagD"] <= 50))
    res["official_cv"] = cv
    print("official CV", json.dumps(cv, default=str), flush=True)
    # ---- obsTest (tau from official-train clean peaks)
    eo, Pbo, Pfo = evidence("obsTest")
    clean_t = [e["scan_id"] for e in et if e["degradation_class"] == 0]
    tb = R.metrics.calibrate_threshold([float(Pbt[s].max()) for s in clean_t], 0.05)
    tf = R.metrics.calibrate_threshold([float(Pft[s].max()) for s in clean_t], 0.05)
    Rb, Rf = O.outcomes(eo, Pbo, tb), O.outcomes(eo, Pfo, tf)
    healthy = [e["scan_id"] for e in eo if e["degradation_class"] == 0 and e["scenario"] != "S0"]
    deg = [e["scan_id"] for e in eo if e["degradation_class"] > 0]
    hb = sum(Rb[s]["alarm"] for s in healthy); hf = sum(Rf[s]["alarm"] for s in healthy)
    mh = O.mcnemar([Rb[s]["alarm"] for s in healthy], [Rf[s]["alarm"] for s in healthy])
    mv = O.mcnemar([Rf[s]["out"] == "valid" for s in deg], [Rb[s]["out"] == "valid" for s in deg])  # only_b = bagD-only valid
    ob = dict(healthy_S1_S3=dict(bagD=int(hb), fusion=int(hf), mcnemar=mh), valid_S4_S6=dict(bagD=sum(Rb[s]["out"] == "valid" for s in deg),
              fusion=sum(Rf[s]["out"] == "valid" for s in deg), mcnemar_fusion_fewer=mv),
              scenarios=dict(bagD=O.summarise(eo, Rb), fusion=O.summarise(eo, Rf)))
    ob["checks"] = dict(healthy_ok=bool(hf <= hb + 3 and not (mh["only_b"] > mh["only_a"] and mh["p"] < 0.05)),
                        valid_ok=bool(not (mv["only_b"] > mv["only_a"] and mv["p"] < 0.05)))
    res["obsTest"] = ob
    print("obsTest", json.dumps({k: v for k, v in ob.items() if k != "scenarios"}), flush=True)
    res["statistical_pass"] = bool(out["superiority"] and out["strict_noninf"] and all(cv["checks"].values()) and all(ob["checks"].values()))
    print("STATISTICAL PASS:", res["statistical_pass"], flush=True)
    (paths.RESULTS / "metrics" / "exp22_a11_final.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
