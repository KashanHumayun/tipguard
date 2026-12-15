"""EXP19: seed-bagging of the hard recipe to reduce training-draw variance of the clean-tail peak.

  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp19_bagging/run.py

9 models, each = all of synthHard (400) + 2600 scans drawn from synthTrain+synthTrain2 with seed s (s = 0..8),
exp10 HGB hyperparameters. One evidence stream: bagged LLR = mean of member LLRs (each with its own prior),
then the single CUSUM (k chosen on synthA, clip/s0 from exp10). Not alarm fusion.
Reports: every member alone, bags of 3 (seeds 0-2, 3-5, 6-8) and the bag of 9, on official train at the
leaderboard tau (fold, m=1) and strict tau (m=0), plus synthA. Selection on synthA only; val untouched.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp10_scale"))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
import train_eval as t10  # noqa: E402
from gate import paired, score_synth, strict_cv  # noqa: E402
from src import paths  # noqa: E402
from src.evaluation.cv_eval import _rows  # noqa: E402
from src.models.learned_detector import cusum_scores, to_p  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp19"
OUT.mkdir(parents=True, exist_ok=True)
CF = t10.CFG["cusum"]


def pdeg(llr, k):
    return {s: to_p(cusum_scores(v, k, CF["clip"]), CF["s0"]) for s, v in llr.items()}


def evaluate_stream(name, La, Lt, es_a, ents):
    sel = {k: score_synth(es_a, pdeg(La, k)) for k in CF["k_candidates"]}
    k = min(sel, key=lambda kk: (sel[kk]["mean"], sel[kk]["premature"]))
    Pt = pdeg(Lt, k)
    df = _rows(Pt, None)
    d = df[df.cls > 0]
    lat_m1 = dict(zip(d.scan_id, d.latency.astype(float)))
    lat_s, strict = strict_cv(Pt, ents)
    cl = df[df.cls == 0]
    top_clean = cl.sort_values("peak", ascending=False).scan_id.head(2).tolist()
    r = dict(name=name, k=k, synthA=sel[k],
             m1=dict(mean=float(d.latency.mean()), n_fa=int(cl.false_alarm.sum()),
                     valid=int((d.outcome == "valid").sum()), premature=int((d.outcome == "premature").sum()),
                     missed=int((d.outcome == "missed").sum()),
                     dbl_valid=int(((d.cls == 3) & (d.outcome == "valid")).sum())),
             strict=strict, top_clean_peaks=top_clean)
    print(f"{name:10s} k={k} synthA {sel[k]['mean']:.1f} | LB FA {r['m1']['n_fa']} {r['m1']['valid']}/{r['m1']['premature']}/{r['m1']['missed']} "
          f"mean {r['m1']['mean']:.1f} dbl {r['m1']['dbl_valid']} | strict FA {strict['n_fa']} {strict['valid']}/{strict['premature']}/{strict['missed']} "
          f"mean {strict['mean']:.1f} | top clean {top_clean}", flush=True)
    return r, lat_m1, lat_s, Pt


def main():
    t0 = time.perf_counter()
    S_es = t10.load_set("synthTrain")[0] + t10.load_set("synthTrain2")[0]
    data = {**t10.load_set("synthTrain")[1], **t10.load_set("synthTrain2")[1]}
    H_es, H_d = t10.load_set("synthHard"); data.update(H_d)
    es_a, d_a = t10.load_set("synthA")
    es_t, d_t = t10.load_set("train")
    ents = {e["scan_id"]: e for e in es_t}
    LA, LT = {}, {}
    for s in range(9):
        rng = np.random.default_rng(s)
        sub = [S_es[i] for i in rng.permutation(len(S_es))[:2600]] + H_es
        f = OUT / f"model_seed{s}.pkl"
        if f.exists():
            obj = pickle.loads(f.read_bytes()); model, prior = obj["model"], obj["prior"]
        else:
            model, prior, _ = t10.fit(sub, data)
            f.write_bytes(pickle.dumps(dict(model=model, prior=prior, seed=s, n_train=len(sub))))
        LA[s], LT[s] = t10.llr_all(model, prior, d_a), t10.llr_all(model, prior, d_t)
        print(f"seed {s} trained/loaded ({time.perf_counter() - t0:.0f}s)", flush=True)
    np.savez_compressed(OUT / "llr_train_members.npz", **{f"{s}__{sid}": v.astype(np.float32) for s in LT for sid, v in LT[s].items()})

    def mean_llr(L, seeds):
        return {sid: np.mean([L[s][sid] for s in seeds], axis=0) for sid in L[seeds[0]]}

    groups = {f"m{s}": [s] for s in range(9)}
    groups.update({"bag012": [0, 1, 2], "bag345": [3, 4, 5], "bag678": [6, 7, 8], "bag9": list(range(9))})
    res, lat1, lats = {}, {}, {}
    for g, seeds in groups.items():
        res[g], lat1[g], lats[g], Pt = evaluate_stream(g, mean_llr(LA, seeds), mean_llr(LT, seeds), es_a, ents)
        if g == "bag9":
            np.savez_compressed(OUT / "pdeg_bag9_train.npz", **{s: p.astype(np.float32) for s, p in Pt.items()})

    def spread(keys, part):
        v = np.array([res[g][part]["mean"] for g in keys])
        return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), values=v.round(1).tolist())
    members, bags3 = [f"m{s}" for s in range(9)], ["bag012", "bag345", "bag678"]
    summary = dict(groups=res, spread=dict(members_m1=spread(members, "m1"), members_strict=spread(members, "strict"),
                                           bags3_m1=spread(bags3, "m1"), bags3_strict=spread(bags3, "strict")))
    ref = json.loads((paths.RESULTS / "metrics" / "leaderboard" / "exp10_n3000_hard.json").read_text())
    import pandas as pd
    h = pd.read_csv(paths.RESULTS / "metrics" / "leaderboard" / "exp10_n3000_hard_per_scan.csv")
    h_lat = dict(zip(h[h.cls > 0].scan_id, h[h.cls > 0].latency.astype(float)))
    summary["bag9_vs_exp10_hard_m1"] = paired(lat1["bag9"], h_lat)
    e9 = pd.read_csv(paths.RESULTS / "metrics" / "leaderboard" / "exp09_synth_hgb_per_scan.csv")
    summary["bag9_vs_exp09_m1"] = paired(lat1["bag9"], dict(zip(e9[e9.cls > 0].scan_id, e9[e9.cls > 0].latency.astype(float))))
    summary["exp10_hard_ref_mean_m1"] = ref["all"]["latency_mean"]
    summary["runtime_s"] = time.perf_counter() - t0
    for kk in ("members_m1", "members_strict", "bags3_m1", "bags3_strict"):
        print(kk, summary["spread"][kk])
    print("bag9 vs exp10_hard (LB tau):", summary["bag9_vs_exp10_hard_m1"], " vs exp09:", summary["bag9_vs_exp09_m1"])
    (paths.RESULTS / "metrics" / "exp19_bagging_summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
