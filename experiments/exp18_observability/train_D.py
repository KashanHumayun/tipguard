"""EXP18 variant D: learn when loss of informativeness is surprising, by training on scenes whose feature
density changes for non-tip reasons (obsTrain, scenarios S0-S6). Bag of 9, budget-matched to exp19 bag9.

  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp18_observability/train_D.py

Member s = synthHard (400) + obsTrain (420) + the first 2180 scans of exp19's seed-s permutation of
synthTrain+synthTrain2 (nested in bag9 member s, which used the first 2600). Total 3000 = bag9 budget.
k chosen on synthA (same rule as exp19). Official CV at leaderboard and strict tau; paired vs bag9.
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
sys.path.insert(0, str(ROOT / "experiments" / "exp19_bagging"))
import train_eval as t10  # noqa: E402
from run import evaluate_stream  # noqa: E402  (exp19)
from gate import paired  # noqa: E402  (exp18, on path via exp19's run)
from src import paths  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp18"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.perf_counter()
    S_es = t10.load_set("synthTrain")[0] + t10.load_set("synthTrain2")[0]
    data = {**t10.load_set("synthTrain")[1], **t10.load_set("synthTrain2")[1]}
    H_es, H_d = t10.load_set("synthHard"); data.update(H_d)
    O_es, O_d = t10.load_set("obsTrain"); data.update(O_d)
    assert len(O_es) == 420, len(O_es)
    es_a, d_a = t10.load_set("synthA")
    es_t, d_t = t10.load_set("train")
    ents = {e["scan_id"]: e for e in es_t}
    LA, LT = {}, {}
    for s in range(9):
        rng = np.random.default_rng(s)
        sub = [S_es[i] for i in rng.permutation(len(S_es))[:2180]] + H_es + O_es
        f = OUT / f"modelD_seed{s}.pkl"
        if f.exists():
            o = pickle.loads(f.read_bytes()); model, prior = o["model"], o["prior"]
        else:
            model, prior, _ = t10.fit(sub, data)
            f.write_bytes(pickle.dumps(dict(model=model, prior=prior, seed=s, n_train=len(sub))))
        LA[s], LT[s] = t10.llr_all(model, prior, d_a), t10.llr_all(model, prior, d_t)
        print(f"D seed {s} ({time.perf_counter() - t0:.0f}s)", flush=True)

    def mean_llr(L, seeds):
        return {sid: np.mean([L[s][sid] for s in seeds], axis=0) for sid in L[seeds[0]]}
    res, lat1, lats = {}, {}, {}
    for g, seeds in {"bagD": list(range(9)), "bagD012": [0, 1, 2], "bagD345": [3, 4, 5], "bagD678": [6, 7, 8]}.items():
        res[g], lat1[g], lats[g], Pt = evaluate_stream(g, mean_llr(LA, seeds), mean_llr(LT, seeds), es_a, ents)
    (OUT / "bagD_k.json").write_text(json.dumps(dict(k=res["bagD"]["k"])))
    # paired vs bag9 (exp19 per-scan latencies recomputed from its saved member LLRs)
    M = np.load(paths.DATA_PROCESSED / "exp19" / "llr_train_members.npz")
    LT9 = {sid: np.mean([M[f"{s}__{sid}"] for s in range(9)], axis=0).astype(np.float64) for sid in ents}
    LA9 = {}  # synthA not needed: bag9 k = 0 fixed by exp19's synthA selection
    from src.models.learned_detector import cusum_scores, to_p
    from src.evaluation.cv_eval import _rows
    sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
    from gate import strict_cv
    P9 = {s: to_p(cusum_scores(v, 0.0, 5.0), 10.0) for s, v in LT9.items()}
    df9 = _rows(P9, None); d9 = df9[df9.cls > 0]
    lat9_m1 = dict(zip(d9.scan_id, d9.latency.astype(float)))
    lat9_s, st9 = strict_cv(P9, ents)
    summary = dict(groups=res, bag9_check=dict(m1_mean=float(d9.latency.mean()), strict_mean=st9["mean"]),
                   bagD_vs_bag9_m1=paired(lat1["bagD"], lat9_m1), bagD_vs_bag9_strict=paired(lats["bagD"], lat9_s),
                   runtime_s=time.perf_counter() - t0)
    print("bag9 recomputed: m1", round(summary["bag9_check"]["m1_mean"], 1), "strict", round(st9["mean"], 1))
    print("bagD vs bag9  m1:", summary["bagD_vs_bag9_m1"], " strict:", summary["bagD_vs_bag9_strict"])
    (paths.RESULTS / "metrics" / "exp18_variantD_official.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
