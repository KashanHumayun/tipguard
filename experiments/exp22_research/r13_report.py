"""R13 post-run analysis (reporting only; no selection). Loads the saved R13 nets and answers, on synthD:
  (4) transfer: does the stochastic training objective agree with deterministic first-crossing evaluation?
      - per-scan Spearman of E[L] (model hazards) vs official deterministic latency at the calibrated tau
      - surrogate mean E[L] vs deterministic mean, for both arms' logits read as hazards
  (5) isolation: epochs used, hold-out criteria, parameter counts (identical architecture/data/seeds by construction)
  (6) trade-offs vs bagD and aligned vs standard: recovered / new missed, recovered / new premature, added delay on
      events valid under both, clean false alarms, at the official 5 % tau and at strict tau.

  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r13_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
import r13_survival as R  # noqa: E402
from src import paths  # noqa: E402

DP = paths.DATA_PROCESSED


def tradeoff(es, A, B):
    """A = reference per-scan (lat, outcome); B = new."""
    ids = sorted(A)
    c = lambda f: int(sum(f(A[i][1], B[i][1]) for i in ids))  # noqa: E731
    both = [i for i in ids if A[i][1] == "valid" and B[i][1] == "valid"]
    return dict(recovered_missed=c(lambda a, b: a == "missed" and b == "valid"),
                new_missed=c(lambda a, b: a != "missed" and b == "missed"),
                recovered_premature=c(lambda a, b: a == "premature" and b != "premature"),
                new_premature=c(lambda a, b: a != "premature" and b == "premature"),
                n_both_valid=len(both),
                delay_change_both_valid=round(float(np.mean([B[i][0] - A[i][0] for i in both])), 2) if both else None,
                median_delay_ref=round(float(np.median([A[i][0] for i in both])), 1) if both else None,
                median_delay_new=round(float(np.median([B[i][0] for i in both])), 1) if both else None)


def outcomes(es, P, tau):
    out = {}
    for i, e in enumerate(es):
        if e["degradation_class"] > 0:
            out[i] = R.metrics.latency(R.metrics.predicted_onset(P[i], tau), e["onset_line"], R.N)
    return out


def main():
    es_tr, X = R.load(R.TRAIN_SETS)
    prep = R.Prep(X); lab, _ = R.targets(es_tr); prior = float(lab[lab >= 0].mean())
    del X
    ed, Xd = R.load(["synthD"]); Xd = prep(Xd, ed)
    nets = {}
    for arm in ("standard", "aligned"):
        nets[arm] = []
        for s in R.SEEDS:
            n = R.Net(Xd.shape[2]); n.load_state_dict(torch.load(DP / "exp22" / f"r13_{arm}_{s}.pt")); nets[arm].append(n.eval())
    P = {"bagD": R.bagd_P("synthD", ed), "standard": R.deploy("standard", nets["standard"], Xd, prior),
         "aligned": R.deploy("aligned", nets["aligned"], Xd, prior)}
    res = {}
    # (6) trade-offs
    for which in ("m5", "strict"):
        tau = {k: R.score(ed, v, strict=(which == "strict"))[0]["tau"] for k, v in P.items()}
        O = {k: outcomes(ed, v, tau[k]) for k, v in P.items()}
        fa = {k: int(sum(P[k][i].max() >= tau[k] for i, e in enumerate(ed) if e["degradation_class"] == 0)) for k in P}
        res[which] = dict(clean_fa=fa,
                          standard_vs_bagD=tradeoff(ed, O["bagD"], O["standard"]),
                          aligned_vs_bagD=tradeoff(ed, O["bagD"], O["aligned"]),
                          aligned_vs_standard=tradeoff(ed, O["standard"], O["aligned"]),
                          by_class={k: {c: round(float(np.mean([O[k][i][0] for i, e in enumerate(ed) if e["degradation_class"] == c])), 1)
                                        for c in (1, 2, 3, 4)} for k in P})
    # (4) transfer: surrogate vs deterministic
    tr = {}
    deg = [i for i, e in enumerate(ed) if e["degradation_class"] > 0]
    tau_al = R.score(ed, P["aligned"])[0]["tau"]
    det = outcomes(ed, P["aligned"], tau_al)
    for arm in ("standard", "aligned"):
        with torch.no_grad():
            Z = [n(torch.from_numpy(Xd)).double() for n in nets[arm]]
        EL = []
        for i in deg:
            t = ed[i]["onset_line"]
            v = [float((R.N - t) - (torch.where(torch.arange(R.N) >= t, (R.N - torch.arange(R.N)).double(), torch.zeros(R.N, dtype=torch.float64))
                                    * torch.exp(sum(R.log_surv_parts(z[i:i + 1])[k][0] for k in (0, 1)))).sum()) for z in Z]
            EL.append(np.mean(v))
        tr[arm] = dict(surrogate_mean_EL=round(float(np.mean(EL)), 2))
        if arm == "aligned":
            tr[arm]["deterministic_mean_at_tau"] = round(float(np.mean([det[i][0] for i in deg])), 2)
            tr[arm]["spearman_EL_vs_deterministic"] = round(float(spearmanr(EL, [det[i][0] for i in deg])[0]), 3)
    res["transfer"] = tr
    # (5) isolation facts
    r13 = json.loads((paths.RESULTS / "metrics" / "exp22_r13.json").read_text())
    res["isolation"] = dict(params=sum(p.numel() for p in nets["aligned"][0].parameters()),
                            same_param_count=sum(p.numel() for p in nets["standard"][0].parameters()) == sum(p.numel() for p in nets["aligned"][0].parameters()),
                            training=r13["train"], data="identical scans, prep, hold-out split, seeds; max 60 epochs, patience 8, batch 64, lr 1e-3")
    print(json.dumps(res, indent=1), flush=True)
    (paths.RESULTS / "metrics" / "exp22_r13_report.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
