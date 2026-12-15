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
    # ---------------- additional diagnostics (post-run only; no effect on training or acceptance)
    diag = {}
    clean = [i for i, e in enumerate(ed) if e["degradation_class"] == 0]
    eo, Xo = R.load(["obsDev"]); Xo = prep(Xo, eo)
    diag["constant_hazard_for_5pct"] = dict(over_1024_lines=1 - 0.95 ** (1 / 1024), over_921_active_lines=1 - 0.95 ** (1 / 921))
    # (a) cumulative hazard trajectories on clean scans: Lambda_y = -log S_{y+1}
    with torch.no_grad():
        Za = [n(torch.from_numpy(Xd)).double() for n in nets["aligned"]]
    inc = torch.stack([R.log_surv_parts(z)[2] for z in Za]).mean(0).numpy()          # seed-averaged log S (incl.)
    Lam = -inc[clean]
    diag["clean_cum_hazard_quantiles"] = {str(y): dict(zip(("median", "p90", "p95", "max"),
                                          [round(float(v), 5) for v in np.percentile(Lam[:, y], [50, 90, 95, 100])]))
                                          for y in (150, 300, 500, 700, 900, 1023)}
    diag["clean_mean_hazard_per_active_line"] = round(float(np.mean(Lam[:, -1]) / (R.N - R.REF_END)), 8)
    # (b) false-alarm timing: deterministic first crossing on clean scans, and the stochastic alarm-time quantiles
    taus = {k: R.score(ed, v)[0]["tau"] for k, v in P.items()}
    diag["clean_fa_lines_deterministic"] = {k: sorted(int(R.metrics.predicted_onset(P[k][i], taus[k])) for i in clean
                                                      if P[k][i].max() >= taus[k]) for k in P}
    dens = []
    for i in clean:
        lh, lS, _ = R.log_surv_parts(torch.stack([z[i] for z in Za]))
        dens.append(torch.exp(lh + lS).mean(0).numpy())
    dens = np.mean(dens, axis=0); cdf = np.cumsum(dens)
    diag["clean_stochastic_alarm_time"] = dict(total_prob=round(float(cdf[-1]), 4),
                                              **{f"q{q}": int(np.searchsorted(cdf / cdf[-1], q / 100)) for q in (10, 25, 50, 75, 90)})
    # (c) onset strata
    bins = {"early_103_399": (103, 400), "mid_400_699": (400, 700), "late_700_1023": (700, 1024)}
    diag["by_onset"] = {}
    for k in P:
        O = outcomes(ed, P[k], taus[k]); d = {}
        for b, (lo, hi) in bins.items():
            ids = [i for i in O if lo <= ed[i]["onset_line"] < hi]
            d[b] = dict(n=len(ids), mean=round(float(np.mean([O[i][0] for i in ids])), 1),
                        valid=sum(O[i][1] == "valid" for i in ids), premature=sum(O[i][1] == "premature" for i in ids),
                        missed=sum(O[i][1] == "missed" for i in ids))
        diag["by_onset"][k] = d
    # (d) full 2x2: training loss x deployment rule (synthD m5 + strict, obsDev healthy at the synthD tau)
    two = {}
    for loss in ("standard", "aligned"):
        for rule in ("standard", "aligned"):
            Pd = R.deploy(rule, nets[loss], Xd, prior); Po = R.deploy(rule, nets[loss], Xo, prior)
            a = R.score(ed, Pd)[0]; st = R.score(ed, Pd, strict=True)[0]
            two[f"loss={loss}|rule={'cusum' if rule == 'standard' else 'cumhazard'}"] = dict(
                mean=a["mean"], valid=a["valid"], premature=a["premature"], missed=a["missed"], strict=st["mean"],
                obsDev_healthy=R.healthy(eo, Po, a["tau"]))
    diag["two_by_two"] = two
    # (e) saturation / ties near one
    pk = np.array([P["aligned"][i].max() for i in range(len(ed))])
    cpk = np.array([P["aligned"][i].max() for i in clean])
    vals, cnt = np.unique(np.round(cpk, 15), return_counts=True)
    alt = -inc                                                                     # -log S: same order, no saturation
    Palt = np.concatenate([np.zeros((len(ed), 1)), alt[:, :-1]], axis=1) * 0 + alt   # cumulative hazard per line
    a_alt = R.score(ed, Palt)[0]
    diag["saturation"] = dict(n_scans_peak_ge_1m1e12=int((pk >= 1 - 1e-12).sum()), n_scans_peak_eq_1=int((pk == 1.0).sum()),
                              n_clean_peak_ge_1m1e12=int((cpk >= 1 - 1e-12).sum()), max_tie_count_clean_peaks=int(cnt.max()),
                              tau=taus["aligned"], tau_minus_1=float(taus["aligned"] - 1),
                              result_p=R.score(ed, P["aligned"])[0], result_cum_hazard=a_alt,
                              identical=bool(R.score(ed, P["aligned"])[0]["mean"] == a_alt["mean"]))
    res["diagnostics"] = diag

    # (5) isolation facts
    r13 = json.loads((paths.RESULTS / "metrics" / "exp22_r13.json").read_text())
    res["isolation"] = dict(params=sum(p.numel() for p in nets["aligned"][0].parameters()),
                            same_param_count=sum(p.numel() for p in nets["standard"][0].parameters()) == sum(p.numel() for p in nets["aligned"][0].parameters()),
                            training=r13["train"], data="identical scans, prep, hold-out split, seeds; max 60 epochs, patience 8, batch 64, lr 1e-3")
    print(json.dumps(res, indent=1), flush=True)
    (paths.RESULTS / "metrics" / "exp22_r13_report.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
