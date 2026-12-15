"""A12 workstream 5: hybrid official + synthetic GRU training with strict fold isolation (no synthC/synthF/val).

Fixed before any result:
  * pool = R13 TRAIN_SETS (unchanged) + official-train DEGRADED scans of the training folds only, oversampled x4.
    Official clean scans are never trained on, so their peaks stay valid for tau calibration (per-fold here; the official
    train+val clean calibration at submission).
  * identical R13 "standard" recipe (BCE, same net, epochs/patience/batch/lr, seeds 0-2), frozen fusion_prep mu/sd,
    prior = positive-line fraction of the new pool.
  * fold f model never sees any fold-f scan; fold f is scored with tau from the other folds' clean scans (never trained).
  * "all" model (all 120 degraded official scans) only for the synthetic/obs no-harm check.
Fusion rule unchanged: x = 0.5 x_bagD + 0.5 x_GRU_hybrid. Writes results/metrics/exp22_a12_hybrid.json."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import r13_survival as R  # noqa: E402
import a11_final_eval as A  # noqa: E402
import a12_common as C  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
OVERSAMPLE, DP = 4, C.paths.DATA_PROCESSED / "exp22"


def gru_llr(nets, X, prior):
    with torch.no_grad():
        return np.mean([R.llr_from_proba(1 / (1 + np.exp(-n(torch.from_numpy(X)).double().numpy())), prior) for n in nets], axis=0)


def fold_lat(es, P, folds, f, strict=False):
    clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0 and folds[e["scan_id"]] != f]
    peaks = sorted((float(P[i].max()) for i in clean), reverse=True)
    tau = float(np.nextafter(peaks[0], np.inf)) if strict else C.metrics.calibrate_threshold(peaks, 0.05)
    out = {}
    for i, e in enumerate(es):
        if folds[e["scan_id"]] == f:
            t = C.metrics.predicted_onset(P[i], tau)
            out[e["scan_id"]] = (C.metrics.latency(t, e["onset_line"], C.N) if e["degradation_class"] > 0 else ("FA", t >= 0))
    return out


def main():
    t0 = time.perf_counter()
    prep = A.FrozenPrep()
    es_p, X_p = R.load(R.TRAIN_SETS); Xp = prep(X_p, es_p); lab_p, on_p = R.targets(es_p)
    es_t, X_t = R.load(["train"]); Xt = prep(X_t, es_t); lab_t, on_t = R.targets(es_t)
    folds = cv_eval.fold_of()
    _, Lb_t, _ = C.load("train")
    ids_t = [e["scan_id"] for e in es_t]
    assert ids_t == [e["scan_id"] for e in C.load("train")[0]]
    res = {"folds": {}, "oversample": OVERSAMPLE}
    Pnew, Pfz = {}, {}
    Lg_frozen = C.load("train")[2]
    for f in list(range(cv_eval.N_FOLDS)) + ["all"]:
        add = [i for i, e in enumerate(es_t) if e["degradation_class"] > 0 and (f == "all" or folds[e["scan_id"]] != f)]
        rep = np.repeat(add, OVERSAMPLE)
        Xtr = np.concatenate([Xp, Xt[rep]]); lab = np.concatenate([lab_p, lab_t[rep]]); on = np.concatenate([on_p, on_t[rep]])
        prior = float(lab[lab >= 0].mean())
        nets = []
        for s in R.SEEDS:
            net, info = R.train("standard", Xtr, lab, on, s); nets.append(net.eval())
            torch.save(net.state_dict(), DP / f"a12_hybrid_f{f}_{s}.pt")
            print(f"fold {f} seed {s}: {info} [{time.perf_counter() - t0:.0f}s]", flush=True)
        res["folds"][str(f)] = dict(n_official_added=len(add), prior=prior)
        if f == "all":
            res["all_prior"] = prior
            continue
        Lg = gru_llr(nets, Xt, prior)
        P = C.cusum_P(0.5 * (Lb_t + Lg)); Pf = C.cusum_P(0.5 * (Lb_t + Lg_frozen))
        for strict in (False, True):
            Pnew.setdefault(strict, {}).update(fold_lat(es_t, P, folds, f, strict))
            Pfz.setdefault(strict, {}).update(fold_lat(es_t, Pf, folds, f, strict))
    ents = {e["scan_id"]: e for e in es_t}
    for strict in (False, True):
        key = "strict" if strict else "m5"
        for nm, d in (("hybrid", Pnew[strict]), ("fusion_frozen", Pfz[strict])):
            deg = [s for s in d if ents[s]["degradation_class"] > 0]
            res.setdefault("cv", {}).setdefault(nm, {})[key] = dict(
                mean=round(float(np.mean([d[s][0] for s in deg])), 1), fa=int(sum(d[s][1] for s in d if ents[s]["degradation_class"] == 0)),
                valid=sum(d[s][1] == "valid" for s in deg), premature=sum(d[s][1] == "premature" for s in deg), missed=sum(d[s][1] == "missed" for s in deg),
                real_derived=round(float(np.mean([d[s][0] for s in deg if ents[s]["sample_source"] != "analytic"])), 1))
        deg = [s for s in Pnew[strict] if ents[s]["degradation_class"] > 0]
        res["cv"].setdefault("paired_hybrid_minus_fusion", {})[key] = C.boot([Pnew[strict][s][0] - Pfz[strict][s][0] for s in deg])
    print("CV", json.dumps(res["cv"]), flush=True)
    # no-harm check on synthetic / obs development sets with the "all" model
    nets = []
    for s in R.SEEDS:
        n = R.Net(83); n.load_state_dict(torch.load(DP / f"a12_hybrid_fall_{s}.pt")); nets.append(n.eval())
    res["synth"] = {}
    taus = {}
    for name in ("synthB", "synthD", "synthE"):
        es, X = R.load([name]); Lg = gru_llr(nets, prep(X, es), res["all_prior"])
        es2, Lb, Lgf = C.load(name)
        assert [e["scan_id"] for e in es] == [e["scan_id"] for e in es2]
        P, Pf = C.cusum_P(0.5 * (Lb + Lg)), C.cusum_P(0.5 * (Lb + Lgf))
        (mh, lh), (mf, lf) = C.score(es2, P), C.score(es2, Pf)
        res["synth"][name] = dict(hybrid=(round(mh, 1), round(C.score(es2, P, 0)[0], 1)), fusion=(round(mf, 1), round(C.score(es2, Pf, 0)[0], 1)),
                                  paired=C.boot([lh[i][0] - lf[i][0] for i in sorted(lh)]))
        if name == "synthE":
            taus = (C.tau_of(es2, P), C.tau_of(es2, Pf))
    res["obs_healthy"] = {}
    for name in ("obsDev", "obsE"):
        es, X = R.load([name]); Lg = gru_llr(nets, prep(X, es), res["all_prior"])
        es2, Lb, Lgf = C.load(name)
        P, Pf = C.cusum_P(0.5 * (Lb + Lg)), C.cusum_P(0.5 * (Lb + Lgf))
        h = lambda PP, t: int(sum(PP[i].max() >= t for i, e in enumerate(es2) if e["degradation_class"] == 0 and e.get("scenario") != "S0"))  # noqa: E731
        res["obs_healthy"][name] = dict(hybrid=h(P, taus[0]), fusion=h(Pf, taus[1]))
    print("synth", json.dumps(res["synth"]), "obs", json.dumps(res["obs_healthy"]), flush=True)
    (C.paths.RESULTS / "metrics" / "exp22_a12_hybrid.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
