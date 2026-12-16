"""A12 ONE-TIME sealed confirmation on synthF / obsF of the frozen finalist (FINAL_FREEZE.json) vs Fusion.
Refuses to run unless FINAL_FREEZE.json exists, the bundle and sources match it, and --authorized-once is passed; refuses to run
twice (writes a lock). Rules exactly as preregistered (A12): one finalist -> 95 % CIs; bootstrap 4,000, seed 2026121722.
  P1 synthF 5 % tau (per detector, synthF clean peaks): delta <= -5 and CI upper < 0
  N1 synthF strict tau: delta CI upper < +10
  N2 obsF healthy (S1-S3) alarms at each detector's synthF tau <= Fusion + 3; S4-S6 valid detections: no McNemar-significant decrease
  N3/N4/E: from the recorded official-CV, classification and engineering results (development; listed in the report)
Evidence path = deployed float64 numpy (frozen bundle members + numpy GRU); Seam40 support and DT1 flags streamed per scan.
Descriptive: PS40 (fallback), Prime05, bagD; by class / pitch / scenario."""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability")); sys.path.insert(0, str(ROOT / "experiments" / "exp20_selection"))
FZ = HERE / "FINAL_FREEZE.json"; LOCK = HERE / "A12_CONFIRM_RAN.lock"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
import pickle  # noqa: E402
import a12_common as C  # noqa: E402
import obs_eval as O  # noqa: E402
from select_and_compare import llr_stream  # noqa: E402
from src.models.learned_detector import llr_from_proba  # noqa: E402
from src.models.tipguard_fusion import NumpyGRU, gru_inputs  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402
from a15_seam_support import support, raw  # noqa: E402
from a17_flags import job as dt1_job  # noqa: E402
B0 = None
SEED = 2026121722


def evidence(name):
    global B0
    es, X = O.load(name)
    ids = [e["scan_id"] for e in es]; pitch = {e["scan_id"]: e["pixel_size_nm"] for e in es}
    Lb = llr_stream(B0["members"], X); g = B0["gru"]
    U = np.stack([gru_inputs(X[s], g["mu"], g["sd"], pitch[s]) for s in ids])
    Lg = np.mean([llr_from_proba(1 / (1 + np.exp(-NumpyGRU(n).run(U))), g["prior"]) for n in g["nets"]], axis=0)
    B = np.stack([np.asarray(Lb[s], np.float64) for s in ids])
    with ProcessPoolExecutor(6) as pool:
        R = np.stack(list(pool.map(_sup, [(name, s) for s in ids], chunksize=4)))
        res = list(pool.map(dt1_job, [(name, s, pitch[s]) for s in ids], chunksize=2))
    assert not any(r[2] for r in res), "DT1 rejected a scan"
    F = np.stack([r[0] for r in res])
    np.savez_compressed(C.paths.DATA_PROCESSED / "exp22" / f"CONFIRM_{name}.npz", ids=np.array(ids), Lb=B, Lg=Lg, support=R, flags=F)
    p0 = predict(B, Lg); ps40 = np.maximum(p0, np.where(R >= 40, R / (R + 10), 0.0))
    return es, {"Fusion": C.cusum_P(0.5 * (B + Lg)), "Finalist": np.maximum(ps40, 0.9 * F.any(-1)), "PS40": ps40, "Prime05": p0, "bagD": C.cusum_P(B)}


def _sup(a):
    t, r = raw(*a); return support(t, r)


def boot(d, lvl=95):
    d = np.asarray(d, float); rng = np.random.default_rng(SEED)
    bs = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(4000)]); a = (100 - lvl) / 2
    return round(float(d.mean()), 2), [round(float(np.percentile(bs, a)), 2), round(float(np.percentile(bs, 100 - a)), 2)]


def mcnemar_decrease(a_valid, b_valid):
    """two-sided exact McNemar on discordant pairs; 'decrease' = finalist (b) loses more than it gains, p < 0.05."""
    from scipy.stats import binomtest
    lost = int(np.sum(a_valid & ~b_valid)); gained = int(np.sum(~a_valid & b_valid))
    p = binomtest(lost, lost + gained, 0.5).pvalue if lost + gained else 1.0
    return dict(lost=lost, gained=gained, p=float(p), significant_decrease=bool(lost > gained and p < 0.05))

def main():
    global B0
    assert "--authorized-once" in sys.argv, "needs explicit --authorized-once (user authorization)"
    assert FZ.exists(), "no freeze record"
    assert not LOCK.exists(), "confirmation already ran once; never rerun"
    rec = json.loads(FZ.read_text())
    assert sha(ROOT / rec["bundle"]["path"]) == rec["bundle"]["sha256"], "bundle changed since freeze"
    for f, h in rec["sources"].items():
        assert sha(ROOT / f) == h, f"{f} changed since freeze"
    LOCK.write_text(json.dumps(dict(freeze_sha=sha(FZ))))
    B0 = pickle.loads((ROOT / rec["bundle"]["path"]).read_bytes())
    res = dict(freeze=rec["name"], bundle_sha256=rec["bundle"]["sha256"])
    es, D = evidence("synthF")
    lat = {}; tau5 = {}
    for k, P in D.items():
        tau5[k] = C.tau_of(es, P); m5, l5 = C.score(es, P); ms, ls = C.score(es, P, 0)
        oc = [v[1] for v in l5.values()]
        res.setdefault("synthF", {})[k] = dict(m5=round(m5, 2), strict=round(ms, 2), median=float(np.median([v[0] for v in l5.values()])),
                                               valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"),
                                               clean_fa=int(sum(P[i].max() >= tau5[k] for i, e in enumerate(es) if e["degradation_class"] == 0)),
                                               by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)},
                                               by_pitch={p: round(float(np.mean([l5[i][0] for i in l5 if es[i]["pixel_size_nm"] == p])), 1) for p in (1.0, 5.0)})
        lat[k] = (np.array([l5[i][0] for i in sorted(l5)]), np.array([ls[i][0] for i in sorted(ls)]))
    P1 = boot(lat["Finalist"][0] - lat["Fusion"][0]); N1 = boot(lat["Finalist"][1] - lat["Fusion"][1])
    res["P1_delta_5pct"] = P1; res["N1_delta_strict"] = N1
    res["paired_vs_PS40_5pct"] = boot(lat["Finalist"][0] - lat["PS40"][0])
    es, D = evidence("obsF")
    h = [i for i, e in enumerate(es) if e["degradation_class"] == 0 and e.get("scenario") in ("S1", "S2", "S3")]
    dg = [i for i, e in enumerate(es) if e.get("scenario") in ("S4", "S5", "S6")]
    valid = {}
    for k, P in D.items():
        hit = lambda i: np.flatnonzero(P[i] >= tau5[k])  # noqa: E731
        valid[k] = np.array([bool(hit(i).size) and hit(i)[0] >= es[i]["onset_line"] for i in dg])
        res.setdefault("obsF", {})[k] = dict(healthy_alarms=int(sum(P[i].max() >= tau5[k] for i in h)), n_healthy=len(h),
                                             by_scenario={sc: int(sum(P[i].max() >= tau5[k] for i in h if es[i]["scenario"] == sc)) for sc in ("S1", "S2", "S3")},
                                             S0_alarms_descriptive=int(sum(P[i].max() >= tau5[k] for i, e in enumerate(es) if e.get("scenario") == "S0")),
                                             S4_S6_valid=int(valid[k].sum()), n_S4_S6=len(dg))
    res["N2_mcnemar_S4_S6"] = mcnemar_decrease(valid["Fusion"], valid["Finalist"])
    dev = json.loads((C.paths.RESULTS / "metrics" / "exp22_a17_dt1.json").read_text())["cv150"]
    f1 = json.loads((C.paths.RESULTS / "metrics" / "exp22_a13_classifier_dt1.json").read_text())
    fus_f1 = json.loads((C.paths.RESULTS / "metrics" / "exp22_fusion_integrate_cv.json").read_text())["fusion"]["macro_f1"]
    res["N3_dev"] = dict(paired_vs_Fusion=dev["paired_DT1_minus_Fusion"], fa=[dev["DT1"]["fa"], dev["Fusion"]["fa"]], premature=[dev["DT1"]["premature"], dev["Fusion"]["premature"]])
    res["N4_dev"] = dict(SO_HGB=f1["DT1"]["SO-HGB"]["macro_f1"], LR_aug=f1["DT1"]["R-LR"]["macro_f1"], Fusion_LR_aug=fus_f1)
    g = res
    res["gate"] = dict(P1=bool(P1[0] <= -5 and P1[1][1] < 0), N1=bool(N1[1][1] < 10),
                       N2=bool(g["obsF"]["Finalist"]["healthy_alarms"] <= g["obsF"]["Fusion"]["healthy_alarms"] + 3 and not g["N2_mcnemar_S4_S6"]["significant_decrease"]),
                       N3=bool(g["N3_dev"]["paired_vs_Fusion"][1][1] < 15 and g["N3_dev"]["fa"][0] <= g["N3_dev"]["fa"][1] + 1 and g["N3_dev"]["premature"][0] <= g["N3_dev"]["premature"][1] + 2),
                       N4=bool(g["N4_dev"]["LR_aug"] >= g["N4_dev"]["Fusion_LR_aug"] - 0.03),
                       E="see exp22_dt1_engineering_audit.json / exp22_final_engineering_audit.json")
    res["gate"]["PASS"] = all(v for k, v in res["gate"].items() if k != "E")
    (C.paths.RESULTS / "metrics" / "exp22_A12_CONFIRMATION.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
