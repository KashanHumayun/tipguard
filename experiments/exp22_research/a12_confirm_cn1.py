"""A12 ONE-TIME sealed confirmation on synthF / obsF of the frozen finalist C+N1 (FINAL_FREEZE.json) vs Fusion.
Rules exactly as pre-registered in A12 (one finalist -> 95 % CIs; bootstrap 4,000, seed 2026121722):
  P1 synthF 5 % tau (per detector, from synthF clean peaks): delta <= -5 and CI upper < 0
  N1 synthF strict tau: delta CI upper < +10
  N2 obsF healthy (S1-S3) alarms at each detector's synthF tau <= Fusion + 3; S4-S6 valid detections: no McNemar-significant decrease
  N3 official-train CV (deployed streaming p_deg; per-fold tau): delta CI upper < +15, clean FA <= Fusion + 1, premature <= Fusion + 2
  N4 CV type macro-F1, LR_aug at the detector's deployed trigger >= Fusion - 0.03 (point estimate)
  E  engineering (exp22_cn1_engineering_audit.json): online = offline, causality, median <= 50 ms/line, blind input, no torch
Evidence = the ACTUAL streaming detector: every sealed scan is streamed row by row through src.models.tipguard_c_n1.CN1Detector
with the frozen bundle; its output p_deg is the finalist. Per row the detector's own internals are recorded (bag/GRU LLR, Seam40
support, DT1 flags, G, N1 flags). Fusion = standard CUSUM of 0.5(B+G) from the same streamed evidence (identical members and GRU;
exact on official train, parity 0.0) and is verified against the real FusionDetector on the first 10 synthF scans.
Descriptive: C, A, PS40, Prime05, bagD from the same streamed internals (C+N1 rebuilt from them must equal the stream exactly).
Refuses without --authorized-once, without a matching FINAL_FREEZE.json, or if the lock exists (never reruns)."""
import hashlib, json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
FZ = HERE / "FINAL_FREEZE.json"; LOCK = HERE / "A12_CONFIRM_RAN.lock"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
import a12_common as C  # noqa: E402
SEED = 2026121722
DP = C.paths.DATA_PROCESSED


def stream_job(args):
    name, sid, pitch, bundle_path = args
    from src.models.tipguard_c_n1 import CN1Detector
    from src.models.learned_detector import REF_END
    with np.load(DP / "synth" / name / f"{sid}.npz") as a:
        tr, re = np.array(a["height_trace"]), np.array(a["height_retrace"])
    d = CN1Detector({"pixel_size_nm": pitch, "n_lines": tr.shape[0], "n_columns": tr.shape[1]}, pickle.loads(Path(bundle_path).read_bytes()))
    n = tr.shape[0]; out = {k: np.zeros(n) for k in ("p", "B", "G", "R", "g")}; dt1 = np.zeros(n, bool); n1 = np.zeros(n, bool); ts = np.zeros(n)
    for y in range(n):
        t0 = time.perf_counter(); p, _ = d.step(y, tr[y], re[y]); ts[y] = time.perf_counter() - t0
        out["p"][y] = p; out["R"][y] = d.last_support; out["g"][y] = d.last_g
        dt1[y] = (not d.dt1_disabled) and any(d.dt1.flags); n1[y] = (not d.n1_disabled) and any(d.n1.flags)
        if y >= REF_END:
            out["B"][y], out["G"][y] = d.last_parts
    sf = bool(d.guard_disabled or d.dt1_disabled or d.geom_disabled or d.n1_disabled)
    return sid, out, dt1, n1, ts, sf


def fusion_job(args):
    name, sid, pitch = args
    from src.models.tipguard_fusion import FusionDetector
    with np.load(DP / "synth" / name / f"{sid}.npz") as a:
        tr, re = np.array(a["height_trace"]), np.array(a["height_retrace"])
    d = FusionDetector({"pixel_size_nm": pitch, "n_lines": tr.shape[0], "n_columns": tr.shape[1]}, pickle.loads((DP / "final" / "tipguard_fusion_full.pkl").read_bytes()))
    return sid, np.array([d.step(y, tr[y], re[y])[0] for y in range(tr.shape[0])])


def evidence(name, bundle_path):
    from src.models.prime05_readout import predict
    es = json.loads((DP / "exp09" / "feats" / name / "_entries.json").read_text())
    jobs = [(name, e["scan_id"], e["pixel_size_nm"], str(bundle_path)) for e in es]
    with ProcessPoolExecutor(8) as pool:
        R = {r[0]: r[1:] for r in pool.map(stream_job, jobs, chunksize=2)}
    ids = [e["scan_id"] for e in es]
    S = {k: np.stack([R[s][0][k] for s in ids]) for k in ("p", "B", "G", "R", "g")}
    DT1 = np.stack([R[s][1] for s in ids]); N1 = np.stack([R[s][2] for s in ids]); TS = np.stack([R[s][3] for s in ids])
    np.savez_compressed(DP / "exp22" / f"CONFIRM_CN1_{name}.npz", ids=np.array(ids), dt1=DT1, n1=N1, ms=TS * 1e3, **S)
    p05 = predict(S["B"], S["G"]); ps40 = np.maximum(p05, np.where(S["R"] >= 40, S["R"] / (S["R"] + 10), 0.0))
    A = np.maximum(ps40, 0.9 * DT1); Cg = np.maximum(A, np.where(S["g"] > 2, 0.999, 0.0)); CN1 = np.maximum(Cg, 0.9 * N1)
    rebuild = float(np.max(np.abs(CN1 - S["p"])))
    assert rebuild <= 1e-12, f"streamed internals do not rebuild the streamed p_deg ({rebuild})"
    D = {"Fusion": C.cusum_P(0.5 * (S["B"] + S["G"])), "Finalist": S["p"], "C": Cg, "A": A, "PS40": ps40, "Prime05": p05, "bagD": C.cusum_P(S["B"])}
    eng = dict(rebuild_max_abs=rebuild, safeguards_fired=[s for s in ids if R[s][4]], ms_per_line=dict(
        median=float(np.median(TS) * 1e3), p99=float(np.percentile(TS, 99) * 1e3), max=float(TS.max() * 1e3),
        median_by_pitch={p: float(np.median(TS[[i for i, e in enumerate(es) if e["pixel_size_nm"] == p]]) * 1e3) for p in (1.0, 5.0)}),
        seconds_per_scan_mean=float(TS.sum(1).mean()))
    return es, D, eng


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


def dev_records():
    """N3 / N4 / E from development records (deployed streaming path), computed before opening anything sealed."""
    from train_stream_cv import cv
    from src.preprocessing.decode_cache import labels
    es = {e["scan_id"]: e for e in labels("train")}; ids = list(es)
    P = {}
    for k, f in (("Finalist", "stream_train_pdeg_CN1.npz"), ("Fusion", "stream_train_pdeg_Fusion.npz")):
        with np.load(DP / "exp22" / f) as a:
            P[k] = {s: a[s] for s in ids}
    (rf, lf), (ru, lu) = cv(P["Finalist"], es, 0.05), cv(P["Fusion"], es, 0.05)
    deg = sorted(lf)
    n3 = dict(finalist=rf, fusion=ru, paired_vs_Fusion=boot([lf[s] - lu[s] for s in deg]))
    a13 = json.loads((C.paths.RESULTS / "metrics" / "exp22_a13_classifier_deployed.json").read_text())
    n4 = dict(LR_aug_finalist=a13["C+N1"]["R-LR"]["macro_f1"], LR_aug_Fusion=a13["Fusion"]["R-LR"]["macro_f1"], SO_HGB_finalist=a13["C+N1"]["SO-HGB"]["macro_f1"])
    au = json.loads((C.paths.RESULTS / "metrics" / "exp22_cn1_engineering_audit.json").read_text())
    e = dict(online_vs_offline_150=au["stream150"]["max_abs_online_vs_offline"], trig_mismatch=au["stream150"]["trig_internal_mismatch"],
             causality=all("passed" in v["causality_audit"] for v in au["scans"].values()),
             blind=all(all(v["blind_input_identical"].values()) for v in au["scans"].values()),
             median_ms_max=max(v["timing"]["median"] for v in au["scans"].values()), no_torch=au["no_torch"]["returncode"] == 0 and au["no_torch"]["stdout"].endswith("[]"))
    e["pass"] = bool(e["online_vs_offline_150"] <= 1e-9 and not e["trig_mismatch"] and e["causality"] and e["blind"] and e["median_ms_max"] <= 50 and e["no_torch"])
    return n3, n4, e


def main():
    assert "--authorized-once" in sys.argv, "needs explicit --authorized-once (user authorization)"
    assert FZ.exists(), "no freeze record"
    assert not LOCK.exists(), "confirmation already ran once; never rerun"
    rec = json.loads(FZ.read_text())
    assert rec["name"].startswith("tipguard_c_n1"), "freeze record is not the C+N1 finalist"
    assert sha(ROOT / rec["bundle"]["path"]) == rec["bundle"]["sha256"], "bundle changed since freeze"
    for f, h in rec["sources"].items():
        assert sha(ROOT / f) == h, f"{f} changed since freeze"
    n3, n4, eng = dev_records()                      # development only; fixed before the lock
    LOCK.write_text(json.dumps(dict(freeze_sha=sha(FZ), started=time.strftime("%Y-%m-%d %H:%M:%S"))))
    bundle_path = ROOT / rec["bundle"]["path"]
    res = dict(freeze=rec["name"], bundle_sha256=rec["bundle"]["sha256"], freeze_record_sha256=sha(FZ))
    es, D, res["engineering_synthF"] = evidence("synthF", bundle_path)
    chk = [(e["scan_id"], e["pixel_size_nm"]) for e in es[:10]]
    with ProcessPoolExecutor(8) as pool:
        FU = dict(pool.map(fusion_job, [("synthF", s, p) for s, p in chk]))
    res["fusion_rebuild_vs_FusionDetector_10_scans"] = max(float(np.max(np.abs(FU[s] - D["Fusion"][i]))) for i, (s, _) in enumerate(chk))
    assert res["fusion_rebuild_vs_FusionDetector_10_scans"] <= 1e-9, "Fusion rebuild differs from FusionDetector"
    lat, tau5 = {}, {}
    for k, P in D.items():
        tau5[k] = C.tau_of(es, P); m5, l5 = C.score(es, P); ms, ls = C.score(es, P, 0)
        oc = [v[1] for v in l5.values()]
        res.setdefault("synthF", {})[k] = dict(m5=round(m5, 2), strict=round(ms, 2), tau=tau5[k], median=float(np.median([v[0] for v in l5.values()])),
                                               valid=oc.count("valid"), premature=oc.count("premature"), missed=oc.count("missed"),
                                               clean_fa=int(sum(P[i].max() >= tau5[k] for i, e in enumerate(es) if e["degradation_class"] == 0)),
                                               by_class={c: round(float(np.mean([l5[i][0] for i in l5 if es[i]["degradation_class"] == c])), 1) for c in (1, 2, 3, 4)},
                                               by_pitch={p: round(float(np.mean([l5[i][0] for i in l5 if es[i]["pixel_size_nm"] == p])), 1) for p in (1.0, 5.0)})
        lat[k] = (np.array([l5[i][0] for i in sorted(l5)]), np.array([ls[i][0] for i in sorted(ls)]))
    P1 = boot(lat["Finalist"][0] - lat["Fusion"][0]); N1 = boot(lat["Finalist"][1] - lat["Fusion"][1])
    res["P1_delta_5pct"] = P1; res["N1_delta_strict"] = N1
    res["descriptive_paired_5pct"] = {f"Finalist_vs_{k}": boot(lat["Finalist"][0] - lat[k][0]) for k in ("C", "A", "PS40")}
    es, D, res["engineering_obsF"] = evidence("obsF", bundle_path)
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
    res["N3_dev"], res["N4_dev"], res["E_dev"] = n3, n4, eng
    g = res
    res["gate"] = dict(P1=bool(P1[0] <= -5 and P1[1][1] < 0), N1=bool(N1[1][1] < 10),
                       N2=bool(g["obsF"]["Finalist"]["healthy_alarms"] <= g["obsF"]["Fusion"]["healthy_alarms"] + 3 and not g["N2_mcnemar_S4_S6"]["significant_decrease"]),
                       N3=bool(n3["paired_vs_Fusion"][1][1] < 15 and n3["finalist"]["fa"] <= n3["fusion"]["fa"] + 1 and n3["finalist"]["premature"] <= n3["fusion"]["premature"] + 2),
                       N4=bool(n4["LR_aug_finalist"] >= n4["LR_aug_Fusion"] - 0.03),
                       E=bool(eng["pass"] and not g["engineering_synthF"]["safeguards_fired"] and not g["engineering_obsF"]["safeguards_fired"]))
    res["gate"]["PASS"] = all(res["gate"].values())
    (C.paths.RESULTS / "metrics" / "exp22_A12_CONFIRMATION_CN1.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
