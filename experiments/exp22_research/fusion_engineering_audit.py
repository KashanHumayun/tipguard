"""Engineering audits of the frozen Fusion candidate (post-A11, user item 2). No training; synthC and official val unused.

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_research/fusion_engineering_audit.py

1. Export: the 3 frozen GRU state dicts (SHA-256 checked against FUSION_FREEZE.json) -> float64 numpy; frozen prep mu/sd.
2. Port check on all 150 official-train scans (cached exp09 rows): numpy float64 GRU vs torch float64 vs the A10/A11
   torch float32 path; differences in x_GRU and fused p_deg; CV detection metrics recomputed with the numpy path.
3. Bundle data/processed/final/tipguard_fusion_full.pkl (git-ignored) = tipguard_full.pkl + gru + fusion_w 0.5 +
   fusion tau_internal (official calibrate_threshold 5 % on the 30 train clean fused peaks; change line for typing only).
   tipguard_full.pkl and tipguard_bagD.pkl are only read (bytes compared before/after).
4. Per audit scan: online (harness.run_scan) vs offline float64 (feature_matrix -> bagD members + numpy GRU -> CUSUM)
   <= 1e-9; official harness.audit_causality (cuts 300/600; and with the classifier every 50 lines, cuts 150/300/600/899);
   blind input (scan_info without sample_source / sample_category / scan_id; and pixel size + shape only) gives
   identical outputs; finalize() identical to the bagD full detector; timing (ms/line) for Fusion and bagD.
5. Dependency: the deployed module runs with torch made unimportable.
"""
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
sys.path.insert(0, str(ROOT / "experiments" / "exp20_selection"))
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.models.learned_detector import cusum_scores, feature_matrix, llr_from_proba, to_p  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.models.tipguard_fusion import FusionDetector, NumpyGRU, gru_evidence_offline, gru_inputs  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
import obs_eval as O  # noqa: E402
from gate import strict_cv  # noqa: E402
from select_and_compare import llr_stream  # noqa: E402

paths.use_official_code()
from evaluation import harness, metrics  # noqa: E402

DP, FINAL, MET = paths.DATA_PROCESSED, paths.DATA_PROCESSED / "final", paths.RESULTS / "metrics"
FZ = json.loads((ROOT / "experiments" / "exp22_research" / "FUSION_FREEZE.json").read_text())
W = 0.5
SCANS = ["scan_train_010", "scan_train_038", "scan_train_005", "scan_train_032"]
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731


def export_gru():
    import torch
    nets = []
    for s in (0, 1, 2):
        f = DP / "exp22" / f"r13_standard_{s}.pt"
        assert sha(f) == FZ["sha256"][f.name], f.name
        nets.append({k: v.double().numpy().copy() for k, v in torch.load(f).items()})
    f = DP / "exp22" / "fusion_prep.npz"
    assert sha(f) == FZ["sha256"][f.name]
    with np.load(f) as a:
        mu, sd = a["mu"].astype(np.float64), a["sd"].astype(np.float64)
    return dict(nets=nets, mu=mu, sd=sd, prior=float(FZ["prior"]), source_sha256={k: v for k, v in FZ["sha256"].items() if k != "tipguard_bagD.pkl"})


def P_cusum(L):
    return to_p(cusum_scores(L, 1.0, 5.0), 10.0)


def port_check(gru, bag):
    """All 150 train scans, cached rows: numpy f64 vs torch f64 vs torch f32 (A10/A11 path)."""
    import torch
    import r13_survival as R
    es, X = O.load("train")
    ids = [e["scan_id"] for e in es]
    pitch = {e["scan_id"]: e["pixel_size_nm"] for e in es}
    U = np.stack([gru_inputs(X[s], gru["mu"], gru["sd"], pitch[s]) for s in ids])
    Lg64 = np.mean([llr_from_proba(1 / (1 + np.exp(-NumpyGRU(n).run(U))), gru["prior"]) for n in gru["nets"]], axis=0)
    # torch float64 and the A10/A11 float32 path (FrozenPrep float32 + float32 nets)
    tn64, tn32 = [], []
    for s in (0, 1, 2):
        m = R.Net(83); m.load_state_dict(torch.load(DP / "exp22" / f"r13_standard_{s}.pt")); m.eval(); tn32.append(m)
        m64 = R.Net(83); m64.load_state_dict(torch.load(DP / "exp22" / f"r13_standard_{s}.pt")); m64.double().eval(); tn64.append(m64)
    with np.load(DP / "exp22" / "fusion_prep.npz") as a:
        mu32, sd32 = a["mu"].astype(np.float32), a["sd"].astype(np.float32)
    X32 = np.stack([X[s] for s in ids]).astype(np.float32)
    Z = (X32 - mu32) / sd32; nanm = ~np.isfinite(Z); Z = np.where(nanm, 0.0, np.clip(Z, -10, 10))
    lp = np.log(np.array([pitch[s] for s in ids], np.float32))[:, None, None] * np.ones((1, X32.shape[1], 1), np.float32)
    U32 = np.concatenate([Z, nanm.astype(np.float32), lp], axis=2).astype(np.float32)
    with torch.no_grad():
        Lt64 = np.mean([llr_from_proba(1 / (1 + np.exp(-m(torch.from_numpy(U)).numpy())), gru["prior"]) for m in tn64], axis=0)
        Lt32 = np.mean([llr_from_proba(1 / (1 + np.exp(-m(torch.from_numpy(U32)).double().numpy())), gru["prior"]) for m in tn32], axis=0)
    Lb = llr_stream(bag["members"], X)
    P = {name: {s: P_cusum((1 - W) * Lb[s] + W * L[i]) for i, s in enumerate(ids)} for name, L in (("np64", Lg64), ("torch64", Lt64), ("torch32_A11", Lt32))}
    ents = {e["scan_id"]: e for e in labels("train")}
    out = dict(max_abs_xgru_np64_vs_torch64=float(np.max(np.abs(Lg64 - Lt64))),
               max_abs_xgru_np64_vs_torch32=float(np.max(np.abs(Lg64 - Lt32))),
               max_abs_pdeg_np64_vs_torch32=float(max(np.max(np.abs(P["np64"][s] - P["torch32_A11"][s])) for s in ids)), cv={})
    for name, Pd in P.items():
        d = cv_eval._rows(Pd, None); dd = d[d.cls > 0]
        out["cv"][name] = dict(m5=round(float(dd.latency.mean()), 2), fa=int(d[d.cls == 0].false_alarm.sum()),
                               premature=int((dd.outcome == "premature").sum()), missed=int((dd.outcome == "missed").sum()),
                               strict=round(strict_cv(Pd, ents)[1]["mean"], 2), trig=d.set_index("scan_id").trig.to_dict())
    t64, t32 = out["cv"]["np64"]["trig"], out["cv"]["torch32_A11"]["trig"]
    out["n_trigger_changes_np64_vs_A11"] = int(sum(t64[s] != t32[s] for s in ids))
    for v in out["cv"].values():
        v.pop("trig")
    peaks = [float(P["np64"][s].max()) for s in ids if ents[s]["degradation_class"] == 0]
    out["tau_internal_fusion"] = float(metrics.calibrate_threshold(peaks, 0.05))
    np.savez_compressed(DP / "exp22" / "fusion_np64_train_pdeg.npz", **P["np64"])
    return out


def offline_p(tr, re, pitch, bundle):
    X = feature_matrix(tr, re, pitch).astype(np.float64)
    xb = np.mean([llr_from_proba(m.predict_proba(X)[:, 1], prior) for m, prior in bundle["members"]], axis=0)
    xg = gru_evidence_offline(X, pitch, bundle["gru"])
    return P_cusum((1 - W) * xb + W * xg), X


def timed_stream(fac, tr, re, info):
    det = fac(dict(info)); ts = []
    for y in range(tr.shape[0]):
        t0 = time.perf_counter(); det.step(y, tr[y], re[y]); ts.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); det.finalize(); tf = time.perf_counter() - t0
    ts = np.array(ts) * 1e3
    return dict(median_ms_per_line=float(np.median(ts)), mean_ms_per_line=float(ts.mean()), p99_ms=float(np.percentile(ts, 99)),
                max_ms=float(ts.max()), max_line=int(ts.argmax()), finalize_s=float(tf))


def no_torch_check():
    code = ("import sys, importlib.abc\n"
            "class _Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'torch' or name.startswith('torch.'):\n"
            "            raise ImportError('torch blocked for the dependency audit')\n"
            "sys.meta_path.insert(0, _Block())\n"
            "import numpy as np, pickle\nsys.path.insert(0, '.')\n"
            "from src import paths\nfrom src.models.tipguard_fusion import make_detector\n"
            "from src.preprocessing.decode_cache import load_scan\n"
            "tr, re = (np.array(a) for a in load_scan('train', 'scan_train_010'))\n"
            "d = make_detector({'pixel_size_nm': 1.0, 'n_lines': 1024, 'n_columns': 1024})\n"
            "ps = [d.step(y, tr[y], re[y])[0] for y in range(300)]\n"
            "print('ok', max(ps), [m for m in sys.modules if m.split('.')[0] == 'torch'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    return dict(returncode=r.returncode, stdout=r.stdout.strip()[-300:], stderr=r.stderr.strip()[-500:])


def main():
    full_path, bag_path = FINAL / "tipguard_full.pkl", FINAL / "tipguard_bagD.pkl"
    full_bytes, bag_bytes = full_path.read_bytes(), bag_path.read_bytes()
    assert sha(bag_path) == FZ["sha256"]["tipguard_bagD.pkl"]
    full = pickle.loads(full_bytes)
    gru = export_gru()
    res = dict(port=port_check(gru, full))
    print("port:", json.dumps(res["port"]), flush=True)
    fus = dict(full, name="tipguard_fusion_full", gru=gru, fusion_w=W, tau_internal=res["port"]["tau_internal_fusion"],
               provenance=full["provenance"] + "; + frozen R13 GRU x3 (A11 freeze), evidence 0.5/0.5, fusion tau_internal")
    (FINAL / "tipguard_fusion_full.pkl").write_bytes(pickle.dumps(fus))
    res["bundle_sha256"] = sha(FINAL / "tipguard_fusion_full.pkl")

    ents = {e["scan_id"]: e for e in labels("train")}
    for extra in ([s for s, e in ents.items() if e["pixel_size_nm"] == 5.0 and e["degradation_class"] == 0][:1]
                  + [s for s, e in ents.items() if e["pixel_size_nm"] == 5.0 and e["degradation_class"] == 3][:1]):
        if extra not in SCANS:
            SCANS.append(extra)
    fac_f, fac_b = FusionDetector.factory(fus), TipGuardDetector.factory(full)
    fac_f50 = FusionDetector.factory(dict(fus, class_every=50))
    res["scans"] = {}
    for sid in SCANS:
        e = ents[sid]
        tr, re = (np.array(a) for a in load_scan("train", sid))
        info = harness.public_info(e, tr.shape)
        r_on = harness.run_scan(fac_f, tr, re, info)
        p_off, _ = offline_p(tr, re, e["pixel_size_nm"], fus)
        d_off = float(np.max(np.abs(r_on["p_deg"] - p_off)))
        assert d_off <= 1e-9, (sid, d_off)
        with np.load(DP / "exp22" / "fusion_np64_train_pdeg.npz") as a:
            d_cache = float(np.max(np.abs(r_on["p_deg"] - a[sid])))
        harness.audit_causality(fac_f, tr, re, info, r_on, [300, 600], seed=20261215)
        r50 = harness.run_scan(fac_f50, tr, re, info)
        harness.audit_causality(fac_f50, tr, re, info, r50, [150, 300, 600, 899], seed=20261215)
        blind = {k: v for k, v in info.items() if k not in ("sample_source", "sample_category", "scan_id")}
        minimal = {"pixel_size_nm": info["pixel_size_nm"], "n_lines": info["n_lines"], "n_columns": info["n_columns"]}
        same = {}
        for nm, inf in (("blind", blind), ("minimal", minimal)):
            r = harness.run_scan(fac_f, tr, re, inf)
            same[nm] = bool(np.array_equal(r["p_deg"], r_on["p_deg"]) and np.array_equal(r["class_probs"], r_on["class_probs"]))
        df_, db_ = fac_f(dict(info)), fac_b(dict(info))
        for y in range(tr.shape[0]):
            df_.step(y, tr[y], re[y]); db_.step(y, tr[y], re[y])
        ff, fb = df_.finalize(), db_.finalize()
        fin_same = bool(np.array_equal(ff["tip_radius_per_line"], fb["tip_radius_per_line"]) and np.array_equal(ff["surface"], fb["surface"]))
        tf, tb = timed_stream(fac_f, tr, re, info), timed_stream(fac_b, tr, re, info)
        res["scans"][sid] = dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], max_abs_online_vs_offline_f64=d_off,
                                 max_abs_online_vs_cached_rows_np64=d_cache, causality_audit="passed (300/600; class_every=50: 150/300/600/899)",
                                 blind_input_identical=same, finalize_identical_to_bagD_full=fin_same,
                                 class_last=[round(float(v), 4) for v in r_on["class_probs"][-1]], timing_fusion=tf, timing_bagD=tb)
        print(sid, json.dumps(res["scans"][sid]), flush=True)
    res["no_torch"] = no_torch_check()
    print("no torch:", res["no_torch"], flush=True)
    assert full_path.read_bytes() == full_bytes and bag_path.read_bytes() == bag_bytes
    res["frozen_files_untouched"] = True
    (MET / "exp22_fusion_engineering_audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
