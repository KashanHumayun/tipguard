"""Engineering audit of the externally proposed Prime05 readout integrated online (user request after A12.2).
No training; Prime05 parameters untouched (readout file SHA-256 checked); synthC, synthF/obsF and official val unused.

  OMP_NUM_THREADS=1 PYTHONPATH=. nice -n 10 .venv/bin/python experiments/exp22_research/prime05_engineering_audit.py

1. Official train (150 scans, cached exp09 rows): B = bagD mean member LLR, G = numpy float64 GRU (frozen Fusion bundle);
   p = Prime05 vectorised readout. Compared with the f32 A12 dev cache (a12_dev_train.npz, the numbers GPT and
   a12_prime05_repro used): max |dp| and CV trigger changes. CV detection metrics recomputed.
2. Bundle data/processed/final/tipguard_prime05_full.pkl (git-ignored) = frozen Fusion bundle + Prime05 tau_internal
   (official calibrate_threshold 5 % on the 30 train clean Prime05 peaks; change line for typing only) + readout SHA.
   tipguard_full / bagD / fusion bundles are only read (bytes compared before/after).
3. Per audit scan: online (harness.run_scan) vs offline float64 (feature_matrix -> B, G -> vectorised predict) <= 1e-9;
   scalar Prime05.step vs vectorised predict on the same B, G; harness.audit_causality (300/600; class_every=50:
   150/300/600/899); blind input identical; finalize() identical to bagD full; timing Prime05 vs Fusion.
4. Runs with torch unimportable.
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
from src.models.learned_detector import feature_matrix, llr_from_proba  # noqa: E402
from src.models.prime05_readout import Prime05, predict  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.models.tipguard_fusion import FusionDetector, NumpyGRU, gru_evidence_offline, gru_inputs  # noqa: E402
from src.models.tipguard_prime05 import READOUT_SHA256, Prime05Detector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
import obs_eval as O  # noqa: E402
from gate import strict_cv  # noqa: E402
from select_and_compare import llr_stream  # noqa: E402

paths.use_official_code()
from evaluation import harness, metrics  # noqa: E402

DP, FINAL, MET = paths.DATA_PROCESSED, paths.DATA_PROCESSED / "final", paths.RESULTS / "metrics"
FREEZE = json.loads((ROOT / "experiments" / "exp22_research" / "prime05" / "FREEZE.json").read_text())
SCANS = ["scan_train_010", "scan_train_038", "scan_train_005", "scan_train_032"]
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731


def cv_summary(P, ents):
    d = cv_eval._rows(P, None); dd = d[d.cls > 0]
    return dict(m5=round(float(dd.latency.mean()), 3), fa=int(d[d.cls == 0].false_alarm.sum()),
                premature=int((dd.outcome == "premature").sum()), missed=int((dd.outcome == "missed").sum()),
                valid=int((dd.outcome == "valid").sum()), strict=round(strict_cv(P, ents)[1]["mean"], 3)), d.set_index("scan_id").trig.to_dict()


def train_check(fus):
    es, X = O.load("train")
    ids = [e["scan_id"] for e in es]
    ents = {e["scan_id"]: e for e in labels("train")}
    pitch = {e["scan_id"]: e["pixel_size_nm"] for e in es}
    g = fus["gru"]
    Lb = llr_stream(fus["members"], X)
    U = np.stack([gru_inputs(X[s], g["mu"], g["sd"], pitch[s]) for s in ids])
    Lg = np.mean([llr_from_proba(1 / (1 + np.exp(-NumpyGRU(n).run(U))), g["prior"]) for n in g["nets"]], axis=0)
    P64 = {s: predict(np.asarray(Lb[s], np.float64), Lg[i]) for i, s in enumerate(ids)}
    with np.load(DP / "exp22" / "a12_dev_train.npz", allow_pickle=True) as a:
        cid = [str(v) for v in a["ids"]]
        P32 = {s: predict(a["Lb"][j].astype(np.float64), a["Lg"][j].astype(np.float64)) for j, s in enumerate(cid)}
    out = dict(max_abs_pdeg_np64_vs_devcache_f32=float(max(np.max(np.abs(P64[s] - P32[s])) for s in ids)))
    m64, t64 = cv_summary(P64, ents)
    m32, t32 = cv_summary(P32, ents)
    out.update(cv_np64=m64, cv_devcache_f32=m32, n_trigger_changes=int(sum(t64[s] != t32[s] for s in ids)))
    peaks = [float(P64[s].max()) for s in ids if ents[s]["degradation_class"] == 0]
    out["tau_internal_prime05"] = float(metrics.calibrate_threshold(peaks, 0.05))
    np.savez_compressed(DP / "exp22" / "prime05_np64_train_pdeg.npz", **P64)
    return out


def offline(tr, re, pitch, bundle):
    X = feature_matrix(tr, re, pitch).astype(np.float64)
    xb = np.mean([llr_from_proba(m.predict_proba(X)[:, 1], prior) for m, prior in bundle["members"]], axis=0)
    xg = gru_evidence_offline(X, pitch, bundle["gru"])
    return predict(xb, xg), xb, xg


def timed_stream(fac, tr, re, info):
    det = fac(dict(info)); ts = []
    for y in range(tr.shape[0]):
        t0 = time.perf_counter(); det.step(y, tr[y], re[y]); ts.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); det.finalize(); tf = time.perf_counter() - t0
    ts = np.array(ts) * 1e3
    return dict(median_ms_per_line=float(np.median(ts)), mean_ms_per_line=float(ts.mean()), p99_ms=float(np.percentile(ts, 99)),
                max_ms=float(ts.max()), finalize_s=float(tf))


def no_torch_check():
    code = ("import sys, importlib.abc\n"
            "class _Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'torch' or name.startswith('torch.'):\n"
            "            raise ImportError('torch blocked for the dependency audit')\n"
            "sys.meta_path.insert(0, _Block())\n"
            "import numpy as np\nsys.path.insert(0, '.')\n"
            "from src.models.tipguard_prime05 import make_detector\n"
            "from src.preprocessing.decode_cache import load_scan\n"
            "tr, re = (np.array(a) for a in load_scan('train', 'scan_train_010'))\n"
            "d = make_detector({'pixel_size_nm': 1.0, 'n_lines': 1024, 'n_columns': 1024})\n"
            "ps = [d.step(y, tr[y], re[y])[0] for y in range(300)]\n"
            "print('ok', max(ps), [m for m in sys.modules if m.split('.')[0] == 'torch'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    return dict(returncode=r.returncode, stdout=r.stdout.strip()[-300:], stderr=r.stderr.strip()[-500:])


def main():
    assert READOUT_SHA256 == FREEZE["readout_sha256"]
    assert sha(ROOT / "experiments/exp22_research/prime05/prime05.py") == READOUT_SHA256
    frozen = {f: (FINAL / f).read_bytes() for f in ("tipguard_full.pkl", "tipguard_bagD.pkl", "tipguard_fusion_full.pkl")}
    fus = pickle.loads(frozen["tipguard_fusion_full.pkl"])
    res = dict(fusion_bundle_sha256=sha(FINAL / "tipguard_fusion_full.pkl"), readout_sha256=READOUT_SHA256)
    res["train"] = train_check(fus)
    print("train:", json.dumps(res["train"]), flush=True)
    pb = dict(fus, name="tipguard_prime05_full", tau_internal=res["train"]["tau_internal_prime05"], readout="Prime05 v1",
              readout_sha256=READOUT_SHA256,
              provenance=fus["provenance"] + "; + Prime05 v1 readout (external, frozen) replacing CUSUM/p; Prime05 tau_internal")
    (FINAL / "tipguard_prime05_full.pkl").write_bytes(pickle.dumps(pb))
    res["bundle_sha256"] = sha(FINAL / "tipguard_prime05_full.pkl")

    ents = {e["scan_id"]: e for e in labels("train")}
    for extra in ([s for s, e in ents.items() if e["pixel_size_nm"] == 5.0 and e["degradation_class"] == 0][:1]
                  + [s for s, e in ents.items() if e["pixel_size_nm"] == 5.0 and e["degradation_class"] == 3][:1]):
        if extra not in SCANS:
            SCANS.append(extra)
    fac_p, fac_f, fac_b = Prime05Detector.factory(pb), FusionDetector.factory(fus), TipGuardDetector.factory(fus)
    fac_p50 = Prime05Detector.factory(dict(pb, class_every=50))
    res["scans"] = {}
    for sid in SCANS:
        e = ents[sid]
        tr, re = (np.array(a) for a in load_scan("train", sid))
        info = harness.public_info(e, tr.shape)
        r_on = harness.run_scan(fac_p, tr, re, info)
        p_off, xb, xg = offline(tr, re, e["pixel_size_nm"], pb)
        d_off = float(np.max(np.abs(r_on["p_deg"] - p_off)))
        assert d_off <= 1e-9, (sid, d_off)
        rd = Prime05()
        p_scalar = np.array([rd.step(y, xb[y], xg[y]) for y in range(len(xb))])
        d_sv = float(np.max(np.abs(p_scalar - p_off)))
        with np.load(DP / "exp22" / "prime05_np64_train_pdeg.npz") as a:
            d_cache = float(np.max(np.abs(r_on["p_deg"] - a[sid])))
        harness.audit_causality(fac_p, tr, re, info, r_on, [300, 600], seed=20261215)
        r50 = harness.run_scan(fac_p50, tr, re, info)
        harness.audit_causality(fac_p50, tr, re, info, r50, [150, 300, 600, 899], seed=20261215)
        blind = {k: v for k, v in info.items() if k not in ("sample_source", "sample_category", "scan_id")}
        minimal = {"pixel_size_nm": info["pixel_size_nm"], "n_lines": info["n_lines"], "n_columns": info["n_columns"]}
        same = {}
        for nm, inf in (("blind", blind), ("minimal", minimal)):
            r = harness.run_scan(fac_p, tr, re, inf)
            same[nm] = bool(np.array_equal(r["p_deg"], r_on["p_deg"]) and np.array_equal(r["class_probs"], r_on["class_probs"]))
        dp_, db_ = fac_p(dict(info)), fac_b(dict(info))
        for y in range(tr.shape[0]):
            dp_.step(y, tr[y], re[y]); db_.step(y, tr[y], re[y])
        fp, fb = dp_.finalize(), db_.finalize()
        fin_same = bool(np.array_equal(fp["tip_radius_per_line"], fb["tip_radius_per_line"]) and np.array_equal(fp["surface"], fb["surface"]))
        res["scans"][sid] = dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], max_abs_online_vs_offline_f64=d_off,
                                 max_abs_scalar_vs_vector=d_sv, max_abs_online_vs_cached_rows_np64=d_cache,
                                 causality_audit="passed (300/600; class_every=50: 150/300/600/899)",
                                 blind_input_identical=same, finalize_identical_to_bagD_full=fin_same,
                                 trigger_line_internal=int(dp_.trig_int), class_last=[round(float(v), 4) for v in r_on["class_probs"][-1]],
                                 timing_prime05=timed_stream(fac_p, tr, re, info), timing_fusion=timed_stream(fac_f, tr, re, info))
        print(sid, json.dumps(res["scans"][sid]), flush=True)
    res["no_torch"] = no_torch_check()
    print("no torch:", res["no_torch"], flush=True)
    assert all((FINAL / f).read_bytes() == b for f, b in frozen.items())
    res["frozen_files_untouched"] = True
    (MET / "exp22_prime05_engineering_audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
