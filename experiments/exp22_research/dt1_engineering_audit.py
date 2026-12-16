"""Engineering audit of PS40 + DT1 (A17) integrated online. No training; all readouts frozen (SHA-checked).
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/dt1_engineering_audit.py
1. Train: combined p = max(PS40 np64 p, 0.90 * any(DT1 flags from a17 cache)); CV; tau_internal; saves dt1_np64_train_pdeg.npz.
2. Bundle tipguard_ps40_dt1_full.pkl (new; others only read).
3. Per audit scan: online vs offline f64 (PA.offline + own Seam40 support + the package's independent batch DT1 replay) <= 1e-9;
   online flags == a17 streamed cache; audit_causality (300/600; class_every=50: 150/300/600/899); blind input; finalize identical;
   safeguards never fire; quiet timing incl. p95/p99/max and row 102 and 32-row boundary rows.
4. No-torch check."""
import hashlib, json, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "dt1"))
import prime05_engineering_audit as PA  # noqa: E402
from a15_seam_support import support  # noqa: E402
from fast import replay  # noqa: E402  (package's batch implementation; offline reference)
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.models.tipguard_ps40_dt1 import DT1_SHA256, PS40DT1Detector  # noqa: E402
from src.models.tipguard_prime05_seam40 import Prime05Seam40Detector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
harness, metrics, DP, FINAL, MET, sha = PA.harness, PA.metrics, PA.DP, PA.FINAL, PA.MET, PA.sha


def merge(p, R, F):
    return np.maximum(np.maximum(p, np.where(R >= 40.0, R / (R + 10.0), 0.0)), 0.9 * F.any(-1))


def timing(fac, tr, re, info):
    det = fac(dict(info)); ts = []
    for y in range(tr.shape[0]):
        t0 = time.perf_counter(); det.step(y, tr[y], re[y]); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    b = ts[31::32]
    return dict(median=float(np.median(ts)), p95=float(np.percentile(ts, 95)), p99=float(np.percentile(ts, 99)), max=float(ts.max()), argmax=int(ts.argmax()),
                row102=float(ts[102]), block_boundary_median=float(np.median(b)), block_boundary_max=float(b.max()))


def main():
    assert sha(HERE / "dt1" / "dt1.py") == DT1_SHA256
    frozen = {f: (FINAL / f).read_bytes() for f in ("tipguard_full.pkl", "tipguard_bagD.pkl", "tipguard_fusion_full.pkl", "tipguard_prime05_seam40_full.pkl")}
    ps = pickle.loads(frozen["tipguard_prime05_seam40_full.pkl"])
    ents = {e["scan_id"]: e for e in labels("train")}
    with np.load(DP / "exp22" / "prime05_np64_train_pdeg.npz") as a:
        P0 = {s: a[s] for s in ents}
    with np.load(DP / "exp22" / "seam40_support_train.npz") as a:
        RS = dict(zip([str(v) for v in a["ids"]], a["support"]))
    with np.load(DP / "exp22" / "dt1_flags_train.npz") as a:
        FS = dict(zip([str(v) for v in a["ids"]], a["flags"]))
    P = {s: merge(P0[s], RS[s], FS[s]) for s in ents}
    res = dict(dt1_sha256=DT1_SHA256, ps40_bundle_sha256=sha(FINAL / "tipguard_prime05_seam40_full.pkl"))
    res["train"], _ = PA.cv_summary(P, ents)
    res["tau_internal"] = float(metrics.calibrate_threshold([float(P[s].max()) for s in ents if ents[s]["degradation_class"] == 0], 0.05))
    np.savez_compressed(DP / "exp22" / "dt1_np64_train_pdeg.npz", **P)
    print("train:", json.dumps(res), flush=True)
    pb = dict(ps, name="tipguard_ps40_dt1_full", tau_internal=res["tau_internal"], readout="Prime05 v1 + Seam40 v1 + DT1 v1", dt1_sha256=DT1_SHA256,
              provenance=ps["provenance"] + "; + DT1 v1 double-tip companion (external, frozen); combined tau_internal")
    (FINAL / "tipguard_ps40_dt1_full.pkl").write_bytes(pickle.dumps(pb))
    res["bundle_sha256"] = sha(FINAL / "tipguard_ps40_dt1_full.pkl")
    pick = lambda cond: [s for s in ents if cond(ents[s], FS[s])][:1]  # noqa: E731
    scans = (["scan_train_010", "scan_train_038"] + pick(lambda e, F: e["pixel_size_nm"] == 1.0 and F[:, 2].any())
             + pick(lambda e, F: e["pixel_size_nm"] == 5.0 and F[:, 1].any()) + pick(lambda e, F: e["pixel_size_nm"] == 1.0 and F[:, 0].any()))
    fac, fac50 = PS40DT1Detector.factory(pb), PS40DT1Detector.factory(dict(pb, class_every=50))
    fac_ps, fac_b = Prime05Seam40Detector.factory(ps), TipGuardDetector.factory(ps)
    res["scans"] = {}
    for sid in scans:
        e = ents[sid]
        tr, re = (np.array(a) for a in load_scan("train", sid))
        info = harness.public_info(e, tr.shape)
        r_on = harness.run_scan(fac, tr, re, info)
        p_off0, _, _ = PA.offline(tr, re, e["pixel_size_nm"], pb)
        sup_b, fl_b = replay(tr, re, int(e["pixel_size_nm"]))
        d_sup = float(np.max(np.abs(sup_b - support(tr, re))))
        p_off = merge(p_off0, support(tr, re), fl_b)
        d_off = float(np.max(np.abs(r_on["p_deg"] - p_off)))
        assert d_off <= 1e-9, (sid, d_off)
        flags_equal = bool(np.array_equal(fl_b, FS[sid]))
        harness.audit_causality(fac, tr, re, info, r_on, [300, 600], seed=20261215)
        r50 = harness.run_scan(fac50, tr, re, info)
        harness.audit_causality(fac50, tr, re, info, r50, [150, 300, 600, 899], seed=20261215)
        blind = {k: v for k, v in info.items() if k not in ("sample_source", "sample_category", "scan_id")}
        minimal = {"pixel_size_nm": info["pixel_size_nm"], "n_lines": info["n_lines"], "n_columns": info["n_columns"]}
        same = {nm: bool(np.array_equal((r := harness.run_scan(fac, tr, re, inf))["p_deg"], r_on["p_deg"]) and np.array_equal(r["class_probs"], r_on["class_probs"]))
                for nm, inf in (("blind", blind), ("minimal", minimal))}
        d_, b_ = fac(dict(info)), fac_b(dict(info))
        for y in range(tr.shape[0]):
            d_.step(y, tr[y], re[y]); b_.step(y, tr[y], re[y])
        f1, f2 = d_.finalize(), b_.finalize()
        res["scans"][sid] = dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], flags_any=FS[sid].any(0).tolist(), max_abs_online_vs_offline_f64=d_off,
                                 batch_vs_stream_flags_equal=flags_equal, batch_vs_own_support=d_sup,
                                 causality_audit="passed (300/600; class_every=50: 150/300/600/899)", blind_input_identical=same,
                                 finalize_identical_to_bagD_full=bool(np.array_equal(f1["tip_radius_per_line"], f2["tip_radius_per_line"]) and np.array_equal(f1["surface"], f2["surface"])),
                                 guard_disabled=bool(d_.guard_disabled), dt1_disabled=bool(d_.dt1_disabled), trigger_line_internal=int(d_.trig_int),
                                 timing_dt1=timing(fac, tr, re, info), timing_ps40=timing(fac_ps, tr, re, info))
        print(sid, json.dumps(res["scans"][sid]), flush=True)
    code = ("import sys, importlib.abc\nclass _B(importlib.abc.MetaPathFinder):\n    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'torch' or n.startswith('torch.'):\n            raise ImportError('blocked')\nsys.meta_path.insert(0, _B())\n"
            "import numpy as np\nsys.path.insert(0, '.')\nfrom src.models.tipguard_ps40_dt1 import make_detector\n"
            "from src.preprocessing.decode_cache import load_scan\ntr, re = (np.array(a) for a in load_scan('train', 'scan_train_010'))\n"
            "d = make_detector({'pixel_size_nm': 1.0, 'n_lines': 1024, 'n_columns': 1024})\nps = [d.step(y, tr[y], re[y])[0] for y in range(300)]\n"
            "print('ok', max(ps), [m for m in sys.modules if m.split('.')[0] == 'torch'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=PA.ROOT, capture_output=True, text=True)
    res["no_torch"] = dict(returncode=r.returncode, stdout=r.stdout.strip()[-200:], stderr=r.stderr.strip()[-300:])
    print("no torch:", res["no_torch"], flush=True)
    assert all((FINAL / f).read_bytes() == b for f, b in frozen.items())
    res["frozen_files_untouched"] = True
    (MET / "exp22_dt1_engineering_audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
