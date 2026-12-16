"""Engineering audit of Prime05 + Seam40 (A15 candidate) integrated online. No training; both readouts frozen (SHA-checked).
  OMP_NUM_THREADS=1 PYTHONPATH=. nice -n 10 .venv/bin/python experiments/exp22_research/ps40_engineering_audit.py
1. Train (150): combined p = max(p_Prime05 (np64), R/(R+10) if R>=40) from the saved Prime05 np64 p and Seam40 support;
   CV metrics; tau_internal (official 5 % on the 30 train clean combined peaks). Saves ps40_np64_train_pdeg.npz.
2. Bundle tipguard_prime05_seam40_full.pkl (new file; others only read, bytes compared).
3. Per audit scan: online vs offline f64 <= 1e-9; harness.audit_causality (300/600; class_every=50: 150/300/600/899);
   blind input identical; finalize identical to bagD full; guard never disabled; timing vs Fusion.
4. No-torch import check."""
import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "seam40"))
import prime05_engineering_audit as PA  # noqa: E402
from a15_seam_support import support  # noqa: E402
from src.models.prime05_readout import predict  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.models.tipguard_fusion import FusionDetector  # noqa: E402
from src.models.tipguard_prime05_seam40 import GUARD_SHA256, Prime05Seam40Detector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
harness, metrics, DP, FINAL, MET = PA.harness, PA.metrics, PA.DP, PA.FINAL, PA.MET
sha = PA.sha


def merge(p, R):
    return np.maximum(p, np.where(R >= 40.0, R / (R + 10.0), 0.0))


def main():
    assert sha(HERE / "seam40" / "seam40.py") == GUARD_SHA256
    frozen = {f: (FINAL / f).read_bytes() for f in ("tipguard_full.pkl", "tipguard_bagD.pkl", "tipguard_fusion_full.pkl")}
    fus = pickle.loads(frozen["tipguard_fusion_full.pkl"])
    ents = {e["scan_id"]: e for e in labels("train")}
    with np.load(DP / "exp22" / "prime05_np64_train_pdeg.npz") as a:
        P0 = {s: a[s] for s in ents}
    with np.load(DP / "exp22" / "seam40_support_train.npz") as a:
        RS = dict(zip([str(v) for v in a["ids"]], a["support"]))
    P = {s: merge(P0[s], RS[s]) for s in ents}
    res = dict(guard_sha256=GUARD_SHA256, fusion_bundle_sha256=sha(FINAL / "tipguard_fusion_full.pkl"))
    res["train"], _ = PA.cv_summary(P, ents)
    peaks = [float(P[s].max()) for s in ents if ents[s]["degradation_class"] == 0]
    res["tau_internal_ps40"] = float(metrics.calibrate_threshold(peaks, 0.05))
    np.savez_compressed(DP / "exp22" / "ps40_np64_train_pdeg.npz", **P)
    print("train:", json.dumps(res), flush=True)
    pb = dict(fus, name="tipguard_prime05_seam40_full", tau_internal=res["tau_internal_ps40"], readout="Prime05 v1 + Seam40 v1",
              readout_sha256=PA.READOUT_SHA256, guard_sha256=GUARD_SHA256,
              provenance=fus["provenance"] + "; + Prime05 v1 readout + Seam40 v1 raw-row guard (external, frozen); combined tau_internal")
    (FINAL / "tipguard_prime05_seam40_full.pkl").write_bytes(pickle.dumps(pb))
    res["bundle_sha256"] = sha(FINAL / "tipguard_prime05_seam40_full.pkl")
    seam_hit = [s for s in ents if ents[s]["degradation_class"] in (2, 4) and RS[s].max() >= 40][:1]
    scans = ["scan_train_010", "scan_train_038", "scan_train_005"] + seam_hit
    fac, fac50 = Prime05Seam40Detector.factory(pb), Prime05Seam40Detector.factory(dict(pb, class_every=50))
    fac_f, fac_b = FusionDetector.factory(fus), TipGuardDetector.factory(fus)
    res["scans"] = {}
    for sid in scans:
        e = ents[sid]
        tr, re = (np.array(a) for a in load_scan("train", sid))
        info = harness.public_info(e, tr.shape)
        r_on = harness.run_scan(fac, tr, re, info)
        p_off0, _, _ = PA.offline(tr, re, e["pixel_size_nm"], pb)
        p_off = merge(p_off0, support(tr, re))
        d_off = float(np.max(np.abs(r_on["p_deg"] - p_off)))
        assert d_off <= 1e-9, (sid, d_off)
        d_cache = float(np.max(np.abs(r_on["p_deg"] - P[sid])))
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
        res["scans"][sid] = dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], max_R=float(RS[sid].max()), max_abs_online_vs_offline_f64=d_off,
                                 max_abs_online_vs_cache=d_cache, causality_audit="passed (300/600; class_every=50: 150/300/600/899)", blind_input_identical=same,
                                 finalize_identical_to_bagD_full=bool(np.array_equal(f1["tip_radius_per_line"], f2["tip_radius_per_line"]) and np.array_equal(f1["surface"], f2["surface"])),
                                 guard_disabled=bool(d_.guard_disabled), trigger_line_internal=int(d_.trig_int),
                                 timing_ps40=PA.timed_stream(fac, tr, re, info), timing_fusion=PA.timed_stream(fac_f, tr, re, info))
        print(sid, json.dumps(res["scans"][sid]), flush=True)
    import subprocess
    code = ("import sys, importlib.abc\nclass _B(importlib.abc.MetaPathFinder):\n    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'torch' or n.startswith('torch.'):\n            raise ImportError('blocked')\nsys.meta_path.insert(0, _B())\n"
            "import numpy as np\nsys.path.insert(0, '.')\nfrom src.models.tipguard_prime05_seam40 import make_detector\n"
            "from src.preprocessing.decode_cache import load_scan\ntr, re = (np.array(a) for a in load_scan('train', 'scan_train_010'))\n"
            "d = make_detector({'pixel_size_nm': 1.0, 'n_lines': 1024, 'n_columns': 1024})\nps = [d.step(y, tr[y], re[y])[0] for y in range(300)]\n"
            "print('ok', max(ps), [m for m in sys.modules if m.split('.')[0] == 'torch'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=PA.ROOT, capture_output=True, text=True)
    res["no_torch"] = dict(returncode=r.returncode, stdout=r.stdout.strip()[-200:], stderr=r.stderr.strip()[-300:])
    print("no torch:", res["no_torch"], flush=True)
    assert all((FINAL / f).read_bytes() == b for f, b in frozen.items())
    res["frozen_files_untouched"] = True
    (MET / "exp22_ps40_engineering_audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
