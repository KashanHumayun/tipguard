"""Integrated engineering checks of the provisional finalist bundle PS40 + DT1 + SO-HGB + E5 (tipguard_ps40_dt1_sohgb_full.pkl).
Per scan (the 5 DT1-audit scans): p_deg identical to the audited PS40+DT1 bundle (the classifier must not change detection);
online final class vector vs offline (exp05 descriptors at the internal change line -> SO-HGB); audit_causality with typing at
the last line and every 50 lines; blind input; finalize identical; quiet timing; then the no-torch check."""
import hashlib, importlib.util, json, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import prime05_engineering_audit as PA  # noqa: E402
from dt1_engineering_audit import timing  # noqa: E402
from src.models.classifier import class_probs  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.models.tipguard_ps40_dt1 import PS40DT1Detector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
x5 = importlib.util.module_from_spec(spec); sys.modules["exp05run"] = x5; spec.loader.exec_module(x5)
harness, FINAL, MET, sha = PA.harness, PA.FINAL, PA.MET, PA.sha
SCANS = ["scan_train_010", "scan_train_038", "scan_train_044", "scan_train_018", "scan_train_000"]


def main():
    fb = FINAL / "tipguard_ps40_dt1_sohgb_full.pkl"; fin = pickle.loads(fb.read_bytes())
    ref = pickle.loads((FINAL / "tipguard_ps40_dt1_full.pkl").read_bytes())
    res = dict(bundle_sha256=sha(fb), scans={})
    ents = {e["scan_id"]: e for e in labels("train")}
    fac, fac50, fac_ref, fac_b = (PS40DT1Detector.factory(fin), PS40DT1Detector.factory(dict(fin, class_every=50)),
                                  PS40DT1Detector.factory(ref), TipGuardDetector.factory(fin))
    for sid in SCANS:
        e = ents[sid]; tr, re = (np.array(a) for a in load_scan("train", sid)); info = harness.public_info(e, tr.shape)
        r_on = harness.run_scan(fac, tr, re, info); r_ref = harness.run_scan(fac_ref, tr, re, info)
        same_p = bool(np.array_equal(r_on["p_deg"], r_ref["p_deg"]))
        d = fac(dict(info)); bd = fac_b(dict(info))
        for y in range(tr.shape[0]):
            d.step(y, tr[y], re[y]); bd.step(y, tr[y], re[y])
        change = d.trig_int if d.trig_int >= 0 else d.peak_line
        _, dd = x5.desc_job((e, [int(change)]))
        off = class_probs(d.p_peak, fin["classifier"].predict_proba(dd[int(change)], e["pixel_size_nm"]))
        d_cls = float(np.max(np.abs(off - r_on["class_probs"][-1])))
        harness.audit_causality(fac, tr, re, info, r_on, [300, 600], seed=20261215)
        r50 = harness.run_scan(fac50, tr, re, info)
        harness.audit_causality(fac50, tr, re, info, r50, [150, 300, 600, 899], seed=20261215)
        blind = {k: v for k, v in info.items() if k not in ("sample_source", "sample_category", "scan_id")}
        minimal = {"pixel_size_nm": info["pixel_size_nm"], "n_lines": info["n_lines"], "n_columns": info["n_columns"]}
        same = {nm: bool(np.array_equal((r := harness.run_scan(fac, tr, re, inf))["p_deg"], r_on["p_deg"]) and np.array_equal(r["class_probs"], r_on["class_probs"]))
                for nm, inf in (("blind", blind), ("minimal", minimal))}
        f1, f2 = d.finalize(), bd.finalize()
        res["scans"][sid] = dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], p_deg_identical_to_ps40_dt1=same_p, change_line=int(change),
                                 final_class=int(np.argmax(r_on["class_probs"][-1])), max_abs_class_online_vs_offline=d_cls,
                                 causality_audit="passed (300/600; class_every=50: 150/300/600/899)", blind_input_identical=same,
                                 finalize_identical_to_bagD_full=bool(np.array_equal(f1["tip_radius_per_line"], f2["tip_radius_per_line"]) and np.array_equal(f1["surface"], f2["surface"])),
                                 safeguards_fired=bool(d.guard_disabled or d.dt1_disabled), timing=timing(fac, tr, re, info))
        print(sid, json.dumps(res["scans"][sid]), flush=True)
    code = ("import sys, os, importlib.abc\nclass _B(importlib.abc.MetaPathFinder):\n    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'torch' or n.startswith('torch.'):\n            raise ImportError('blocked')\nsys.meta_path.insert(0, _B())\n"
            "os.environ['TIPGUARD_DT1_BUNDLE'] = 'data/processed/final/tipguard_ps40_dt1_sohgb_full.pkl'\n"
            "import numpy as np\nsys.path.insert(0, '.')\nfrom src.models.tipguard_ps40_dt1 import make_detector\n"
            "from src.preprocessing.decode_cache import load_scan\ntr, re = (np.array(a) for a in load_scan('train', 'scan_train_044'))\n"
            "d = make_detector({'pixel_size_nm': 1.0, 'n_lines': 1024, 'n_columns': 1024})\nout = [d.step(y, tr[y], re[y]) for y in range(1024)]\n"
            "print('ok', type(d.clf).__name__, round(max(o[0] for o in out), 4), [round(float(v), 3) for v in out[-1][1]], [m for m in sys.modules if m.split('.')[0] == 'torch'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    res["no_torch"] = dict(returncode=r.returncode, stdout=r.stdout.strip()[-300:], stderr=r.stderr.strip()[-300:])
    print("no torch:", res["no_torch"], flush=True)
    (MET / "exp22_final_engineering_audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
