"""Engineering audit of A19 arm C+N1 (CN1Detector) on the audited bundle 836d (unchanged).
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/cn1_engineering_audit.py
1. Stream ALL 150 official train scans; compare with the offline arm max(stream C, 0.90 * any(N1 flags from the package's
   streaming class, a19_flags_train)): max abs and internal-trigger mismatches. Saves stream_train_pdeg_CN1.npz.
2. Audit scans (N1-firing 5 nm double tips, the two DT2 row-191 scans, a 1 nm scan, a clean scan): official audit_causality
   (300/600; class_every=50: 150/300/600/899), blind/minimal input, finalize identical, safeguards, quiet timing.
3. No-torch import through make_detector. Bundle files byte-identical before/after."""
import json, pickle, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE))
import prime05_engineering_audit as PA  # noqa: E402
from dt1_engineering_audit import timing  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.models.tipguard_c_n1 import N1_SHA256, CN1Detector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
harness, DP, FINAL, MET, sha = PA.harness, PA.DP, PA.FINAL, PA.MET, PA.sha
BUNDLE = FINAL / "tipguard_ps40_dt1_sohgb_full.pkl"; BSHA = "836d3422985a8b89f6c29f321d5b149e7d0603166d0f87df73cf2b50c1ed09d9"


def stream(sid):
    b = pickle.loads(BUNDLE.read_bytes()); e = {x["scan_id"]: x for x in labels("train")}[sid]
    tr, re = (np.array(a) for a in load_scan("train", sid))
    d = CN1Detector({"pixel_size_nm": e["pixel_size_nm"], "n_lines": 1024, "n_columns": 1024}, b)
    p = np.array([d.step(y, tr[y], re[y])[0] for y in range(1024)])
    return sid, p, int(d.trig_int), bool(d.guard_disabled or d.dt1_disabled or d.geom_disabled or d.n1_disabled)


def main():
    assert sha(BUNDLE) == BSHA
    before = {f.name: f.read_bytes() for f in FINAL.glob("*.pkl")}; fin = pickle.loads(before[BUNDLE.name])
    ents = {e["scan_id"]: e for e in labels("train")}; ids = list(ents)
    with np.load(DP / "exp22" / "stream_train_pdeg_C.npz") as a:
        PC = {s: a[s] for s in ids}
    with np.load(DP / "exp22" / "a19_flags_train.npz") as a:
        N1F = dict(zip([str(v) for v in a["ids"]], a["n1"]))
    OFF = {s: np.maximum(PC[s], 0.9 * N1F[s]) for s in ids}
    with ProcessPoolExecutor(6) as pool:
        S = {sid: (p, t, sf) for sid, p, t, sf in pool.map(stream, ids, chunksize=2)}
    np.savez_compressed(DP / "exp22" / "stream_train_pdeg_CN1.npz", **{s: S[s][0] for s in ids})
    tau = fin["tau_internal"]
    toff = {s: int(np.argmax(OFF[s] >= tau)) if (OFF[s] >= tau).any() else -1 for s in ids}
    res = dict(bundle_sha256=BSHA, n1_companion_sha256=N1_SHA256,
               stream150=dict(max_abs_online_vs_offline=max(float(np.max(np.abs(S[s][0] - OFF[s]))) for s in ids),
                              trig_internal_mismatch=[s for s in ids if S[s][1] != toff[s]], safeguards_fired=[s for s in ids if S[s][2]],
                              n1_scans=[s for s in ids if N1F[s].any()]))
    print("stream150:", json.dumps(res["stream150"]), flush=True)
    assert res["stream150"]["max_abs_online_vs_offline"] <= 1e-9 and not res["stream150"]["trig_internal_mismatch"]
    fac, fac50, fac_b = CN1Detector.factory(fin), CN1Detector.factory(dict(fin, class_every=50)), TipGuardDetector.factory(fin)
    res["scans"] = {}
    for sid in ("scan_train_021", "scan_train_051", "scan_train_038", "scan_train_012", "scan_train_044", "scan_train_010"):
        e = ents[sid]; tr, re = (np.array(a) for a in load_scan("train", sid)); info = harness.public_info(e, tr.shape)
        r_on = harness.run_scan(fac, tr, re, info)
        harness.audit_causality(fac, tr, re, info, r_on, [300, 600], seed=20261215)
        r50 = harness.run_scan(fac50, tr, re, info)
        harness.audit_causality(fac50, tr, re, info, r50, [150, 300, 600, 899], seed=20261215)
        blind = {k: v for k, v in info.items() if k not in ("sample_source", "sample_category", "scan_id")}
        minimal = {"pixel_size_nm": info["pixel_size_nm"], "n_lines": info["n_lines"], "n_columns": info["n_columns"]}
        same = {nm: bool(np.array_equal((r := harness.run_scan(fac, tr, re, inf))["p_deg"], r_on["p_deg"]) and np.array_equal(r["class_probs"], r_on["class_probs"]))
                for nm, inf in (("blind", blind), ("minimal", minimal))}
        d, bd = fac(dict(info)), fac_b(dict(info))
        for y in range(tr.shape[0]):
            d.step(y, tr[y], re[y]); bd.step(y, tr[y], re[y])
        f1, f2 = d.finalize(), bd.finalize()
        res["scans"][sid] = dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], onset=e["onset_line"], n1_rows=np.flatnonzero(N1F[sid]).tolist()[:5],
                                 online_equals_stream150=bool(np.array_equal(r_on["p_deg"], S[sid][0])), final_class=int(np.argmax(r_on["class_probs"][-1])),
                                 causality_audit="passed (300/600; class_every=50: 150/300/600/899)", blind_input_identical=same,
                                 finalize_identical_to_bagD_full=bool(np.array_equal(f1["tip_radius_per_line"], f2["tip_radius_per_line"]) and np.array_equal(f1["surface"], f2["surface"])),
                                 safeguards_fired=bool(d.guard_disabled or d.dt1_disabled or d.geom_disabled or d.n1_disabled), timing=timing(fac, tr, re, info))
        print(sid, json.dumps(res["scans"][sid]), flush=True)
    code = ("import sys, importlib.abc\nclass _B(importlib.abc.MetaPathFinder):\n    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'torch' or n.startswith('torch.'):\n            raise ImportError('blocked')\nsys.meta_path.insert(0, _B())\n"
            "import numpy as np\nsys.path.insert(0, '.')\nfrom src.models.tipguard_c_n1 import make_detector\n"
            "from src.preprocessing.decode_cache import load_scan\ntr, re = (np.array(a) for a in load_scan('train', 'scan_train_021'))\n"
            "d = make_detector({'pixel_size_nm': 5.0, 'n_lines': 1024, 'n_columns': 1024})\nout = [d.step(y, tr[y], re[y]) for y in range(1024)]\n"
            "print('ok', type(d.clf).__name__, round(max(o[0] for o in out), 4), [round(float(v), 3) for v in out[-1][1]], [m for m in sys.modules if m.split('.')[0] == 'torch'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    res["no_torch"] = dict(returncode=r.returncode, stdout=r.stdout.strip()[-300:], stderr=r.stderr.strip()[-300:])
    print("no torch:", res["no_torch"], flush=True)
    assert all((FINAL / f).read_bytes() == b for f, b in before.items())
    res["bundles_untouched"] = sorted(before)
    (MET / "exp22_cn1_engineering_audit.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
