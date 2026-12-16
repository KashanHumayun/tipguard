"""Engineering audit of A18 arm C = PS40 + DT1 + Azza's geometric rule, on the audited SO-HGB bundle (unchanged).
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/geom_engineering_audit.py
1. Train offline: P_C = max(dt1_np64_train_pdeg, 0.999*(G>2)) (G = Azza's g_series cache); CV; tau_internal must equal the bundle's.
   Saves geom_np64_train_pdeg.npz.
2. Streaming parity on ALL 150 official train scans (6 processes): online p_deg vs P_C (max abs) and trigger lines.
3. Per audit scan: G online vs Azza's own g_series (exact); causality audit (300/600; class_every=50); blind/minimal input;
   finalize identical; online final class vs offline SO-HGB at the internal change line; safeguards; quiet timing.
4. No-torch check through make_detector. Every bundle file byte-identical before/after."""
import hashlib, importlib.util, json, pickle, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import prime05_engineering_audit as PA  # noqa: E402
from dt1_engineering_audit import timing  # noqa: E402
from a18_geom import NS as AZZA  # noqa: E402  (her functions, SHA-checked source)
from src.models.classifier import class_probs  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.models.tipguard_ps40_dt1_geom import GEOM_SHA256, PS40DT1GeomDetector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
x5 = importlib.util.module_from_spec(spec); sys.modules["exp05run"] = x5; spec.loader.exec_module(x5)
harness, metrics, DP, FINAL, MET, sha = PA.harness, PA.metrics, PA.DP, PA.FINAL, PA.MET, PA.sha
BUNDLE = FINAL / "tipguard_ps40_dt1_sohgb_full.pkl"
BSHA = "836d3422985a8b89f6c29f321d5b149e7d0603166d0f87df73cf2b50c1ed09d9"


def stream(sid):
    fin = pickle.loads(BUNDLE.read_bytes()); e = {x["scan_id"]: x for x in labels("train")}[sid]
    tr, re = (np.array(a) for a in load_scan("train", sid)); info = harness.public_info(e, tr.shape)
    d = PS40DT1GeomDetector(dict(info), fin); p = np.empty(tr.shape[0]); g = np.empty(tr.shape[0])
    for y in range(tr.shape[0]):
        p[y], _ = d.step(y, tr[y], re[y]); g[y] = d.last_g
    return sid, p, g, int(d.trig_int), bool(d.guard_disabled or d.dt1_disabled or d.geom_disabled)


def main():
    assert sha(BUNDLE) == BSHA
    before = {f.name: f.read_bytes() for f in FINAL.glob("*.pkl")}
    fin = pickle.loads(before[BUNDLE.name]); ents = {e["scan_id"]: e for e in labels("train")}
    with np.load(DP / "exp22" / "dt1_np64_train_pdeg.npz") as a:
        PA_ = {s: a[s] for s in ents}
    with np.load(DP / "exp22" / "geomG_train.npz") as a:
        GG = dict(zip([str(v) for v in a["ids"]], a["G"]))
    P = {s: np.maximum(PA_[s], np.where(GG[s] > 2.0, 0.999, 0.0)) for s in ents}
    res = dict(bundle_sha256=BSHA, geometric_guard_sha256=GEOM_SHA256)
    res["train"], _ = PA.cv_summary(P, ents)
    tau = float(metrics.calibrate_threshold([float(P[s].max()) for s in ents if ents[s]["degradation_class"] == 0], 0.05))
    res["tau_internal"], res["tau_internal_bundle"] = tau, float(fin["tau_internal"])
    assert tau == fin["tau_internal"], (tau, fin["tau_internal"])
    np.savez_compressed(DP / "exp22" / "geom_np64_train_pdeg.npz", **P)
    print("train:", json.dumps(res), flush=True)
    with ProcessPoolExecutor(6) as pool:
        S = {sid: (p, g, t, sf) for sid, p, g, t, sf in pool.map(stream, list(ents), chunksize=2)}
    dmax = max(float(np.max(np.abs(S[s][0] - P[s]))) for s in ents)
    gdiff = max(float(np.max(np.abs(np.nan_to_num(S[s][1], neginf=-1e9) - np.nan_to_num(GG[s], neginf=-1e9)))) for s in ents)
    trig_off = {s: int(np.argmax(P[s] >= tau)) if (P[s] >= tau).any() else -1 for s in ents}
    res["stream150"] = dict(max_abs_online_vs_offline=dmax, max_abs_G_online_vs_azza_g_series=gdiff,
                            trig_internal_mismatch=[s for s in ents if trig_off[s] != S[s][2]], safeguards_fired=[s for s in ents if S[s][3]])
    print("stream150:", json.dumps(res["stream150"]), flush=True)
    assert dmax <= 1e-6 and gdiff == 0.0 and not res["stream150"]["trig_internal_mismatch"]
    fired = [s for s in ents if ents[s]["degradation_class"] > 0 and (GG[s] > 2).any()]
    scans = ["scan_train_010", "scan_train_038", "scan_train_044", "scan_train_018", "scan_train_000", "scan_train_135"] + \
            [s for s in fired if ents[s]["pixel_size_nm"] == 5.0][:1]
    fac, fac50, fac_b = PS40DT1GeomDetector.factory(fin), PS40DT1GeomDetector.factory(dict(fin, class_every=50)), TipGuardDetector.factory(fin)
    res["scans"] = {}
    for sid in dict.fromkeys(scans):
        e = ents[sid]; tr, re = (np.array(a) for a in load_scan("train", sid)); info = harness.public_info(e, tr.shape)
        g_azza = AZZA["g_series"](tr, re, e["pixel_size_nm"])
        r_on = harness.run_scan(fac, tr, re, info)
        d = fac(dict(info)); bd = fac_b(dict(info)); gl = []
        for y in range(tr.shape[0]):
            d.step(y, tr[y], re[y]); bd.step(y, tr[y], re[y]); gl.append(d.last_g)
        change = d.trig_int if d.trig_int >= 0 else d.peak_line
        _, dd = x5.desc_job((e, [int(change)]))
        off = class_probs(d.p_peak, fin["classifier"].predict_proba(dd[int(change)], e["pixel_size_nm"]))
        harness.audit_causality(fac, tr, re, info, r_on, [300, 600], seed=20261215)
        r50 = harness.run_scan(fac50, tr, re, info)
        harness.audit_causality(fac50, tr, re, info, r50, [150, 300, 600, 899], seed=20261215)
        blind = {k: v for k, v in info.items() if k not in ("sample_source", "sample_category", "scan_id")}
        minimal = {"pixel_size_nm": info["pixel_size_nm"], "n_lines": info["n_lines"], "n_columns": info["n_columns"]}
        same = {nm: bool(np.array_equal((r := harness.run_scan(fac, tr, re, inf))["p_deg"], r_on["p_deg"]) and np.array_equal(r["class_probs"], r_on["class_probs"]))
                for nm, inf in (("blind", blind), ("minimal", minimal))}
        f1, f2 = d.finalize(), bd.finalize()
        res["scans"][sid] = dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], onset=e["onset_line"], first_G_row=int(np.argmax(g_azza > 2)) if (g_azza > 2).any() else -1,
                                 G_online_equals_azza=bool(np.array_equal(np.array(gl), g_azza)), max_abs_online_vs_offline=float(np.max(np.abs(r_on["p_deg"] - P[sid]))),
                                 change_line=int(change), final_class=int(np.argmax(r_on["class_probs"][-1])), max_abs_class_online_vs_offline=float(np.max(np.abs(off - r_on["class_probs"][-1]))),
                                 causality_audit="passed (300/600; class_every=50: 150/300/600/899)", blind_input_identical=same,
                                 finalize_identical_to_bagD_full=bool(np.array_equal(f1["tip_radius_per_line"], f2["tip_radius_per_line"]) and np.array_equal(f1["surface"], f2["surface"])),
                                 safeguards_fired=bool(d.guard_disabled or d.dt1_disabled or d.geom_disabled), timing=timing(fac, tr, re, info))
        print(sid, json.dumps(res["scans"][sid]), flush=True)
    code = ("import sys, importlib.abc\nclass _B(importlib.abc.MetaPathFinder):\n    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'torch' or n.startswith('torch.'):\n            raise ImportError('blocked')\nsys.meta_path.insert(0, _B())\n"
            "import numpy as np\nsys.path.insert(0, '.')\nfrom src.models.tipguard_ps40_dt1_geom import make_detector\n"
            "from src.preprocessing.decode_cache import load_scan\ntr, re = (np.array(a) for a in load_scan('train', 'scan_train_135'))\n"
            "d = make_detector({'pixel_size_nm': 1.0, 'n_lines': 1024, 'n_columns': 1024})\nout = [d.step(y, tr[y], re[y]) for y in range(1024)]\n"
            "print('ok', type(d.clf).__name__, round(max(o[0] for o in out), 4), [round(float(v), 3) for v in out[-1][1]], [m for m in sys.modules if m.split('.')[0] == 'torch'])\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    res["no_torch"] = dict(returncode=r.returncode, stdout=r.stdout.strip()[-300:], stderr=r.stderr.strip()[-300:])
    print("no torch:", res["no_torch"], flush=True)
    assert all((FINAL / f).read_bytes() == b for f, b in before.items())
    res["bundles_untouched"] = sorted(before)
    (MET / "exp22_geom_engineering_audit.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
