"""EXP22 part 2: build and verify the full TipGuard bundle (frozen bagD + type classifier + E5 reconstruction).

  OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python experiments/exp22_integrate/build_full.py

bagD (members, k=1, clip 5, s0 10) and the way p_deg is computed are NOT touched: data/processed/final/tipguard_bagD.pkl
is only read. Added to the bundle (data/processed/final/tipguard_full.pkl, git-ignored):
  * classifier: exp05 LR_aug fitted on ALL 150 official-train scans (degraded ones, lags 0/25/50/100 after onset),
  * radius_model: exp06 E5 (HistGradientBoostingRegressor) fitted on all 60 class 1-2 train scans,
  * tau_internal: official calibrate_threshold (5 %) on the 30 train clean peaks of bagD; only used as the change-line
    reference for the type descriptors (the scorer's own tau is applied by the scorer).
Verification on scans 010, 038, 005, 032: online p_deg == offline p_deg (<= 1e-9) and == bagD-only detector (exact),
official audit_causality (also with the classifier run every 50 lines), streaming bounds/descriptors vs offline caches,
timing. Official val is not used.
"""
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
sys.path.insert(0, str(ROOT / "experiments" / "exp20_selection"))
from src import paths  # noqa: E402
from src.models.classifier import descriptors_from_arrays  # noqa: E402
from src.models.tipguard import TipGuardDetector  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402
import obs_eval as O  # noqa: E402
from select_and_compare import P_of, llr_stream  # noqa: E402

paths.use_official_code()
from evaluation import harness, metrics  # noqa: E402

FINAL = paths.DATA_PROCESSED / "final"
MET = paths.RESULTS / "metrics"
SCANS = ("scan_train_010", "scan_train_038", "scan_train_005", "scan_train_032")


def load_x5():
    spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["exp05run"] = m
    spec.loader.exec_module(m)
    return m


def fit_classifier(x5, E):
    z = np.load(x5.OUT / "descriptors.npz")
    D = {}
    for k in z.files:
        s, c = k.rsplit("__", 1)
        D.setdefault(s, {})[int(c)] = z[k]
    X, y, pt = [], [], []
    for s, e in E.items():
        if e["degradation_class"] > 0:
            for l in x5.LAGS_AUG:
                X.append(D[s][min(e["onset_line"] + l, 1000)]); y.append(e["degradation_class"]); pt.append(e["pixel_size_nm"])
    kind, clf = x5.fit("LR_aug", np.array(X), np.array(y), pt)
    assert kind == "lr"
    return clf, len(y)


def fit_e5(E):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.models.reconstruction import offline_line_features
    truth = np.load(paths.DATA_PROCESSED / "exp06" / "radius_truth_train.npz")
    X, y = [], []
    for s in truth.files:
        with np.load(paths.DATA_PROCESSED / "exp03" / "bounds_train" / f"{s}.npz") as b:
            X.append(offline_line_features(b["cert"].astype(float), b["flank"].astype(float), E[s]["pixel_size_nm"])[::2])
        y.append(truth[s][::2])
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(np.concatenate(X), np.concatenate(y))
    return model, len(truth.files)


def main():
    FINAL.mkdir(parents=True, exist_ok=True)
    bag_path = FINAL / "tipguard_bagD.pkl"
    bag_bytes = bag_path.read_bytes()
    bag = pickle.loads(bag_bytes)
    assert bag["k"] == 1.0 and bag["clip"] == 5.0 and bag["s0"] == 10.0 and len(bag["members"]) == 9
    ents = labels("train")
    E = {e["scan_id"]: e for e in ents}
    es_t, X_t = O.load("train")
    P = P_of(llr_stream(bag["members"], X_t), bag["k"])
    peaks = [float(P[s].max()) for s, e in E.items() if e["degradation_class"] == 0]
    tau_int = metrics.calibrate_threshold(peaks, 0.05)
    x5 = load_x5()
    clf, n_rows = fit_classifier(x5, E)
    saved = json.loads((x5.OUT / "type_classifier_LR_aug_alltrain.json").read_text())
    clf_vs_exp05 = float(max(np.max(np.abs(np.asarray(saved[k]) - getattr(clf, k))) for k in ("mean", "scale", "coef", "intercept")))
    e5, n_e5 = fit_e5(E)
    full = dict(bag, name="tipguard_full", classifier=clf, radius_model=e5, tau_internal=float(tau_int),
                provenance=bag["provenance"] + "; LR_aug type classifier on all 150 train scans (exp05); E5 radius model on 60 class 1-2 train scans (exp06)")
    (FINAL / "tipguard_full.pkl").write_bytes(pickle.dumps(full))
    assert bag_path.read_bytes() == bag_bytes  # bagD file untouched
    print(f"tau_internal {tau_int:.6f}; classifier rows {n_rows}, |coef - exp05 saved| max {clf_vs_exp05:.2e}; E5 scans {n_e5}", flush=True)

    fac_full = TipGuardDetector.factory(pickle.loads((FINAL / "tipguard_full.pkl").read_bytes()))
    fac_bag = TipGuardDetector.factory(bag)
    out = dict(tau_internal=float(tau_int), n_classifier_rows=n_rows, n_e5_scans=n_e5, classifier_vs_exp05_saved_max_abs=clf_vs_exp05, scans={})
    for sid in SCANS:
        e = E[sid]
        tr, re = (np.array(a) for a in load_scan("train", sid))
        info = harness.public_info(e, tr.shape)
        res = harness.run_scan(fac_full, tr, re, info)
        ref = harness.run_scan(fac_bag, tr, re, info)
        d_off = float(np.max(np.abs(res["p_deg"] - P[sid])))
        d_bag = float(np.max(np.abs(res["p_deg"] - ref["p_deg"])))
        assert d_off <= 1e-9 and d_bag == 0.0, (sid, d_off, d_bag)
        # audit on the full detector (default: class decided at last line) + classifier run every 50 lines
        cuts = [300, 600]
        harness.audit_causality(fac_full, tr, re, info, res, cuts, seed=20261215)
        full50 = dict(full, class_every=50)
        fac50 = TipGuardDetector.factory(full50)
        res50 = harness.run_scan(fac50, tr, re, info)
        harness.audit_causality(fac50, tr, re, info, res50, cuts + [150, 899], seed=20261215)
        # timing: stream (all steps) and finalize separately
        det = fac_full(dict(info))
        t0 = time.perf_counter()
        for y in range(tr.shape[0]):
            det.step(y, tr[y], re[y])
        t_stream = time.perf_counter() - t0
        t0 = time.perf_counter()
        fin = det.finalize()
        t_fin = time.perf_counter() - t0
        # streaming bounds / descriptors vs offline caches
        with np.load(paths.DATA_PROCESSED / "exp03" / "bounds_train" / f"{sid}.npz") as b:
            cert_c, flank_c = b["cert"].astype(float), b["flank"].astype(float)
        db = float(max(np.nanmax(np.abs(np.asarray(det.cert) - cert_c)), np.nanmax(np.abs(np.asarray(det.flk) - flank_c))))
        change = det.trig_int if det.trig_int >= 0 else det.peak_line
        desc_on = det.acc.descriptors(change) if change >= 0 else None
        dd = None
        if desc_on is not None:
            main, F, cert = x5.scan_arrays(e)
            dd = float(np.max(np.abs(desc_on - descriptors_from_arrays(main, F, cert, change, 1023, e["pixel_size_nm"]))))
        cp = res["class_probs"][-1]
        out["scans"][sid] = dict(
            true_class=e["degradation_class"], pitch=e["pixel_size_nm"], max_abs_pdeg_online_vs_offline=d_off,
            max_abs_pdeg_full_vs_bagD_only=d_bag, audit="passed (cuts 300,600; and class_every=50 with cuts 150,300,600,899)",
            stream_ms_per_line=t_stream / tr.shape[0] * 1e3, finalize_seconds=t_fin,
            ms_per_line_incl_finalize=(t_stream + t_fin) / tr.shape[0] * 1e3,
            max_abs_bounds_vs_exp03_cache=db, max_abs_descriptors_vs_offline=dd, change_line=int(change),
            class_probs_last=[float(v) for v in cp], radius_range_nm=[float(fin["tip_radius_per_line"].min()), float(fin["tip_radius_per_line"].max())],
            surface_shape=list(fin["surface"].shape))
        print(sid, json.dumps(out["scans"][sid]), flush=True)
    ms = [v["stream_ms_per_line"] for v in out["scans"].values()]
    out["stream_ms_per_line_mean"] = float(np.mean(ms))
    out["ms_per_line_incl_finalize_mean"] = float(np.mean([v["ms_per_line_incl_finalize"] for v in out["scans"].values()]))
    (MET / "exp22_build_full.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
