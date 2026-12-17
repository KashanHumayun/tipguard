"""[A13 at DEPLOYED streaming triggers of arm C and arm C+N1 (stale-cache correction); same arms, same code, no new selection]
A13: synthetic-trained type classifier, evaluated by official-train 5-fold CV at bagD and Fusion triggers.
Stage 1 caches exp05 descriptors for synthTrain/synthTrain2 degraded scans at onset + lags; stage 2 fits the arms."""
import importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from src import paths  # noqa: E402
from src.evaluation import cv_eval  # noqa: E402
from src.features.line_features import image_features  # noqa: E402
from src.models.classifier import descriptors_from_arrays, main_rows  # noqa: E402
paths.use_official_code()
from evaluation import metrics  # noqa: E402
from evaluation.baseline import apparent_log_radius  # noqa: E402
spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
x5 = importlib.util.module_from_spec(spec); sys.modules["exp05run"] = x5; spec.loader.exec_module(x5)
DP = paths.DATA_PROCESSED; POOL = ("synthTrain", "synthTrain2"); CACHE = DP / "exp05" / "a13_synth_descriptors.npz"


def synth_job(args):
    name, e = args
    with np.load(DP / "synth" / name / f"{e['scan_id']}.npz") as a:
        t, r = a["height_trace"], a["height_retrace"]
    p = e["pixel_size_nm"]
    main = main_rows(np.asarray(t, np.float64), np.asarray(r, np.float64))
    F = image_features(np.asarray(t), np.asarray(r), p).astype(np.float64)
    cert = np.array([apparent_log_radius(t[y], r[y], p) for y in range(t.shape[0])])
    return e["scan_id"], {min(e["onset_line"] + l, 1000): descriptors_from_arrays(main, F, cert, min(e["onset_line"] + l, 1000), 1023, p) for l in x5.LAGS_AUG}


def stage1():
    jobs = []
    for n in POOL:
        for e in json.loads((DP / "exp09" / "feats" / n / "_entries.json").read_text()):
            if e["degradation_class"] > 0:
                jobs.append((n, e))
    out = {}
    with ProcessPoolExecutor(4) as pool:
        for k, (sid, dd) in enumerate(pool.map(synth_job, jobs, chunksize=8)):
            for c, v in dd.items():
                out[f"{sid}__{c}"] = v
            if k % 200 == 0:
                print("desc", k, len(jobs), flush=True)
    np.savez(CACHE, **out)
    meta = {e["scan_id"]: dict(cls=e["degradation_class"], onset=e["onset_line"], pitch=e["pixel_size_nm"]) for _, e in jobs}
    (DP / "exp05" / "a13_synth_meta.json").write_text(json.dumps(meta))


def f1s(cm):
    cm = np.asarray(cm, float); tp = np.diag(cm)
    return [round(float(2 * tp[k] / (cm[k].sum() + cm[:, k].sum())) if (cm[k].sum() + cm[:, k].sum()) > 0 else 0.0, 3) for k in range(cm.shape[0])]


def stage2():
    import a12_common as C
    ents = {e["scan_id"]: e for e in C.load("train")[0]}
    es, Lb, Lg = C.load("train"); folds = cv_eval.fold_of()
    trig = {}
    for det, f in (("C", "stream_train_pdeg_C.npz"), ("C+N1", "stream_train_pdeg_CN1.npz"), ("A", "stream_train_pdeg_A.npz"), ("Fusion", "stream_train_pdeg_Fusion.npz")):
        with np.load(DP / "exp22" / f) as a:
            trig[det] = cv_eval._rows({s: a[s] for s in ents}, None).set_index("scan_id").trig.to_dict()
    D = {}
    z = np.load(x5.OUT / "descriptors.npz")
    for k in z.files:
        s, c = k.rsplit("__", 1); D.setdefault(s, {})[int(c)] = z[k]
    need = {}
    for t in trig.values():
        for s in ents:
            if t[s] >= 0 and int(t[s]) not in D.get(s, {}):
                need.setdefault(s, set()).add(int(t[s]))
    with ProcessPoolExecutor(2) as pool:
        for s, dd in pool.map(x5.desc_job, [(ents[s], sorted(v)) for s, v in need.items()]):
            D.setdefault(s, {}).update(dd)
    sm = json.loads((DP / "exp05" / "a13_synth_meta.json").read_text()); sz = np.load(CACHE)
    XS, yS, pS = [], [], []
    for k in sz.files:
        s = k.rsplit("__", 1)[0]; XS.append(sz[k]); yS.append(sm[s]["cls"]); pS.append(sm[s]["pitch"])
    XS, yS, pS = np.array(XS), np.array(yS), np.array(pS)
    deg = [s for s in ents if ents[s]["degradation_class"] > 0]
    ids = list(ents); t5 = np.array([ents[s]["degradation_class"] for s in ids])
    arms = {"R-LR": ("LR_aug", False, True), "S-LR": ("LR_aug", True, False), "SO-LR": ("LR_aug", True, True),
            "S-HGB": ("HGB_aug", True, False), "SO-HGB": ("HGB_aug", True, True)}
    rng = np.random.default_rng(20261215); idx = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
    res, pred = {}, {}
    for det in ("A", "C", "C+N1", "Fusion"):
        for arm, (kind, use_s, use_o) in arms.items():
            cl = {}
            for f in range(cv_eval.N_FOLDS):
                X, y, pt = [], [], []
                if use_o:
                    for s in [s for s in deg if folds[s] != f]:
                        for l in x5.LAGS_AUG:
                            X.append(D[s][min(ents[s]["onset_line"] + l, 1000)]); y.append(ents[s]["degradation_class"]); pt.append(ents[s]["pixel_size_nm"])
                X, y, pt = np.array(X).reshape(-1, XS.shape[1]), np.array(y, int), np.array(pt, float)
                if use_s:
                    X, y, pt = np.vstack([X, XS]), np.r_[y, yS], np.r_[pt, pS]
                m = x5.fit(kind, X, y, pt)
                for s in [s for s in ids if folds[s] == f]:
                    t = trig[det][s]
                    cl[s] = 0 if t < 0 else 1 + int(np.argmax(x5.predict(m, D[s][int(t)], ents[s]["pixel_size_nm"])))
            p = np.array([cl[s] for s in ids]); pred[(det, arm)] = p
            bs = [metrics.macro_f1(t5[i], p[i]) for i in idx]
            res.setdefault(det, {})[arm] = dict(macro_f1=round(float(metrics.macro_f1(t5, p)), 4), ci95=np.percentile(bs, [2.5, 97.5]).round(3).tolist(),
                                                f1_by_class=f1s(metrics.confusion_matrix(t5, p)),
                                                confusion=metrics.confusion_matrix(t5, p).tolist())
        for arm in arms:
            d = [metrics.macro_f1(t5[i], pred[(det, arm)][i]) - metrics.macro_f1(t5[i], pred[(det, "R-LR")][i]) for i in idx]
            res[det][arm]["vs_R-LR"] = dict(diff=round(res[det][arm]["macro_f1"] - res[det]["R-LR"]["macro_f1"], 4), ci95=np.percentile(d, [2.5, 97.5]).round(3).tolist())
            print(det, arm, res[det][arm]["macro_f1"], res[det][arm]["ci95"], "vs R-LR", res[det][arm]["vs_R-LR"], flush=True)
    (paths.RESULTS / "metrics" / "exp22_a13_classifier_deployed.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    assert CACHE.exists()
    stage2()
