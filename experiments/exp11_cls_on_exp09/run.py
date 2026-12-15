"""EXP11: exp05 classifier (fold-trained) on exp09 trigger lines. PYTHONPATH=. .venv/bin/python experiments/exp11_cls_on_exp09/run.py"""
import importlib.util, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from src import paths
from src.evaluation import cv_eval
from src.preprocessing.decode_cache import labels
spec = importlib.util.spec_from_file_location("exp05run", paths.PROJECT_ROOT / "experiments/exp05_classify/run.py")
import sys
x5 = importlib.util.module_from_spec(spec); sys.modules['exp05run'] = x5; spec.loader.exec_module(x5)
from evaluation import metrics

ROOT = paths.PROJECT_ROOT; MET = paths.RESULTS / "metrics"
OUT = paths.DATA_PROCESSED / "exp11"; CFG = str(ROOT / "experiments/exp11_cls_on_exp09/config.json")
LB = MET / "leaderboard"

def main():
    ents = labels("train"); E = {e["scan_id"]: e for e in ents}
    folds = cv_eval.fold_of()
    pdeg = {k: v for k, v in np.load(paths.DATA_PROCESSED / "exp09/pdeg_exp09_synth_hgb.npz").items()}
    pdeg = {s: np.asarray(pdeg[s], np.float64) for s in E}
    ref = pd.read_csv(LB / "exp09_synth_hgb_per_scan.csv").set_index("scan_id")
    ms = json.loads((LB / "exp09_synth_hgb.json").read_text())["ms_per_line"]
    # sanity: recompute trig with evaluate's protocol
    chk = cv_eval._rows(pdeg, None).set_index("scan_id").trig
    assert (chk.loc[ref.index] == ref.trig).all(), "trigger mismatch"
    trig = ref.trig.to_dict()
    # descriptors: exp05 cache (oracle lags) + exp09 trigger lines
    D = {}
    z = np.load(x5.OUT / "descriptors.npz")
    for k in z.files:
        s, c = k.rsplit("__", 1); D.setdefault(s, {})[int(c)] = z[k]
    need = [(E[s], [int(trig[s])]) for s in E if trig[s] >= 0 and int(trig[s]) not in D.get(s, {})]
    with ProcessPoolExecutor(2) as pool:
        for s, d in pool.map(x5.desc_job, need):
            D.setdefault(s, {}).update(d)
    deg = [s for s in E if E[s]["degradation_class"] > 0]
    t5 = np.array([E[s]["degradation_class"] for s in E]); ids = list(E)
    res = {}
    for kind, name in (("LR_aug", "LR"), ("HGB_aug", "HGB")):
        cl = {}
        for f in range(cv_eval.N_FOLDS):
            X, y, pt = [], [], []
            for s in [s for s in deg if folds[s] != f]:
                for l in x5.LAGS_AUG:
                    X.append(D[s][min(E[s]["onset_line"] + l, 1000)]); y.append(E[s]["degradation_class"]); pt.append(E[s]["pixel_size_nm"])
            m = x5.fit(kind, np.array(X), np.array(y), pt)
            for s in [s for s in E if folds[s] == f]:
                v = np.zeros(5)
                if trig[s] >= 0:
                    v[1:] = x5.predict(m, D[s][int(trig[s])], E[s]["pixel_size_nm"])
                v[1:] = v[1:] / max(v[1:].sum(), 1e-12) if v[1:].sum() > 0 else 0.25
                cl[s] = v
        meth = f"exp11_exp09+{name}"
        rep = cv_eval.evaluate(meth, pdeg, cl, ms_per_line=ms, trained=False, config_path=CFG,
                               notes="exp09 detector + exp05 classifier (fold-trained) on exp09 triggers. trained=False: detector is untrained on official data and the classifier does not affect tau.")
        p5 = np.array([0 if trig[s] < 0 else 1 + int(np.argmax(cl[s][1:])) for s in ids])
        assert abs(metrics.macro_f1(t5, p5) - rep["macro_f1"]) < 1e-9
        rng = np.random.default_rng(20261215); n = len(ids)
        bs = [metrics.macro_f1(t5[i], p5[i]) for i in (rng.integers(0, n, n) for _ in range(2000))]
        cm = metrics.confusion_matrix(t5, p5)
        trg = [s for s in deg if trig[s] >= 0]
        res[name] = dict(macro_f1=rep["macro_f1"], ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         f1_by_class=rep["f1_by_class"], confusion_5x5_true_by_pred=cm.tolist(),
                         acc4_on_triggered_degraded=float(np.mean([1 + int(np.argmax(cl[s][1:])) == E[s]["degradation_class"] for s in trg])),
                         n_triggered_degraded=len(trg))
        print(name, json.dumps(res[name]))
    (MET / "exp11_cls_on_exp09.json").write_text(json.dumps(res, indent=1))
    cv_eval.build_leaderboard()

if __name__ == "__main__":
    main()
