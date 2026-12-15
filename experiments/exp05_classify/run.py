"""EXP05: degradation-type classification on TRAIN, shared 5-fold CV.

Run: PYTHONPATH=. .venv/bin/python experiments/exp05_classify/run.py
"""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src import paths
from src.evaluation import cv_eval
from src.models.classifier import (DESCRIPTOR_NAMES, TypeClassifier, descriptors_from_arrays,
                                   main_rows)
from src.preprocessing.decode_cache import labels, load_scan

paths.use_official_code()
from evaluation import metrics  # noqa: E402
from evaluation.baseline import apparent_log_radius  # noqa: E402

ROOT = paths.PROJECT_ROOT
CFG = json.loads((ROOT / "experiments/exp05_classify/config.json").read_text())
OUT = paths.DATA_PROCESSED / "exp05"
CERT = OUT / "cert"
CERT.mkdir(parents=True, exist_ok=True)
FEAT = paths.DATA_PROCESSED / "features" / "train"
MET, FIG = paths.RESULTS / "metrics", paths.RESULTS / "figures"
SEED = CFG["seed"]
NAMES4 = ["blunting", "fracture", "double_tip", "debris"]
LAGS_AUG = (0, 25, 50, 100)


def cert_one(e):
    p = CERT / f"{e['scan_id']}.npy"
    if not p.exists():
        t, r = load_scan("train", e["scan_id"])
        np.save(p, np.array([apparent_log_radius(t[y], r[y], e["pixel_size_nm"]) for y in range(t.shape[0])]))
    return e["scan_id"]


def scan_arrays(e):
    t, r = load_scan("train", e["scan_id"])
    main = main_rows(np.asarray(t, np.float64), np.asarray(r, np.float64))
    F = np.load(FEAT / f"{e['scan_id']}.npz")["F"].astype(np.float64)
    return main, F, np.load(CERT / f"{e['scan_id']}.npy")


def desc_job(args):
    e, lines = args
    main, F, cert = scan_arrays(e)
    return e["scan_id"], {int(c): descriptors_from_arrays(main, F, cert, c, 1023, e["pixel_size_nm"])
                          for c in lines}


def fit(kind, X, y, pitch):
    Xd = TypeClassifier.design(X, 0)
    Xd[:, -1] = (np.asarray(pitch) == 5.0).astype(float)
    if kind == "HGB_aug":
        return ("hgb", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                       random_state=SEED).fit(Xd, y))
    sc = StandardScaler().fit(Xd)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Xd), y)
    return ("lr", TypeClassifier(sc.mean_, sc.scale_, lr.coef_, lr.intercept_))


def predict(model, d, pitch):
    kind, m = model
    if kind == "lr":
        return m.predict_proba(d, pitch)
    x = TypeClassifier.design(d, 0)
    x[:, -1] = float(pitch == 5.0)
    return m.predict_proba(x)[0]


def main():
    ents = labels("train")
    E = {e["scan_id"]: e for e in ents}
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(cert_one, ents))
    folds = cv_eval.fold_of()

    # baseline triggers at per-fold tau (shared protocol)
    bp = {s: cv_eval.baseline_p(s)[0] for s in E}
    bdf = cv_eval._rows(bp, None).set_index("scan_id")
    trig = bdf.trig.to_dict()

    jobs = []
    for e in ents:
        lines = set()
        if e["degradation_class"] > 0:
            lines |= {min(e["onset_line"] + l, 1000) for l in LAGS_AUG}
        if trig[e["scan_id"]] >= 0:
            lines.add(int(trig[e["scan_id"]]))
        if lines:
            jobs.append((e, sorted(lines)))
    with ProcessPoolExecutor(2) as pool:
        D = dict(pool.map(desc_job, jobs))
    np.savez_compressed(OUT / "descriptors.npz", **{f"{s}__{c}": v for s, d in D.items() for c, v in d.items()})

    deg = [s for s in E if E[s]["degradation_class"] > 0]
    res, conf = {}, {}
    preds_all = {}
    for model_kind in ("LR_oracle", "LR_aug", "HGB_aug"):
        pred = {cond: {} for cond in ("oracle", "lag50", "baseline_trigger")}
        for f in range(cv_eval.N_FOLDS):
            tr = [s for s in deg if folds[s] != f]
            lags = (0,) if model_kind == "LR_oracle" else LAGS_AUG
            X, y, pt = [], [], []
            for s in tr:
                for l in lags:
                    X.append(D[s][min(E[s]["onset_line"] + l, 1000)])
                    y.append(E[s]["degradation_class"])
                    pt.append(E[s]["pixel_size_nm"])
            model = fit(model_kind, np.array(X), np.array(y), pt)
            for s in [s for s in E if folds[s] == f]:
                e = E[s]
                if e["degradation_class"] > 0:
                    pred["oracle"][s] = predict(model, D[s][e["onset_line"]], e["pixel_size_nm"])
                    pred["lag50"][s] = predict(model, D[s][min(e["onset_line"] + 50, 1000)], e["pixel_size_nm"])
                if trig[s] >= 0:
                    pred["baseline_trigger"][s] = predict(model, D[s][int(trig[s])], e["pixel_size_nm"])
        preds_all[model_kind] = pred
        r = {}
        for cond in ("oracle", "lag50"):
            t = np.array([E[s]["degradation_class"] for s in deg])
            p = np.array([1 + int(np.argmax(pred[cond][s])) for s in deg])
            cm = metrics.confusion_matrix(t, p)[1:, 1:]
            r[cond] = {"acc4": float((t == p).mean()),
                       "acc4_by_pitch": {f"{q:g}nm": float(np.mean([(1 + int(np.argmax(pred[cond][s]))) == E[s]["degradation_class"]
                                                             for s in deg if E[s]["pixel_size_nm"] == q])) for q in (1.0, 5.0)},
                       "confusion_4x4_true_by_pred": cm.tolist(),
                       "macro_f1_ideal_detector": metrics.macro_f1(
                           [E[s]["degradation_class"] for s in E],
                           [0 if E[s]["degradation_class"] == 0 else 1 + int(np.argmax(pred[cond][s])) for s in E])}
            conf[(model_kind, cond)] = cm
        # combined with baseline detections
        t5 = [E[s]["degradation_class"] for s in E]
        p5 = [0 if trig[s] < 0 else 1 + int(np.argmax(pred["baseline_trigger"][s])) for s in E]
        trig_deg = [s for s in deg if trig[s] >= 0]
        r["baseline_trigger"] = {
            "macro_f1_with_baseline_detections": metrics.macro_f1(t5, p5),
            "f1_by_class": [float(x) for x in metrics.f1_per_class(metrics.confusion_matrix(t5, p5))],
            "acc4_on_triggered_degraded": float(np.mean([(1 + int(np.argmax(pred["baseline_trigger"][s]))) == E[s]["degradation_class"]
                                                         for s in trig_deg])),
            "n_triggered_degraded": len(trig_deg),
            "confusion_5x5": metrics.confusion_matrix(t5, p5).tolist()}
        conf[(model_kind, "baseline_trigger")] = np.array(r["baseline_trigger"]["confusion_5x5"])
        res[model_kind] = r

    # reference: baseline's own classifier under the same protocol
    blr = json.loads((MET / "leaderboard" / "official_baseline.json").read_text())
    res["official_baseline_own_classifier_macro_f1"] = blr.get("macro_f1")
    # baseline own 4-way accuracy on triggered degraded scans (its last-line class probs)
    bcl = {s: cv_eval.baseline_p(s)[1] for s in E}
    res["official_baseline_acc4_on_triggered_degraded"] = float(np.mean(
        [(1 + int(np.argmax(bcl[s][1:]))) == E[s]["degradation_class"] for s in deg if trig[s] >= 0]))
    # univariate separability: per-descriptor Kruskal-Wallis H on oracle descriptors
    from scipy.stats import kruskal
    Xo = np.array([D[s][E[s]["onset_line"]] for s in deg])
    yo = np.array([E[s]["degradation_class"] for s in deg])
    po = np.array([E[s]["pixel_size_nm"] for s in deg])
    kw = {}
    for j, n in enumerate(DESCRIPTOR_NAMES):
        groups = [Xo[yo == c, j] for c in (1, 2, 3, 4)]
        try:
            kw[n] = float(kruskal(*groups).statistic)
        except ValueError:
            kw[n] = 0.0
    res["kruskal_H_oracle"] = dict(sorted(kw.items(), key=lambda kv: -kv[1]))
    res["notes"] = CFG["notes"]
    (MET / "exp05_classify.json").write_text(json.dumps(res, indent=1))

    # final deployable model: LR_aug on ALL train degraded scans
    X, y, pt = [], [], []
    for s in deg:
        for l in LAGS_AUG:
            X.append(D[s][min(E[s]["onset_line"] + l, 1000)]); y.append(E[s]["degradation_class"]); pt.append(E[s]["pixel_size_nm"])
    _, final = fit("LR_aug", np.array(X), np.array(y), pt)
    final.save(OUT / "type_classifier_LR_aug_alltrain.json")
    coefs = {n: [round(float(v), 3) for v in final.coef[:, j]] for j, n in enumerate(list(DESCRIPTOR_NAMES) + ["pitch5"])}
    (MET / "exp05_lr_coefficients.json").write_text(json.dumps({"classes": NAMES4, "standardised_coef": coefs}, indent=1))

    plots(Xo, yo, po, conf, kw)
    print(json.dumps({k: (v if not isinstance(v, dict) or k.startswith("kruskal") else
                          {c: {kk: vv for kk, vv in cv.items() if kk != "confusion_5x5"} for c, cv in v.items()})
                      for k, v in res.items()}, indent=1))


def plots(Xo, yo, po, conf, kw):
    top = sorted(kw, key=kw.get, reverse=True)[:8]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
    cols = {1: "#1f77b4", 2: "#d62728", 3: "#2ca02c", 4: "#9467bd"}
    for ax, n in zip(axes.flat, top):
        j = DESCRIPTOR_NAMES.index(n)
        for k, c in enumerate((1, 2, 3, 4)):
            for q, mk in ((1.0, "o"), (5.0, "^")):
                v = Xo[(yo == c) & (po == q), j]
                ax.scatter(np.full(v.size, k + (0.15 if q == 5 else -0.15)) + np.random.default_rng(0).normal(0, 0.04, v.size),
                           v, s=12, marker=mk, color=cols[c], alpha=0.7)
        ax.set_xticks(range(4)); ax.set_xticklabels(NAMES4, fontsize=8)
        ax.set_title(f"{n} (KW H={kw[n]:.1f})", fontsize=9)
    axes.flat[0].scatter([], [], marker="o", color="gray", label="1 nm/px"); axes.flat[0].scatter([], [], marker="^", color="gray", label="5 nm/px")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("EXP05 — top descriptors by Kruskal–Wallis H (oracle change line = true onset, train, n = 30 per class)")
    fig.tight_layout(); fig.savefig(FIG / "exp05_descriptor_distributions.png", dpi=140); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (key, title) in zip(axes, [(("LR_aug", "oracle"), "LR_aug · oracle onset (4-way)"),
                                       (("LR_aug", "lag50"), "LR_aug · onset + 50 lines (4-way)"),
                                       (("LR_aug", "baseline_trigger"), "LR_aug + baseline detections (5-way, CV τ)")]):
        cm = np.asarray(conf[key])
        labs = NAMES4 if cm.shape[0] == 4 else ["clean"] + NAMES4
        ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=30, fontsize=8)
        ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    fig.suptitle("EXP05 — confusion matrices (train, 5-fold CV, held-out predictions)")
    fig.tight_layout(); fig.savefig(FIG / "exp05_confusion.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
