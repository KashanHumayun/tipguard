"""Choose the change-point method and classifier on the synthetic SELECTION set, train on the
synthetic TRAIN set, and freeze (ml-env). No official scan is read."""
import hashlib
import json
import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import stage10_common as K
from spm import ROOT, classify as C
from evaluation import metrics


def matrix(rows, method, uses_mix):
    X = np.array([r["features"][method]["x"] for r in rows])
    return np.hstack([X, [r["features"][method]["mix"]["1024"] for r in rows]]) if uses_mix else X


def fit(rows, method, name):
    kind, uses_mix = name.split("_")[0], name.endswith("_mix")
    X, y = matrix(rows, method, uses_mix), np.array([r["class"] for r in rows])
    if kind == "lr":
        sc = StandardScaler().fit(X)
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(X), y)
        spec = {"kind": "lr", "uses_mix": uses_mix, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                "coef": m.coef_.tolist(), "intercept": m.intercept_.tolist()}
        reference = m.predict_proba(sc.transform(X))
    else:
        h = K.SPEC["hgb"]
        m = HistGradientBoostingClassifier(max_depth=h["max_depth"], learning_rate=h["learning_rate"],
                                           max_iter=h["max_iter"], min_samples_leaf=h["min_samples_leaf"],
                                           class_weight=h["class_weight"], early_stopping=False, random_state=0).fit(X, y)
        trees = []
        for stage in m._predictors:
            for predictor in stage:
                trees.append([[int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]),
                               float(n["value"]), bool(n["is_leaf"])] for n in predictor.nodes])
        spec = {"kind": "hgb", "uses_mix": uses_mix, "baseline": m._baseline_prediction.ravel().tolist(), "trees": trees}
        reference = m.predict_proba(X)
    model = C.TypeModel(spec)
    for i in range(0, len(rows), 37):   # numpy inference equals scikit-learn
        r = rows[i]["features"][method]
        got = model.predict(np.array(r["x"]), np.array(r["mix"]["1024"]))
        assert np.allclose(got, reference[i], atol=1e-9), (name, i)
    return spec


def predict(row, method, spec=None, window=None):
    """Five-class prediction of one scan record. spec None and window None: existing classification."""
    if row["alarm"] < 0:
        return 0
    if spec is None:
        mix = row["final_mix"] if window is None else row["features"][method]["mix"][str(window)]
        return 1 + int(np.argmax(mix))
    f = row["features"][method]
    return 1 + int(np.argmax(C.TypeModel(spec).predict(np.array(f["x"]), np.array(f["mix"]["1024"]))))


def score(rows, preds):
    return metrics.macro_f1([r["class"] for r in rows], preds)


if __name__ == "__main__":
    assert not K.FROZEN.exists(), "already frozen"
    train = json.loads((ROOT / "reports/stage10_train.json").read_text())["scans"]
    sel = json.loads((ROOT / "reports/stage10_selection.json").read_text())["scans"]
    trained_on = [r for r in train if r["alarm"] >= 0]
    detected = [r for r in sel if r["class"] and r["alarm"] >= 0]

    errors = {}
    for m in C.CANDIDATES:
        e = np.array([r["features"][m]["k"] - r["onset"] for r in detected])
        errors[m] = {"median_abs": float(np.median(np.abs(e))), "mean_abs": float(np.mean(np.abs(e))),
                     "within_8": float(np.mean(np.abs(e) <= 8)), "within_64": float(np.mean(np.abs(e) <= 64)),
                     "median_signed": float(np.median(e)),
                     "by_class_median_abs": {str(c): float(np.median(np.abs([r["features"][m]["k"] - r["onset"]
                                             for r in detected if r["class"] == c]))) for c in range(1, 5)}}
    method = min(C.CANDIDATES, key=lambda m: (errors[m]["median_abs"], errors[m]["mean_abs"]))

    existing = score(sel, [predict(r, method) for r in sel])
    arm2 = {w: score(sel, [predict(r, method, window=w) for r in sel]) for w in K.SPEC["arm2_window_candidates"]}
    window = max(arm2, key=arm2.get)
    specs = {n: fit(trained_on, method, n) for n in K.SPEC["arm3_candidates"]}
    arm3 = {n: score(sel, [predict(r, method, specs[n]) for r in sel]) for n in specs}
    chosen = max(arm3, key=arm3.get)
    portable = max(("lr_desc", "hgb_desc"), key=arm3.get)
    diagnostic = fit(trained_on, "first_alarm", chosen)

    K.dump(ROOT / "configs/stage10_classifier.json", {"tau": K.TAU, "change_point": method, "model_name": chosen, "model": specs[chosen]})
    K.dump(ROOT / "configs/stage10_models.json", {"change_point": method, "arm2_window": window, "chosen": chosen,
                                                  "portable": portable, "models": specs, "first_alarm_model": diagnostic})
    K.dump(ROOT / "reports/stage10_selection_results.json", {
        "n_train_scans": len(train), "n_train_used": len(trained_on), "n_selection": len(sel), "n_selection_detected": len(detected),
        "change_point_errors": errors, "change_point": method, "existing_macro_f1": existing,
        "arm2_macro_f1": arm2, "arm2_window": window, "arm3_macro_f1": arm3, "chosen": chosen, "portable": portable})
    files = ["configs/stage10_spec.json", "configs/stage10_classifier.json", "configs/stage10_models.json", "spm/classify.py",
             "scripts/stage10_common.py", "scripts/stage10_generate.py", "scripts/stage10_train.py"]
    K.dump(K.FROZEN, {"frozen_before": "any audit scan was simulated and any official scan was read by Stage 10",
                      "sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}})
    print(json.dumps(json.loads((ROOT / "reports/stage10_selection_results.json").read_text()), indent=1))
