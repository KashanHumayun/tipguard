"""Loading and grouped cross-validation shared by the Stage 3 scripts (fit only)."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, data, stage2, supervised as S
import stage1_splits

RUNS = ROOT / "runs/stage3"
MODELS = ROOT / "models"

# Configuration A, fixed before any model was trained.
STANDARD = {"learning_rate": 0.05, "max_iter": 150, "max_leaf_nodes": 8, "max_depth": 3,
            "min_samples_leaf": 500, "l2_regularization": 1.0, "max_features": 1.0,
            "max_bins": 255}


def fit_scans():
    return stage2.scan_table("fit")


def folds(scans):
    entries = data.label_entries("train")
    return S.grouped_folds(scans, {s["id"]: stage1_splits.group_id(entries[s["id"]]) for s in scans})


def training_arrays(scans):
    """(x, y, w) of rows 96.. of the given fit scans."""
    allowed = set(stage2.split_ids("fit"))
    if not {s["id"] for s in scans} <= allowed:
        raise PermissionError("only fitting scans may train a model")
    weights = S.row_weights([s["class"] for s in scans], [s["onset"] for s in scans])
    x = np.concatenate([stage2.cached(s["id"])[1][S.WARMUP_ROWS:] for s in scans])
    y = np.concatenate([S.row_labels(s["class"], s["onset"])[S.WARMUP_ROWS:] for s in scans])
    return x, y, np.concatenate(weights)


def _train(job):
    """Fit on `train`, return the tree arrays and raw probabilities of `apply`."""
    params, train, apply = job
    model = S.fit_model(*training_arrays(train), params)
    arrays = S.export_model(model)
    trees = S.TreeModel(arrays)
    raw = {s["id"]: S.raw_probabilities(trees, stage2.cached(s["id"])[1]) for s in apply}
    staged = {}
    for s in apply:
        x = stage2.cached(s["id"])[1][S.WARMUP_ROWS:]
        y = S.row_labels(s["class"], s["onset"])[S.WARMUP_ROWS:]
        staged[s["id"]] = [-np.log(np.clip(p[np.arange(y.size), y], 1e-15, None))
                           for i, p in enumerate(model.staged_predict_proba(x))
                           if (i + 1) % 10 == 0]
    check = float(np.abs(model.predict_proba(stage2.cached(apply[0]["id"])[1][S.WARMUP_ROWS:])
                         - raw[apply[0]["id"]]).max())
    return arrays, raw, staged, check


def cross_validate(params, scans, workers=4):
    """Full-data model and out-of-fold probabilities of every fitting scan."""
    fold_of = folds(scans)
    jobs = [(params, scans, scans)]
    jobs += [(params, [s for s in scans if fold_of[s["id"]] != f],
              [s for s in scans if fold_of[s["id"]] == f]) for f in range(5)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_train, jobs))
    arrays, raw, staged, check = results[0]
    out = {"arrays": arrays, "in_sample": raw, "in_staged": staged, "fold_of": fold_of,
           "oof": {}, "oof_staged": {}, "fold_arrays": [], "numpy_vs_sklearn": check}
    for fold_arrays, fold_raw, fold_staged, fold_check in results[1:]:
        out["fold_arrays"].append(fold_arrays)
        out["oof"].update(fold_raw)
        out["oof_staged"].update(fold_staged)
        out["numpy_vs_sklearn"] = max(out["numpy_vs_sklearn"], fold_check)
    return out


def weighted_log_loss(scans, losses):
    """Weighted mean row log loss under the training weights."""
    weights = S.row_weights([s["class"] for s in scans], [s["onset"] for s in scans])
    return float(sum(np.dot(w, losses[s["id"]]) for s, w in zip(scans, weights))
                 / sum(w.sum() for w in weights))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")
