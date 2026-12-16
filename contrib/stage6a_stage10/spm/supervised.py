"""Supervised detector: boosted trees over the 111 causal Stage 1 features.

Inference here is numpy only, so the detector runs in the official environment.
scikit-learn is needed for training alone (fit_model, export_model), inside the
project's own ml-env.

Rows 0..95 return "clean". From row 96 the five class probabilities q_t come
from the trees, optionally averaged over the last L rows, and p_deg = 1 - q_t[0].
They are model scores, not calibrated probabilities of the physical state.
"""

from collections import deque
import json

import numpy as np

from . import ROOT, features

SEED = 20261214
WARMUP_ROWS = 96
N_CLASSES = 5
CLEAN_OUTPUT = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
SELECTED_PATH = ROOT / "configs/supervised.json"

# Row weighting (see row_weights). Chosen before any model was trained.
EARLY_ROWS = 256           # rows after onset kept at full relative weight
CLEAN_SATURATION = 256     # clean rows at which a scan's clean part counts fully
CLEAN_SHARE = 0.5          # of the total weight; the four damage classes share the rest

FAMILIES = {
    "morphology": ("rough", "range", "asym", "grad_med", "grad_p95", "grad10_p95",
                   "curv_peak", "curv_pit", "curv10_peak"),
    "spectral": ("band_fine", "band_high", "band_mid", "band_low", "acf_len",
                 "acf_10nm", "acf_40nm"),
    "trace_retrace": ("tr_resid_mad", "tr_resid_p99", "tr_decorr", "tr_lag"),
    "radius": ("app_log_radius",),
}


def family_columns():
    """{family: column indices into the 111 features}; every column exactly once."""
    out = {name: [i for i, f in enumerate(features.FEATURE_NAMES) if f.split("__")[0] in bases]
           for name, bases in FAMILIES.items()}
    out["ghost"] = [features.FEATURE_NAMES.index(n) for n in features.GHOST_NAMES]
    out["radius"].append(features.FEATURE_NAMES.index("radius_missing32"))
    out["pitch"] = [features.FEATURE_NAMES.index("pitch_is_5nm")]
    return out


def hide_radius(matrix):
    """The features as they would be if no apparent radius were ever available."""
    out = np.array(matrix, copy=True)
    columns = family_columns()["radius"]
    out[:, columns] = np.nan
    out[:, features.FEATURE_NAMES.index("radius_missing32")] = 1.0
    return out


# -- training data -----------------------------------------------------------
def row_labels(cls, onset, n=1024):
    y = np.zeros(n, dtype=np.int64)
    if cls:
        y[onset:] = cls
    return y


def row_weights(classes, onsets, n=1024):
    """One weight array (rows WARMUP_ROWS..n-1) per scan; mean weight is 1.

    Clean part of a scan: mass min(rows, 256)/256, spread evenly.
    Damaged part: mass 1; rows more than 256 after onset together count at most
    as much as 256 early rows. Then every class is rescaled to its share.
    """
    weights, labels = [], []
    for cls, onset in zip(classes, onsets):
        y = row_labels(cls, onset, n)[WARMUP_ROWS:]
        t = np.arange(WARMUP_ROWS, n)
        w = np.zeros(t.size)
        clean = y == 0
        if clean.any():
            w[clean] = min(clean.sum(), CLEAN_SATURATION) / CLEAN_SATURATION / clean.sum()
        damaged = ~clean
        if damaged.any():
            late = damaged & (t >= onset + EARLY_ROWS)
            relative = damaged.astype(float)
            if late.any():
                relative[late] = min(1.0, EARLY_ROWS / late.sum())
            w[damaged] = relative[damaged] / relative[damaged].sum()
        weights.append(w)
        labels.append(y)
    total = {c: sum(w[y == c].sum() for w, y in zip(weights, labels)) for c in range(N_CLASSES)}
    share = {c: CLEAN_SHARE if c == 0 else (1 - CLEAN_SHARE) / (N_CLASSES - 1) for c in total}
    n_rows = sum(w.size for w in weights)
    for w, y in zip(weights, labels):
        for c in range(N_CLASSES):
            if total[c] > 0:
                w[y == c] *= share[c] / total[c] * n_rows
    return weights


def grouped_folds(scans, groups, n_folds=5, seed=SEED):
    """{scan_id: fold}. Related sources stay together; (class, pitch) is balanced."""
    rng = np.random.default_rng(seed)
    members = {}
    for s in sorted(scans, key=lambda s: s["id"]):
        members.setdefault(groups[s["id"]], []).append(s)
    order = sorted(members, key=lambda g: (-len(members[g]), rng.random()))
    fold_of, count = {}, np.zeros((n_folds, N_CLASSES, 2))
    size = np.zeros(n_folds)
    for g in order:
        cells = [(s["class"], int(s["pitch"] >= 5)) for s in members[g]]
        cost = [(sum(count[f][c] for c in cells), size[f], f) for f in range(n_folds)]
        fold = min(cost)[2]
        for s, c in zip(members[g], cells):
            fold_of[s["id"]] = fold
            count[fold][c] += 1
            size[fold] += 1
    return fold_of


# -- model -------------------------------------------------------------------
def fit_model(x, y, w, params):
    """scikit-learn histogram gradient boosting (ml-env only)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(loss="log_loss", early_stopping=False,
                                           random_state=SEED, **params)
    return model.fit(x, y, sample_weight=w)


def export_model(model):
    """Trees of a fitted classifier as plain arrays [tree, node]."""
    if list(model.classes_) != list(range(N_CLASSES)):
        raise ValueError("the model must know all five classes")
    trees = [p.nodes for stage in model._predictors for p in stage]
    width = max(len(t) for t in trees)
    out = {name: np.zeros((len(trees), width), dtype=kind) for name, kind in
           (("feature", np.int32), ("threshold", np.float64), ("missing_left", bool),
            ("left", np.int32), ("right", np.int32), ("leaf", bool),
            ("value", np.float64), ("gain", np.float64))}
    for k, nodes in enumerate(trees):
        if nodes["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        n = len(nodes)
        leaf = nodes["is_leaf"].astype(bool)
        here = np.arange(n)
        out["feature"][k, :n] = np.where(leaf, 0, nodes["feature_idx"])
        out["threshold"][k, :n] = nodes["num_threshold"]
        out["missing_left"][k, :n] = nodes["missing_go_to_left"]
        out["left"][k, :n] = np.where(leaf, here, nodes["left"])  # leaves loop on themselves
        out["right"][k, :n] = np.where(leaf, here, nodes["right"])
        out["leaf"][k, :n] = leaf
        out["value"][k, :n] = np.where(leaf, nodes["value"], 0.0)
        out["gain"][k, :n] = np.where(leaf, 0.0, nodes["gain"])
    out["baseline"] = np.asarray(model._baseline_prediction, dtype=np.float64).reshape(-1)
    return out


class TreeModel:
    """probabilities(features of one row) -> five class probabilities."""

    def __init__(self, arrays):
        self.a = {k: np.asarray(v) for k, v in arrays.items()}
        self.n_trees, self.width = self.a["feature"].shape
        self._offset = np.arange(self.n_trees) * self.width
        self._flat = {k: self.a[k].ravel() for k in
                      ("feature", "threshold", "missing_left", "left", "right", "leaf", "value")}

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    def probabilities(self, x):
        x = np.asarray(x, dtype=np.float64)
        f = self._flat
        node = np.zeros(self.n_trees, dtype=np.int64)
        at = self._offset
        while not f["leaf"][at].all():
            value = x[f["feature"][at]]
            left = np.where(np.isnan(value), f["missing_left"][at], value <= f["threshold"][at])
            node = np.where(left, f["left"][at], f["right"][at])
            at = self._offset + node
        raw = self.a["baseline"] + f["value"][at].reshape(-1, N_CLASSES).sum(axis=0)
        e = np.exp(raw - raw.max())
        return e / e.sum()


# -- outputs -----------------------------------------------------------------
def combine(window):
    """(p_deg, class_probs) from the raw probabilities of the last rows."""
    q = window.mean(axis=0)
    q = q / q.sum()
    p = float(min(max(q[1:].sum(), 0.0), 1.0))
    return p, q


def outputs_from_raw(raw, persistence=1):
    """Causal outputs for a whole scan. `raw` holds rows WARMUP_ROWS onwards."""
    p = np.zeros(WARMUP_ROWS + len(raw))
    probs = np.tile(CLEAN_OUTPUT, (p.size, 1))
    for i in range(len(raw)):
        p[WARMUP_ROWS + i], probs[WARMUP_ROWS + i] = combine(raw[max(0, i - persistence + 1):i + 1])
    return p, probs


def raw_probabilities(model, matrix):
    return np.stack([model.probabilities(row) for row in matrix[WARMUP_ROWS:]])


def run_cached(model, matrix, persistence=1):
    """(p_deg, class_probs) from the cached (n_rows, 111) features of one scan."""
    return outputs_from_raw(raw_probabilities(model, matrix), persistence)


def load_config(path=SELECTED_PATH):
    config = json.loads(path.read_text())
    if config["feature_config_hash"] != features.config_hash():
        raise RuntimeError("model was trained on a different feature definition")
    return config


class SupervisedDetector:
    """Official interface. Uses only pixel_size_nm and n_columns of scan_info."""

    path = SELECTED_PATH

    def __init__(self, scan_info, config=None, model=None):
        config = load_config(type(self).path) if config is None else config
        pitch = float(scan_info["pixel_size_nm"])
        if pitch not in config["pitches_nm"]:
            raise ValueError(f"no training data for pixel size {pitch} nm")
        self.model = TreeModel.load(ROOT / config["model_file"]) if model is None else model
        self.extractor = features.CausalFeatureExtractor(pitch, int(scan_info.get("n_columns", 1024)))
        self.window = deque(maxlen=int(config["persistence_rows"]))
        self.rows = 0

    def step(self, y, row_trace, row_retrace):
        if y != self.rows:
            raise ValueError("rows must arrive in order, once each")
        self.rows += 1
        vector = self.extractor.step(row_trace, row_retrace)
        if y < WARMUP_ROWS:
            return 0.0, CLEAN_OUTPUT.copy()
        self.window.append(self.model.probabilities(vector))
        return combine(np.stack(self.window))
