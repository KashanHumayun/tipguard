"""Shared loading / AUROC helpers for exp01 (TRAIN split only)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths
from src.preprocessing.decode_cache import labels

CFG = json.loads((Path(__file__).parent / "config.json").read_text())
FEAT_DIR = paths.DATA_PROCESSED / "features" / "train"
CLASS_NAMES = {0: "clean", 1: "blunting", 2: "fracture", 3: "double_tip", 4: "debris"}


def load_all():
    entries = labels("train")
    feats = {}
    for e in entries:
        with np.load(FEAT_DIR / f"{e['scan_id']}.npz") as a:
            feats[e["scan_id"]] = a["F"].astype(np.float64)
            names = [str(n) for n in a["names"]]
    return entries, feats, names


def auroc(pos, neg):
    """P(pos > neg) with ties counted 1/2; NaNs dropped."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))
