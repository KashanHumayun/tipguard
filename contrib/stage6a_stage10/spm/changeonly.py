"""Stage 5 candidate A: the Stage 3 supervised detector restricted to change features.

The trees are trained on a column subset of the 111 Stage 1 features and their
split indices are mapped back to the full vector, so inference is exactly
spm.supervised (numpy only, official environment) with a different model file.
Removed: absolute levels (*__lvl32), radius_missing32 and ghost_peak96.
"""

import numpy as np

from . import ROOT, features
from .supervised import SupervisedDetector

REMOVED_SUFFIXES = ("__lvl32",)
REMOVED_NAMES = ("radius_missing32", "ghost_peak96")
SELECTED_PATH = ROOT / "configs/stage5_changeonly.json"


def retained_columns():
    """Indices into features.FEATURE_NAMES of the change-only subset (88)."""
    return np.array([i for i, n in enumerate(features.FEATURE_NAMES)
                     if not n.endswith(REMOVED_SUFFIXES) and n not in REMOVED_NAMES], dtype=np.int32)


def removed_names():
    keep = set(retained_columns().tolist())
    return [n for i, n in enumerate(features.FEATURE_NAMES) if i not in keep]


def to_full_indices(arrays, columns):
    """Tree arrays trained on x[:, columns] made to read the full 111 vector."""
    out = {k: np.array(v, copy=True) for k, v in arrays.items()}
    split = ~out["leaf"]
    out["feature"][split] = np.asarray(columns)[out["feature"][split]]
    out["feature"][~split] = columns[0]  # never compared: leaves loop on themselves
    return out


class ChangeOnlyDetector(SupervisedDetector):
    """Official interface, spm.changeonly:ChangeOnlyDetector."""

    path = SELECTED_PATH
