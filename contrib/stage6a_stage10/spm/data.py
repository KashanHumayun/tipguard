"""Access to the official training scans and their manifests.

Inputs come from the gated manifest (no labels). Labels come from the release
manifest and are only used by the split, label and analysis scripts.
"""

import json

import numpy as np

from . import UPSTREAM
from evaluation.row_container import open_rows

GATED_TRAIN = UPSTREAM / "data/gated/train"
NO_PREDICTION = (0.0, (1.0, 0.0, 0.0, 0.0, 0.0))  # placeholder that releases the next row


def input_entries():
    """{scan_id: entry} of the training inputs. Holds no labels."""
    return {e["scan_id"]: e for e in json.loads((GATED_TRAIN / "manifest.json").read_text())}


def label_entries(split="train"):
    """{scan_id: entry} of an official label manifest (offline use only)."""
    path = UPSTREAM / f"data/release/{split}/manifest_{split}.json"
    return {e["scan_id"]: e for e in json.loads(path.read_text())}


def stream_rows(entry):
    """Yield (row_trace, row_retrace) through the prediction-gated reader."""
    with open_rows(GATED_TRAIN / entry["file"], entry) as rows:
        for _ in range(rows.shape[0]):
            y, trace, retrace = rows.next_line()
            yield trace, retrace
            rows.submit(y, NO_PREDICTION)


def load_scan(entry):
    """Both channels as (n_lines, n_columns) arrays, for tests and offline checks."""
    pairs = [(a.copy(), b.copy()) for a, b in stream_rows(entry)]
    return np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs])
