"""Shared access for Stage 2. The calibration split is refused here."""

import json

import numpy as np

from . import ROOT, data, features

RUNS = ROOT / "runs/stage2"
ALLOWED = ("fit", "dev")


def split_ids(name):
    if name not in ALLOWED:
        raise PermissionError("Stage 2 may only use the fit and dev splits")
    return json.loads((ROOT / "configs/splits.json").read_text())["splits"][name]


def scan_table(name):
    """[{id, pitch, class, onset}] of one allowed split."""
    labels = data.label_entries("train")
    return [{"id": s, "pitch": labels[s]["pixel_size_nm"],
             "class": labels[s]["degradation_class"], "onset": labels[s]["onset_line"]}
            for s in split_ids(name)]


def cached(scan_id):
    """(base, features) of a fit or dev scan."""
    if not any(scan_id in split_ids(n) for n in ALLOWED):
        raise PermissionError(f"{scan_id} is not a fit or dev scan")
    with np.load(ROOT / f"cache/features/train/{scan_id}.npz") as z:
        if str(z["config_hash"]) != features.config_hash():
            raise RuntimeError("feature cache is stale")
        return z["base"], z["features"]
