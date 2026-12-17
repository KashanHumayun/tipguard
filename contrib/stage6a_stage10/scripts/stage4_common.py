"""Shared by the Stage 4 scripts. Only fit and dev scans can be loaded."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, bayes as B, bayes_fit as F, data, stage2
import stage1_splits
from stage3_common import dump, folds
from stage3_evaluate import load, scorable
from evaluation import metrics

RUNS = ROOT / "runs/stage4"
SPEC = json.loads((ROOT / "configs/stage4_candidates.json").read_text())
CANDIDATES = tuple(SPEC["candidates"])
N_FOLDS = 5


def fold_path(name, k):
    return ROOT / f"models/stage4_{name}_fold{k}.json"


def load_folds(name):
    return [B.load_params(fold_path(name, k)) for k in range(N_FOLDS)]


def save(folder, scan_id, p, q):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{scan_id}.npz", p_deg=p, class_probs=q)


def groups():
    entries = data.label_entries("train")
    return {s["id"]: stage1_splits.group_id(entries[s["id"]])
            for split in stage2.ALLOWED for s in stage2.scan_table(split)}


def threshold(scans, peaks):
    return metrics.calibrate_threshold([peaks[s["id"]] for s in scans if not s["class"]], 0.05)


def hide_radius(base):
    """Base values as they would be if no apparent radius were ever available."""
    out = np.array(base, copy=True)
    out[:, B._BASE_AT[0]] = np.nan
    return out


def block_vectors(params, scan):
    """Normalised block observations of one scan."""
    raw, spread = B.raw_blocks(*stage2.cached(scan["id"]))
    key = B.pitch_key(scan["pitch"])
    return B.normalise(raw, spread, {k: np.asarray(params["pitch"][key][k])
                                     for k in ("spread", "ghost_center", "ghost_spread")})


def block_likelihoods(params, scan):
    """Log likelihood [block, state, channel] before tempering."""
    fitted = params["pitch"][B.pitch_key(scan["pitch"])]
    location, scale = np.array(fitted["location"]), np.array(fitted["scale"])
    return np.array([B.emission_terms(z, location, scale, params["nu"])
                     for z in block_vectors(params, scan)])
