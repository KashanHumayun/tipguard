"""Shared by the Stage 5 scripts. Only fit and dev scans can be loaded."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, stage2

RUNS = ROOT / "runs/stage5"
SPEC = json.loads((ROOT / "configs/stage5_candidates.json").read_text())
N_FOLDS = 5


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def fold_of():
    """The grouped Stage 3 folds, as stored when they were first made."""
    return json.loads((ROOT / "reports/stage3_training.json").read_text())["standard"]["fold_of"]


def save(folder, scan_id, p, q):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{scan_id}.npz", p_deg=p, class_probs=q)


def load(folder, scans):
    out = []
    for s in scans:
        with np.load(folder / f"{s['id']}.npz") as z:
            out.append((z["p_deg"], z["class_probs"][-1]))
    return out


def scorable(scans, preds):
    return [{"scan_id": s["id"], "degradation_class": s["class"], "onset_line": s["onset"],
             "n_lines": len(p), "p_deg": p, "final_class_probs": final}
            for s, (p, final) in zip(scans, preds)]


def fit_scans():
    return stage2.scan_table("fit")
