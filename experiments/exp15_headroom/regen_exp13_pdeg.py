"""Regenerate exp13 per-scan p_deg (not saved by exp13) using exp13's own code and selected k.
Verifies that the per-scan triggers reproduce results/metrics/leaderboard/exp13_*_per_scan.csv exactly.

  PYTHONPATH=. .venv/bin/python experiments/exp15_headroom/regen_exp13_pdeg.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp13_stack"))
import train_eval as t13  # noqa: E402
from src import paths  # noqa: E402

OUT = paths.DATA_PROCESSED / "exp15"
OUT.mkdir(parents=True, exist_ok=True)
summ = json.loads((paths.RESULTS / "metrics" / "exp13_summary.json").read_text())

es_s, d_s = t13.load_set("synthTrain")
es_t, d_t = t13.load_set("train")
for name, per_pitch in (("exp13_stack_ghost", False), ("exp13_stack_ghost_pitch", True)):
    if per_pitch:
        models = {p: t13.fit([e for e in es_s if float(e["pixel_size_nm"]) == p], d_s)
                  for p in sorted({float(e["pixel_size_nm"]) for e in es_s})}
    else:
        models = {None: t13.fit(es_s, d_s)}
    k = float(summ[name]["selected_k"])
    P = t13.pdeg_all(t13.llr_all(models, es_t, d_t), k)
    ref = pd.read_csv(t13.LB_DIR / f"{name}_per_scan.csv").set_index("scan_id")
    mism = 0
    for sid, row in ref.iterrows():
        hit = np.flatnonzero(P[sid] >= row.tau)
        trig = int(hit[0]) if hit.size else -1
        mism += trig != int(row.trig)
    print(name, "k", k, "trigger mismatches vs leaderboard:", mism)
    assert mism == 0
    np.savez_compressed(OUT / f"pdeg_{name}.npz", **{s: v.astype(np.float32) for s, v in P.items()})
