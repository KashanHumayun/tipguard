"""Stage 9 supplement (added after the protocol was fixed, declared in STAGE9_REPORT.md):
the blind grid of configs/stage9_protocol.json on all 150 official TRAIN scans.

  * 30 clean scans: three pseudo-onsets (rows 300, 500, 700). Any event is a false one. These scans
    include the real-derived scenes, which the synthetic study cannot generate.
  * 120 degraded scans: the labelled onset (oracle change row). For double tips the event at the true
    hypothesis is recorded; for the other classes this shows how specific the evidence is to class 3.
The event rule is the pre-declared one, unchanged. No threshold is fitted here.
Writes reports/stage9_train_blind.json.
"""
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_common as C
import stage9_synth as Y
import stage9_train_oracle as O
from spm import data

PSEUDO = (300, 500, 700)
CLASSES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")


def one(e):
    t0 = time.time()
    pitch = float(e["pixel_size_nm"])
    a, b = C.load_train(e)
    sigma = C.noise_sigma(a, b)
    eps = 4 * math.sqrt(2) * sigma + 0.1
    chans = O.prepare(a, b, pitch, None, eps, sigma)
    for c in chans:
        c["X32"], c["D32"] = c["X"].astype(np.float32), c["D6"].astype(np.float32)
    lags = Y.grid_lags(pitch)
    cls = int(e["degradation_class"])
    true = C.lag_px(e, pitch)[:3] if cls == 3 else None
    out = {"scan_id": e["scan_id"], "class": cls, "class_name": CLASSES[cls], "pitch": pitch, "source": e["sample_source"],
           "category": e["sample_category"], "eps": eps, "first_observable_line": int(e.get("first_observable_line", -1)),
           "tip_params": e["tip_params"], "runs": []}
    for onset in (PSEUDO if cls == 0 else (int(e["onset_line"]),)):
        pv, pt, qv, qt = Y.blind_counts(chans, lags, onset, np.float32(eps))
        s = Y.blind_summary(pv, pt, qv, qt, lags, pitch, true=true)
        s["onset"] = onset
        out["runs"].append(s)
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    lab = data.label_entries("train")
    entries = sorted(lab.values(), key=lambda e: e["scan_id"])
    assert len(entries) == 150 and all(e["split"] == "train" for e in entries)
    with Pool(4) as pool:
        res = pool.map(one, entries, chunksize=1)
    C.dump(C.REPORTS / "stage9_train_blind.json", {"pseudo_onsets_clean": PSEUDO, "scans": res})
    for cls in range(5):
        rows = [r for r in res if r["class"] == cls]
        runs = [x for r in rows for x in r["runs"]]
        print(CLASSES[cls].ljust(18), "scans", len(rows), "runs", len(runs), "runs with any event", sum(x["any_event"] for x in runs),
              "scans with any event", sum(any(x["any_event"] for x in r["runs"]) for r in rows))
