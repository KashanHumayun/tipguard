"""Compute G(t) for every fit and dev scan from the raw rows delivered by the official
gated reader (spm.geometric.g_series, the detector's own arithmetic). Four workers.

Writes runs/stage6a/g/{fit,dev}/<scan>.npz (G, rows) and reports/stage6a_g_summary.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, data, geometric as GEO, stage2

OUT = ROOT / "runs/stage6a/g"


def job(args):
    split, scan_id = args
    entry = data.input_entries()[scan_id]
    trace, retrace = data.load_scan(entry)
    g = GEO.g_series(trace, retrace, entry["pixel_size_nm"])
    target = OUT / split
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / f"{scan_id}.npz", G=g)
    return scan_id


def main():
    started = time.time()
    jobs = [(split, s) for split in stage2.ALLOWED for s in stage2.split_ids(split)]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(job, jobs))
    assert len(done) == 125
    summary = {}
    for split in stage2.ALLOWED:
        for s in stage2.scan_table(split):
            with np.load(OUT / split / f"{s['id']}.npz") as z:
                g = z["G"]
            fired = np.flatnonzero(g > GEO.MARGIN_NM)
            summary[s["id"]] = {"split": split, "class": s["class"], "pitch": s["pitch"], "onset": s["onset"],
                                "max_G_nominal_rows": float(g[1:s["onset"] if s["class"] else None].max()),
                                "G_at_onset": float(g[s["onset"]]) if s["class"] else None,
                                "fired_rows": fired.tolist()[:50], "n_fired": int(fired.size)}
    (ROOT / "reports/stage6a_g_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{len(done)} scans, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
