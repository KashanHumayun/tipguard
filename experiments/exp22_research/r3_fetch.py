"""R3: fetch the pre-registered screening sample of afMLevel-data Levelled images (amendment A2).
Eligible: Leeds AFM Facility, Scheuring Lab, Varun Gupta - Heath Lab; upstream TRAIN split only.
Excluded: Pyne Lab/Sheffield, Paderborn, Daniel E. Rollins. Sample: seed 2026121640, 120/60/60.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r3_fetch.py <path to training_data_sources.csv>
Writes data/raw/external/afmlevel_subset/{levelled/*.tiff, sample.csv}  (git-ignored).
"""
import csv
import re
import shutil
import sys
import urllib.request

import numpy as np

from src import paths

BASE = "https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data/resolve/main/train/Levelled/"
GROUPS = {"Leeds": ("University of Leeds AFM Facility", 120), "Scheuring": ("George Heath - Scheuring Lab - New York", 60),
          "Gupta": ("Varun Gupta - Heath Lab - University of Leeds", 60)}
EXCLUDE = ("pyne", "sheffield", "paderborn", "rollins", "dna")


def main(csv_path, seed=2026121640, sizes=None, tag="sample"):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8", errors="replace")))
    out = paths.DATA_RAW / "external" / "afmlevel_subset"
    (out / "levelled").mkdir(parents=True, exist_ok=True)
    shutil.copy(csv_path, out / "training_data_sources.csv")
    rng = np.random.default_rng(seed)
    taken = set()
    for f in out.glob("sample*.csv"):
        if f.stem != tag:
            taken |= {r["new_name"] for r in csv.DictReader(open(f))}
    sample = []
    for g, (src, n) in GROUPS.items():
        n = (sizes or {}).get(g, n if sizes is None else 0)
        if n == 0:
            continue
        pool = [r for r in rows if r["Source"].strip() == src and r["new_name"] not in taken
                and not any(x in (r["Source"] + r["Data Reference"] + r["Paper Reference"] + r["Link"]).lower() for x in EXCLUDE)]
        pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        sample += [dict(group=g, **pool[i]) for i in sorted(pick)]
        print(g, len(pool), "eligible ->", len(pick), flush=True)
    for r in sample:
        idx = re.findall(r"\d+", r["new_name"])[0]
        r["file"] = f"train_levelled_{idx}.tiff"
        dst = out / "levelled" / r["file"]
        if not dst.exists():
            urllib.request.urlretrieve(BASE + r["file"], dst)
    with open(out / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sample[0])); w.writeheader(); w.writerows(sample)
    print(len(sample), "files ->", out)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--second":  # amendment A3: disjoint training-group sample
        main(sys.argv[1], seed=2026121641, sizes={"Leeds": 300, "Scheuring": 150}, tag="sample2")
    else:
        main(sys.argv[1])
