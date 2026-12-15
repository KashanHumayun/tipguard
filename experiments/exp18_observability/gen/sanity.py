import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from src.models.learned_detector import FEATURE_COLUMNS
ci = FEATURE_COLUMNS.index("inf_cert")
man = json.loads((ROOT / "data/processed/synth/obsTest/manifest_obsTest.json").read_text())
for set_ in ("obsTest", "obsTrain"):
    man = json.loads((ROOT / f"data/processed/synth/{set_}/manifest_{set_}.json").read_text())
    print(set_)
    print("scen  n(p1/p5)  inf_cert rows0-102  rows600-700   deg  unobservable")
    for sc in sorted({m["scenario"] for m in man}):
        es = [m for m in man if m["scenario"] == sc]
        a, b = [], []
        for m in es:
            X = np.load(ROOT / f"data/processed/exp09/feats/{set_}/{m['scan_id']}.npz")["X"]
            a.append(np.nanmean(X[0:103, ci])); b.append(np.nanmean(X[600:701, ci]))
        deg = [m for m in es if m["degradation_class"] > 0]
        un = sum(m["first_observable_line"] < 0 for m in deg)
        print(f"{sc}  {len(es)} ({sum(m['pixel_size_nm']==1 for m in es)}/{sum(m['pixel_size_nm']==5 for m in es)})  {np.median(a):.3f}  {np.median(b):.3f}  {len(deg)}  {un}")
man = json.loads((ROOT / "data/processed/synth/obsTest/manifest_obsTest.json").read_text())
fig, ax = plt.subplots(1, 7, figsize=(26, 4.5))
for a, sc in zip(ax, ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]):
    m = [m for m in man if m["scenario"] == sc and m["pixel_size_nm"] == 1.0][0]
    z = np.load(ROOT / f"data/processed/synth/obsTest/{m['scan_id']}.npz")["height_trace"]
    a.imshow(z, cmap="gray", vmin=np.percentile(z, 1), vmax=np.percentile(z, 99)); a.set_title(f"{sc} {m['sample_category']}\nonset={m['onset_line']} obs={m['first_observable_line']}", fontsize=8)
    a.axhline(103, color="c", lw=.5)
plt.tight_layout(); plt.savefig(ROOT / "results/figures/exp18_scenarios.png", dpi=90)
