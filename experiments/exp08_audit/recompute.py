"""Audit 1: independent re-implementation of the CV scoring (no import of src.evaluation.cv_eval)."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys; sys.path.insert(0, str(ROOT / "data/raw/tip_degradation_dataset/code"))
from evaluation import metrics  # official formulas only

labels = json.loads((ROOT / "data/raw/tip_degradation_dataset/data/release/train/manifest_train.json").read_text())
folds = json.loads((ROOT / "configs/cv_folds_train.json").read_text())
E = {e["scan_id"]: e for e in labels}

def load(method):
    if method == "official_baseline":
        return {s: np.load(ROOT / f"data/processed/pred_baseline_train/{s}.npz")["p_deg"] for s in E}
    z = np.load(ROOT / f"data/processed/exp02/pdeg_{method}.npz")
    return {s: z[s] for s in E}

def score(P):
    out = {"fa": 0, "nclean": 0, "valid": 0, "premature": 0, "missed": 0, "lat": []}
    for f in range(5):
        cal = [float(np.max(P[s])) for s in E if folds[s] != f and E[s]["degradation_class"] == 0]
        # my own tau: sort desc, allowed=floor(.05*n), nextafter
        pk = sorted(cal, reverse=True); allowed = int(np.floor(0.05 * len(pk) + 1e-12))
        tau = float(np.nextafter(pk[allowed], np.inf))
        assert tau == metrics.calibrate_threshold(cal, 0.05)
        for s in E:
            if folds[s] != f: continue
            p = np.asarray(P[s], float); hits = np.flatnonzero(p >= tau); trig = int(hits[0]) if hits.size else -1
            y0 = E[s]["onset_line"]
            if E[s]["degradation_class"] == 0:
                out["nclean"] += 1; out["fa"] += trig >= 0
            else:
                if trig < 0: lat, o = 1024 - y0, "missed"
                elif trig < y0: lat, o = 1024 - y0, "premature"
                else: lat, o = trig - y0, "valid"
                out[o] += 1; out["lat"].append(lat)
    lat = np.array(out.pop("lat")); out.update(mean=float(lat.mean()), median=float(np.median(lat)))
    return out

report = {}
for m in ("official_baseline", "exp02_ghost_corr_pos"):
    mine = score(load(m))
    lb = json.loads((ROOT / f"results/metrics/leaderboard/{m}.json").read_text())["all"]
    theirs = dict(fa=lb["n_false_alarms"], nclean=lb["n_clean"], valid=lb["valid"], premature=lb["premature"],
                  missed=lb["missed"], mean=lb["latency_mean"], median=lb["latency_median"])
    report[m] = {"independent": mine, "leaderboard": theirs, "match": all(mine[k] == theirs[k] for k in theirs)}
    print(m, report[m]["match"], mine)

# fold stratification
cnt = {}
for s, f in folds.items():
    k = (E[s]["degradation_class"], E[s]["pixel_size_nm"]); cnt.setdefault(k, [0]*5)[f] += 1
report["fold_counts_class_pitch"] = {f"{k[0]}_{k[1]:g}nm": v for k, v in sorted(cnt.items())}
report["folds_stratified"] = all(max(v) - min(v) == 0 for v in cnt.values())
print("fold counts:", report["fold_counts_class_pitch"], "perfectly stratified:", report["folds_stratified"])
print("folds cover all train scans:", set(folds) == set(E))
(ROOT / "results/metrics/exp08_recompute.json").write_text(json.dumps(report, indent=1))
