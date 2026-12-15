"""POST-HOC exploratory variant (motivated by exp01 diagnostics, NOT pre-declared):
static reference z with the per-scan MAD floored by the median reference-MAD of the
training-fold clean scans (per pitch, computed inside each CV fold -> no cross-fold leakage).
Same CV folds, same feature-selection rule, same CUSUM (k=1) as static_step."""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from common import CFG, auroc, load_all, paths
from src.features.reference import cusum, to_probability, MAD_TO_SIGMA
paths.use_official_code()
from evaluation import metrics

REF, EARLY, CLIP = CFG["ref_end"], 100, CFG["z_clip"]
entries, feats, names = load_all()
TR = {"tr_absdiff", "tr_std", "tr_slope_corr"}
ref_stats = {}
for e in entries:
    B = feats[e["scan_id"]][:REF]
    med = np.nanmedian(B, 0); mad = np.nanmedian(np.abs(B - med), 0) * MAD_TO_SIGMA
    ref_stats[e["scan_id"]] = (med, mad)

def zscores(e, floor):
    med, mad = ref_stats[e["scan_id"]]
    sig = np.maximum(np.nan_to_num(mad, nan=0), floor) + 1e-12
    z = np.zeros_like(feats[e["scan_id"]])
    z[REF:] = (feats[e["scan_id"]][REF:] - med) / sig
    return np.clip(np.nan_to_num(z, nan=0.0), -CLIP, CLIP)

def baseline_p(sid):
    with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{sid}.npz") as a:
        return a["p_deg"]

out = {}
for fmult in (1.0, 2.0):   # floor = fmult x median clean reference MAD (two pre-stated levels)
    strata = [e["degradation_class"] * 10 + int(e["pixel_size_nm"]) for e in entries]
    skf = StratifiedKFold(5, shuffle=True, random_state=CFG["seed"])
    rows = []
    for tr_idx, te_idx in skf.split(entries, strata):
        tr = [entries[i] for i in tr_idx]; te = [entries[i] for i in te_idx]
        floor = {p: fmult * np.nanmedian([ref_stats[e["scan_id"]][1] for e in tr if e["degradation_class"] == 0 and e["pixel_size_nm"] == p], 0) for p in (1.0, 5.0)}
        Zf = {e["scan_id"]: zscores(e, floor[e["pixel_size_nm"]]) for e in entries}
        pos = np.vstack([Zf[e["scan_id"]][e["onset_line"]:e["onset_line"] + EARLY] for e in tr if e["degradation_class"] > 0])
        neg = np.vstack([Zf[e["scan_id"]][REF:] for e in tr if e["degradation_class"] == 0])
        sc = sorted(((abs(auroc(pos[:, j], neg[:, j]) - .5), j, np.sign(auroc(pos[:, j], neg[:, j]) - .5)) for j, n in enumerate(names) if n not in TR), reverse=True)[:3]
        cols = [j for _, j, _ in sc]; sg = np.array([s for *_, s in sc])
        pf = lambda e: to_probability(cusum(Zf[e["scan_id"]][:, cols], 1.0, sg).max(1))
        tau = metrics.calibrate_threshold([pf(e).max() for e in tr if e["degradation_class"] == 0])
        for e in te:
            trig = metrics.predicted_onset(pf(e), tau)
            if e["degradation_class"] == 0:
                rows.append(("clean", e["pixel_size_nm"], trig >= 0, None, None))
            else:
                lat, o = metrics.latency(trig, e["onset_line"], 1024)
                rows.append((e["degradation_class"], e["pixel_size_nm"], None, lat, o))
        print(f"floor x{fmult}: selected {[names[c] for c in cols]}")
    clean = [r for r in rows if r[0] == "clean"]; deg = [r for r in rows if r[0] != "clean"]
    lats = np.array([r[3] for r in deg]); outs = [r[4] for r in deg]
    res = {"FAR": float(np.mean([r[2] for r in clean])), "valid": outs.count("valid"), "premature": outs.count("premature"),
           "missed": outs.count("missed"), "mean": float(lats.mean()), "median": float(np.median(lats)),
           "by_class_mean": {c: float(np.mean([r[3] for r in deg if r[0] == c])) for c in range(1, 5)},
           "by_class_vpm": {c: [sum(1 for r in deg if r[0] == c and r[4] == k) for k in ("valid", "premature", "missed")] for c in range(1, 5)}}
    out[f"floor_x{fmult}"] = res
    print(json.dumps(res))
out["_note"] = "POST-HOC exploratory; same folds as exp01_cusum_cv.json; official_baseline there: FAR 0.07, 50/13/57, mean 321.2, median 232.0"
(paths.RESULTS / "metrics" / "exp01_posthoc_scale_floor.json").write_text(json.dumps(out, indent=1))
