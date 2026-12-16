"""Supporting diagnostics on the FITTING scans for the choices in STAGE1_REPORT.md.

1. Can the gradient autocorrelation locate the second apex of a double tip?
2. How often do change features clip, for several reference-scale floors?
3. Apparent-radius missing rate and feature runtime by sample category / pitch.

The true tip offset is used here to check a feature, never to compute one.
Writes reports/stage1_checks.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, data, features as F

LABELS, INPUTS = data.label_entries(), data.input_entries()
FIT = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["fit"]


def cached_base(scan_id):
    with np.load(ROOT / f"cache/features/train/{scan_id}.npz") as z:
        return z["base"].astype(np.float64)


def ghost_localisation(scan_id):
    """Excess autocorrelation averaged over all rows well after onset."""
    entry, label = INPUTS[scan_id], LABELS[scan_id]
    onset, pitch = label["onset_line"], entry["pixel_size_nm"]
    extractor = F.CausalFeatureExtractor(pitch)
    total, count = 0.0, 0
    for y, (a, b) in enumerate(data.stream_rows(entry)):
        a, b = a.astype(float), b.astype(float)
        extractor._ghost_features(y, extractor._detrend(np.minimum(a, b + np.median(a - b))))
        if y >= onset + extractor._reach:
            total = total + extractor._ghost[y % len(extractor._ghost)]
            count += 1
    excess = total / count - extractor._ghost_reference
    allowed = np.where(extractor._annulus, excess, -np.inf)
    d, j = np.unravel_index(np.argmax(allowed), allowed.shape)
    du, dv, dz = label["tip_params"]["offset_nm"]
    if dv < 0:  # autocorrelation is symmetric: fold into d >= 0
        du, dv = -du, -dv
    reach = extractor._reach
    at_truth = excess[int(round(dv / pitch)), int(round(du / pitch)) + reach]
    found = (float((j - reach) * pitch), float(d * pitch))
    return {"scan_id": scan_id, "pitch_nm": pitch, "category": label["sample_category"],
            "true_du_dv_nm": [float(du), float(dv)], "depth_dz_nm": round(float(dz), 2),
            "largest_excess_du_dv_nm": found,
            "within_2px": bool(np.hypot(found[0] - du, found[1] - dv) <= 2 * pitch),
            "share_of_lags_above_truth": float((allowed[extractor._annulus] > at_truth).mean())}


def clipping(floor):
    """Share of 32-row change values at the clip, if all log floors were `floor`."""
    floors = np.array([0.25 if n == "tr_lag" else floor for n in F.BASE_NAMES])
    rows, clip = F.CONFIG["reference_rows"], F.CONFIG["change_clip"]
    hit = seen = 0
    for scan_id in FIT:
        base = cached_base(scan_id)
        reference = np.nanmedian(base[:rows], axis=0)
        scale = np.fmax(1.4826 * np.nanmedian(np.abs(base[:rows] - reference), axis=0), floors)
        windows = np.lib.stride_tricks.sliding_window_view(base, 32, axis=0)[rows - 32:]
        change = np.abs((np.nanmedian(windows, axis=2) - reference) / scale)
        hit += int((change >= clip).sum())
        seen += int(np.isfinite(change).sum())
    return hit / seen


def main():
    warnings.filterwarnings("ignore", "All-NaN", RuntimeWarning)  # band_fine at 5 nm
    doubles = [s for s in FIT if LABELS[s]["degradation_class"] == 3]
    with ProcessPoolExecutor(4) as pool:
        ghost = list(pool.map(ghost_localisation, doubles))
    radius = F.BASE_NAMES.index("app_log_radius")
    missing = {}
    for scan_id in FIT:
        key = LABELS[scan_id]["sample_category"]
        missing.setdefault(key, []).append(float(np.mean(~np.isfinite(cached_base(scan_id)[:, radius]))))
    runtime = json.loads((ROOT / "cache/features/index.json").read_text())["scans"]
    result = {
        "ghost": {"n": len(ghost), "within_2px": sum(g["within_2px"] for g in ghost),
                  "truth_in_top_2_percent": sum(g["share_of_lags_above_truth"] <= 0.02 for g in ghost),
                  "scans": ghost},
        "clip_share_by_floor": {str(f): round(clipping(f), 5) for f in (0.02, 0.05, 0.1)},
        "radius_missing_by_category": {k: {"n": len(v), "mean": round(float(np.mean(v)), 3)}
                                       for k, v in sorted(missing.items())},
        "seconds_per_scan_by_pitch": {
            f"{p:g}nm": {"mean": round(float(np.mean(s)), 2), "max": round(float(np.max(s)), 2)}
            for p in (1.0, 5.0) for s in [[r["seconds"] for r in runtime if r["pixel_size_nm"] == p]]},
    }
    (ROOT / "reports/stage1_checks.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "ghost"}, indent=1))
    print({k: v for k, v in result["ghost"].items() if k != "scans"})


if __name__ == "__main__":
    main()
