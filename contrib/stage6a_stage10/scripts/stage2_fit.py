"""Estimate the statistics, class templates and provisional threshold of both
detector configurations from the FITTING split only.

Writes configs/detector_ewma.json and configs/detector_cusum.json.
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, detector as D, features, stage2
from evaluation.metrics import calibrate_threshold

N_ROWS = 1024
SPREAD_MIN_ROWS = 64
GHOST_FROM = 191  # the 96-row ghost window no longer overlaps its reference


def clean_rows(scan):
    """Rows after the warm-up that are labelled clean."""
    end = scan["onset"] if scan["class"] else N_ROWS
    return slice(D.COMMON["reference_rows"], max(end, D.COMMON["reference_rows"]))


def channel_matrix(scan_id):
    base, matrix = stage2.cached(scan_id)
    return np.stack([D.channel_values(b, f) for b, f in zip(base, matrix)])


def null_statistics(scans, values):
    """Per pitch: typical within-scan spread of every channel on clean rows,
    and centre and spread of the ghost excess."""
    out = {}
    ghost = D.NAMES.index("ghost_excess96")
    for pitch in (1.0, 5.0):
        spreads = [[] for _ in D.NAMES]
        ghost_rows = []
        for scan in scans:
            if scan["pitch"] != pitch:
                continue
            rows = values[scan["id"]][clean_rows(scan)]
            for j in range(len(D.NAMES)):
                column = rows[:, j][np.isfinite(rows[:, j])]
                if column.size >= SPREAD_MIN_ROWS:
                    spreads[j].append(1.4826 * np.median(np.abs(column - np.median(column))))
            end = scan["onset"] if scan["class"] else N_ROWS
            column = values[scan["id"]][GHOST_FROM:max(end, GHOST_FROM), ghost]
            ghost_rows.append(column[np.isfinite(column)])
        pooled = np.concatenate(ghost_rows)
        center = float(np.median(pooled))
        out[D.pitch_key(pitch)] = {
            "spread": {n: max(float(np.median(spreads[j])), features.BASE_FLOORS.get(n, 1e-3))
                       for j, n in enumerate(D.NAMES)},
            "spread_n_scans": {n: len(spreads[j]) for j, n in enumerate(D.NAMES)},
            "ghost_center": center,
            "ghost_spread": float(1.4826 * np.median(np.abs(pooled - center))),
        }
    return out


def trajectory(params, scan, values):
    core = D.StatisticalCore(params, scan["pitch"])
    scores, signed = zip(*(core.step(v) for v in values))
    return core, np.array(scores), np.array(signed)


def channel_norms(params, scans, values):
    """Quantile of each channel's own evidence on clean fitting rows."""
    for key in params["pitch"]:
        params["pitch"][key]["norm"] = {n: 1.0 for n in D.NAMES}
    out = {}
    for pitch in (1.0, 5.0):
        pool = []
        for scan in scans:
            if scan["pitch"] != pitch:
                continue
            core = D.StatisticalCore(params, pitch)
            evidence = []
            for v in values[scan["id"]]:
                core.step(v)
                evidence.append(core.evidence)
            pool.append(np.array(evidence)[clean_rows(scan)])
        pool = np.concatenate(pool)
        out[D.pitch_key(pitch)] = {
            n: max(float(np.nanquantile(pool[:, j], params["norm_quantile"])), params["norm_floor"])
            for j, n in enumerate(D.NAMES)}
    return out


def class_templates(params, scans, values):
    low, high = params["template_window"]
    out = {}
    for pitch in (1.0, 5.0):
        templates = []
        for c in range(1, 5):
            vectors = []
            for scan in scans:
                if scan["pitch"] == pitch and scan["class"] == c:
                    _, _, signed = trajectory(params, scan, values[scan["id"]])
                    start = max(scan["onset"] + low, params["reference_rows"])
                    part = signed[start:scan["onset"] + high]
                    if len(part):
                        vectors.append(part.mean(axis=0))
            templates.append(np.mean(vectors, axis=0).tolist())
        out[D.pitch_key(pitch)] = templates
    return out


def main():
    scans = stage2.scan_table("fit")
    values = {s["id"]: channel_matrix(s["id"]) for s in scans}
    statistics = null_statistics(scans, values)
    for name, config in D.CONFIGS.items():
        params = {**D.COMMON, **config, "name": name,
                  "feature_config_hash": features.config_hash(),
                  "channels": [dict(zip(("name", "source", "family", "rise_only"), c)) for c in D.CHANNELS],
                  "pitch": json.loads(json.dumps(statistics))}
        for key, norm in channel_norms(params, scans, values).items():
            params["pitch"][key]["norm"] = norm
        for key, templates in class_templates(params, scans, values).items():
            params["pitch"][key]["templates"] = templates
        peaks = [float(D.run_cached(params, s["pitch"], *stage2.cached(s["id"]))[0].max())
                 for s in scans if s["class"] == 0]
        params["tau"] = calibrate_threshold(peaks, params["target_far"])
        params["tau_source"] = f"provisional: {len(peaks)} fitting-clean scans"
        (ROOT / f"configs/detector_{name}.json").write_text(json.dumps(params, indent=1) + "\n")
        print(name, "tau", round(params["tau"], 4), "fit-clean peaks", np.round(np.sort(peaks)[::-1][:5], 3))
        for key, stats in params["pitch"].items():
            print(f"  {key} nm norm", {n: round(v, 2) for n, v in stats["norm"].items()})
    for key, stats in statistics.items():
        print(key, "nm spread", {n: round(v, 3) for n, v in stats["spread"].items()},
              "ghost", round(stats["ghost_center"], 3), round(stats["ghost_spread"], 3))


if __name__ == "__main__":
    main()
