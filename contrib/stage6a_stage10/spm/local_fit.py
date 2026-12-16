"""Fit-only statistics of the local multiscale detector (spm.local).

Everything is estimated from the scans passed in, which must be fitting scans
(the whole fitting split, or the training folds of one grouped fold).
"""

import numpy as np

from . import features, local as L

N_ROWS = 1024


def clean_rows(scan, n=N_ROWS):
    """Rows after warm-up whose two windows hold only undamaged rows."""
    t = np.arange(n)
    end = scan["onset"] if scan["class"] else n
    return (t >= L.WARMUP_ROWS) & (t < end)


def raw_contrasts(base):
    """[row, window, channel] differences of window medians, through LocalCore."""
    shape = (len(L.WINDOWS), len(L.NAMES))
    neutral = {"pitch": {"0": {"center": np.zeros(shape), "scale": np.ones(shape),
                               "norm": np.ones(len(L.WINDOWS))}}}
    core = L.LocalCore(neutral, 0.0)
    out = np.full((len(base),) + shape, np.nan)
    for t, row in enumerate(base):
        core.step(L.channel_values(row))
        if t >= L.WARMUP_ROWS:
            out[t] = core.contrast
    return out


def normalised(contrast, stats):
    return np.arcsinh((contrast - np.asarray(stats["center"])) / np.asarray(stats["scale"]))


def fit(scans, contrasts):
    """params for spm.local from {scan_id: raw_contrasts} of the given scans."""
    params = {"name": "local", "feature_config_hash": features.config_hash(),
              "channels": [list(c) for c in L.CHANNELS], "windows": list(L.WINDOWS),
              "min_fraction": L.MIN_FRACTION, "warmup_rows": L.WARMUP_ROWS,
              "persistence_rows": L.PERSISTENCE_ROWS, "top_families": L.TOP_FAMILIES,
              "norm_quantile": L.NORM_QUANTILE, "template_rows": list(L.TEMPLATE_ROWS),
              "sharpness": L.SHARPNESS, "fit_scans": sorted(s["id"] for s in scans), "pitch": {}}
    for pitch in (1.0, 5.0):
        group = [s for s in scans if s["pitch"] == pitch]
        pool = np.concatenate([contrasts[s["id"]][clean_rows(s)] for s in group])
        center = np.nanmedian(pool, axis=0)
        scale = np.maximum(1.4826 * np.nanmedian(np.abs(pool - center), axis=0), L.SCALE_FLOOR)
        stats = {"center": center.tolist(), "scale": scale.tolist(),
                 "n_clean_rows": [[int(np.isfinite(pool[:, i, j]).sum()) for j in range(len(L.NAMES))]
                                  for i in range(len(L.WINDOWS))]}
        scores = np.array([L.window_scores(z) for z in normalised(pool, stats)])
        stats["norm"] = [max(float(np.nanquantile(scores[:, i], L.NORM_QUANTILE)), 1e-6)
                         for i in range(len(L.WINDOWS))]
        templates = []
        low, high = L.TEMPLATE_ROWS
        for c in range(1, 5):
            vectors = []
            for s in group:
                if s["class"] != c:
                    continue
                start = max(s["onset"] + low, L.WARMUP_ROWS)
                z = normalised(contrasts[s["id"]][start:s["onset"] + high], stats)
                if len(z):
                    vectors.append(np.nan_to_num(z, nan=0.0).reshape(len(z), -1).mean(axis=0))
            templates.append(np.mean(vectors, axis=0).tolist())
        stats["templates"] = templates
        params["pitch"][L.pitch_key(pitch)] = stats
    return params
