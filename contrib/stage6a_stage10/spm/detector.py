"""Statistical sequential detector on a compact subset of the Stage 1 features.

StatisticalCore turns one vector of seven channel values per row into a score.
It is the only scoring code: cached-feature inference and the streaming
detector both call it. It never receives a row index, label or scan identity.
"""

import json

import numpy as np

from . import ROOT, features

# (name, where it comes from, family, direction: +1 = only a rise is evidence)
CHANNELS = (
    ("app_log_radius", "base", "radius", 1),
    ("rough", "base", "morphology", 0),
    ("curv10_peak", "base", "morphology", 0),
    ("band_high", "base", "spectral", 0),
    ("acf_len", "base", "spectral", 0),
    ("tr_decorr", "base", "trace_retrace", 0),
    ("ghost_excess96", "feature", "ghost", 1),
)
NAMES = tuple(c[0] for c in CHANNELS)
FAMILIES = ("radius", "morphology", "spectral", "trace_retrace", "ghost")
_FAMILY = np.array([FAMILIES.index(c[2]) for c in CHANNELS])
_UP = np.array([c[3] == 1 for c in CHANNELS])
# The ghost excess is already a change against the scan's own reference, so it
# is standardised with fitting-data statistics instead of a second reference.
_PER_SCAN = np.array([c[1] == "base" for c in CHANNELS])

# Fixed before any evaluation. Everything else is estimated on fitting data.
COMMON = {
    "reference_rows": 96,
    "min_reference_values": 24,
    # asinh(z): near-linear for small changes, logarithmic for outliers, and no
    # ceiling. A hard clip saturated on clean-scan content changes (fitting data).
    "compression": "asinh",
    "top_families": 2,
    "norm_quantile": 0.95,
    "template_sharpness": 4.0,
    "template_window": (32, 288),  # rows after onset averaged into a class template
    "target_far": 0.05,
}
CONFIGS = {
    "ewma": {"method": "ewma", "lambda": 2 / 33, "norm_floor": 0.5},
    "cusum": {"method": "cusum", "k": 1.0, "cap": 1e6, "norm_floor": 5.0},  # cap: overflow guard only
}
SELECTED_PATH = ROOT / "configs/detector.json"


def channel_values(base_row, feature_row):
    """The seven channels of one row from the (float32) Stage 1 vectors."""
    return np.array([base_row[features.BASE_NAMES.index(n)] if where == "base"
                     else feature_row[features.FEATURE_NAMES.index(n)]
                     for n, where, _, _ in CHANNELS], dtype=np.float64)


def pitch_key(pixel_size_nm):
    return f"{float(pixel_size_nm):g}"


class StatisticalCore:
    """step(values) -> (score >= 0, signed evidence vector). One per scan.

    params holds method settings plus, per pitch, `spread`, `ghost_center`,
    `ghost_spread`, `norm` and optionally `templates`.
    """

    def __init__(self, params, pixel_size_nm):
        key = pitch_key(pixel_size_nm)
        if key not in params["pitch"]:
            raise ValueError(f"no fitted statistics for {key} nm/px")
        self.p, self.stats = params, params["pitch"][key]
        self.rows = 0
        self._buffer = np.full((params["reference_rows"], len(NAMES)), np.nan)
        self._center = np.full(len(NAMES), np.nan)
        self._scale = np.full(len(NAMES), np.nan)
        self.mean = np.zeros(len(NAMES))  # EWMA state
        self.up = np.zeros(len(NAMES))    # CUSUM states
        self.down = np.zeros(len(NAMES))
        self.seen = np.zeros(len(NAMES), dtype=bool)
        self.evidence = np.full(len(NAMES), np.nan)  # per channel, after normalisation

    def _set_reference(self):
        for j, name in enumerate(NAMES):
            if not _PER_SCAN[j]:
                self._center[j] = self.stats["ghost_center"]
                self._scale[j] = self.stats["ghost_spread"]
                continue
            column = self._buffer[:, j]
            column = column[np.isfinite(column)]
            if column.size < self.p["min_reference_values"]:
                continue  # channel stays inactive for this scan
            center = np.median(column)
            spread = 1.4826 * np.median(np.abs(column - center))
            self._center[j] = center
            self._scale[j] = max(spread, self.stats["spread"][name])

    def step(self, values):
        t = self.rows
        self.rows += 1
        values = np.asarray(values, dtype=np.float64)
        warmup = self.p["reference_rows"]
        if t < warmup:
            self._buffer[t] = values
            if t == warmup - 1:
                self._set_reference()
            return 0.0, np.zeros(len(NAMES))

        z = np.arcsinh((values - self._center) / self._scale)
        use = np.isfinite(z)  # missing value or no reference: state is held
        self.seen |= use
        if self.p["method"] == "ewma":
            lam = self.p["lambda"]
            self.mean[use] += lam * (z[use] - self.mean[use])
            evidence = np.where(_UP, np.maximum(self.mean, 0), np.abs(self.mean))
            signed = self.mean
        else:
            k, cap = self.p["k"], self.p["cap"]
            self.up[use] = np.clip(self.up[use] + z[use] - k, 0, cap)
            self.down[use] = np.clip(self.down[use] - z[use] - k, 0, cap)
            evidence = np.where(_UP, self.up, np.maximum(self.up, self.down))
            signed = np.where(_UP, self.up, self.up - self.down)
        norm = np.array([self.stats["norm"][n] for n in NAMES])
        evidence = np.where(self.seen, evidence / norm, np.nan)
        self.evidence = evidence

        family = [evidence[(_FAMILY == f) & self.seen].mean()
                  for f in range(len(FAMILIES)) if (self.seen & (_FAMILY == f)).any()]
        if not family:
            return 0.0, np.zeros(len(NAMES))
        top = sorted(family)[-self.p["top_families"]:]
        return float(np.mean(top)), np.where(self.seen, signed / norm, 0.0)

    def outputs(self, score, signed):
        """p_deg = score / (1 + score): a monotone transform, NOT a probability
        of degradation. class_probs split p_deg by template similarity."""
        p_deg = score / (1.0 + score)
        weights = np.full(4, 0.25)
        templates = self.stats.get("templates")
        length = np.linalg.norm(signed)
        if templates is not None and length > 0:
            t = np.asarray(templates, dtype=np.float64)
            size = np.linalg.norm(t, axis=1) * length
            similarity = np.divide(t @ signed, size, out=np.zeros(4), where=size > 0)
            logits = self.p["template_sharpness"] * similarity
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
        return p_deg, np.concatenate([[1.0 - p_deg], p_deg * weights])


def run_cached(params, pixel_size_nm, base, feature_matrix):
    """p_deg (rows,), class_probs (rows, 5) from cached Stage 1 arrays."""
    core = StatisticalCore(params, pixel_size_nm)
    p_deg = np.empty(len(base))
    probs = np.empty((len(base), 5))
    for t, (b, f) in enumerate(zip(base, feature_matrix)):
        p_deg[t], probs[t] = core.outputs(*core.step(channel_values(b, f)))
    return p_deg, probs


def load_params(path=SELECTED_PATH):
    params = json.loads(path.read_text())
    if params["feature_config_hash"] != features.config_hash():
        raise RuntimeError("detector statistics were fitted on a different feature configuration")
    return params


class StatisticalDetector:
    """Official interface: detector.step(y, row_trace, row_retrace).

    Uses only pixel_size_nm and n_columns from scan_info. p_deg is 0 for the
    first 96 rows (causal reference), so earlier changes cannot be flagged.
    """

    path = SELECTED_PATH

    def __init__(self, scan_info, params=None):
        params = load_params(self.path) if params is None else params
        pitch = scan_info["pixel_size_nm"]
        self.core = StatisticalCore(params, pitch)
        self.extractor = features.CausalFeatureExtractor(pitch, scan_info.get("n_columns", 1024))

    def step(self, y, row_trace, row_retrace):
        if y != self.core.rows:
            raise ValueError("lines must arrive in order, starting at 0")
        vector = self.extractor.step(row_trace, row_retrace)
        values = channel_values(self.extractor.base.astype(np.float32), vector)
        return self.core.outputs(*self.core.step(values))
