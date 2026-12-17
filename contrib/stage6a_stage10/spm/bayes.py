"""Bayesian sequential detector: robust emissions and an absorbing five-state filter.

BlockObserver  rows -> one vector of signed, scan-relative changes per 8-row block
Emissions      diagonal Student-t log likelihood of a vector in each state
BeliefFilter   log-space Bayesian recursion
BayesCore      the three together; cached and streaming inference both call it

States: 0 clean, 1 gradual blunting, 2 abrupt fracture, 3 double tip, 4 debris.
Damage is absorbing. With tempering beta < 1 the update is a generalised
(power-likelihood) Bayesian update, not exact Bayesian inference. Beliefs are
conditional on this model; they are not calibrated physical probabilities.
"""

import json

import numpy as np
from scipy.special import gammaln, logsumexp

from . import ROOT, features

REFERENCE_ROWS = 96
BLOCK = 8
N_STATES = 5
MIN_REFERENCE_VALUES = 24  # of 96, as in Stage 2
MIN_BLOCK_VALUES = 2       # of 8, as in the Stage 1 d8 features

# (name, source). Every "base" value is computed from a single row pair.
# The ghost excess uses a 32-row window, so it is read once per 32 rows.
CHANNELS = (("app_log_radius", "base"), ("rough", "base"), ("curv10_peak", "base"),
            ("band_high", "base"), ("acf_len", "base"), ("tr_decorr", "base"),
            ("ghost_excess32", "feature"))
NAMES = tuple(c[0] for c in CHANNELS)
N_BASE = 6
GHOST = NAMES.index("ghost_excess32")
GHOST_EVERY = 4            # blocks: windows 96-127, 128-159, ... do not overlap
_BASE_AT = np.array([features.BASE_NAMES.index(n) for n in NAMES[:N_BASE]])
_GHOST_AT = features.FEATURE_NAMES.index("ghost_excess32")
SELECTED_PATH = ROOT / "configs/bayes.json"


def pitch_key(pixel_size_nm):
    return f"{float(pixel_size_nm):g}"


def transition_matrix(hazard, weights=(0.25, 0.25, 0.25, 0.25)):
    """Row-stochastic matrix per block; damage is absorbing."""
    t = np.eye(N_STATES)
    t[0, 0] = 1.0 - hazard
    t[0, 1:] = hazard * np.asarray(weights, dtype=np.float64)
    return t


class BlockObserver:
    """Feed one row at a time; returns None, or the block vector on its last row.

    The raw vector holds (block median - reference median) for the base channels
    and the ghost excess. reference_spread is the scan's own 1.4826 MAD. Rows are
    counted only to delimit the reference and the blocks.
    """

    def __init__(self):
        self.rows = 0
        self.blocks = 0
        self._reference = np.empty((REFERENCE_ROWS, N_BASE))
        self._block = np.empty((BLOCK, N_BASE))
        self.center = self.reference_spread = None

    @staticmethod
    def _median(values, need):
        out = np.full(values.shape[1], np.nan)
        for j in range(values.shape[1]):
            v = values[:, j][np.isfinite(values[:, j])]
            if v.size >= need:
                out[j] = np.median(v)
        return out

    def step(self, base_row, feature_row):
        base = np.asarray(base_row, dtype=np.float64)[_BASE_AT]
        t = self.rows
        self.rows += 1
        if t < REFERENCE_ROWS:
            self._reference[t] = base
            if t == REFERENCE_ROWS - 1:
                self.center = self._median(self._reference, MIN_REFERENCE_VALUES)
                self.reference_spread = 1.4826 * self._median(
                    np.abs(self._reference - self.center), MIN_REFERENCE_VALUES)
            return None
        at = (t - REFERENCE_ROWS) % BLOCK
        self._block[at] = base
        if at < BLOCK - 1:
            return None
        self.blocks += 1
        out = np.full(len(CHANNELS), np.nan)
        out[:N_BASE] = self._median(self._block, MIN_BLOCK_VALUES) - self.center
        if self.blocks % GHOST_EVERY == 0:
            out[GHOST] = float(feature_row[_GHOST_AT])
        return out


def normalise(raw, reference_spread, scales):
    """Signed robust changes. `scales` are the fitted pitch-specific constants.

    asinh is linear for small changes and logarithmic for large ones."""
    z = np.empty(np.shape(raw))
    spread = np.fmax(reference_spread, scales["spread"])
    z[..., :N_BASE] = np.asarray(raw)[..., :N_BASE] / spread
    z[..., GHOST] = (np.asarray(raw)[..., GHOST] - scales["ghost_center"]) / scales["ghost_spread"]
    return np.arcsinh(z)


def raw_blocks(base, matrix):
    """(raw block vectors, the scan's reference spread) from cached arrays."""
    observer = BlockObserver()
    blocks = [v for b, f in zip(base, matrix) if (v := observer.step(b, f)) is not None]
    return np.array(blocks), observer.reference_spread


def emission_terms(z, location, scale, nu):
    """Student-t log density [state, channel] of one vector; 0 where missing."""
    constant = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
    residual = (z - location) / scale
    terms = constant - np.log(scale) - (nu + 1) / 2 * np.log1p(residual ** 2 / nu)
    return np.where(np.isfinite(z), terms, 0.0)


class BeliefFilter:
    """alpha_n  proportional to  l_n(state)^beta * sum_i alpha_{n-1}(i) T(i, state)."""

    def __init__(self, hazard, weights, beta=1.0):
        with np.errstate(divide="ignore"):
            self.log_t = np.log(transition_matrix(hazard, weights))
        self.beta = float(beta)
        self.log_belief = np.array([0.0, -np.inf, -np.inf, -np.inf, -np.inf])

    def update(self, log_likelihood):
        prior = logsumexp(self.log_belief[:, None] + self.log_t, axis=0)
        post = prior + self.beta * np.asarray(log_likelihood, dtype=np.float64)
        self.log_belief = post - logsumexp(post)
        return self.log_belief


def belief_outputs(log_belief):
    """(p_deg, five normalised beliefs)."""
    q = np.exp(log_belief)
    q = q / q.sum()
    return float(min(max(1.0 - q[0], 0.0), 1.0)), q


class BayesCore:
    """step(base values, features) of one row -> (p_deg, beliefs)."""

    def __init__(self, params, pixel_size_nm):
        key = pitch_key(pixel_size_nm)
        if key not in params["pitch"]:
            raise ValueError(f"no training data for pixel size {pixel_size_nm} nm")
        fitted = params["pitch"][key]
        self.scales = {k: np.asarray(fitted[k]) for k in ("spread", "ghost_center", "ghost_spread")}
        self.location = np.asarray(fitted["location"], dtype=np.float64)
        self.scale = np.asarray(fitted["scale"], dtype=np.float64)
        if not (np.isfinite(self.location).all() and (self.scale > 0).all()):
            raise ValueError("invalid emission parameters")
        self.nu = float(params["nu"])
        self.observer = BlockObserver()
        self.filter = BeliefFilter(params["hazard"], params["type_weights"], params["beta"])
        self.z = None
        self._out = belief_outputs(self.filter.log_belief)

    def step(self, base_row, feature_row):
        raw = self.observer.step(base_row, feature_row)
        if raw is not None:
            self.z = normalise(raw, self.observer.reference_spread, self.scales)
            self.filter.update(emission_terms(self.z, self.location, self.scale, self.nu).sum(axis=1))
            self._out = belief_outputs(self.filter.log_belief)
        return self._out[0], self._out[1].copy()


def run_cached(params, pixel_size_nm, base, matrix):
    """(p_deg, beliefs) per row from the cached Stage 1 arrays of one scan."""
    core = BayesCore(params, pixel_size_nm)
    out = [core.step(b, f) for b, f in zip(base, matrix)]
    return np.array([p for p, _ in out]), np.array([q for _, q in out])


def load_params(path=SELECTED_PATH):
    params = json.loads(path.read_text())
    if params["feature_config_hash"] != features.config_hash():
        raise RuntimeError("parameters were fitted on a different feature definition")
    return params


class BayesDetector:
    """Official interface. Uses only pixel_size_nm and n_columns of scan_info."""

    path = SELECTED_PATH

    def __init__(self, scan_info, params=None):
        params = load_params(type(self).path) if params is None else params
        pitch = float(scan_info["pixel_size_nm"])
        self.core = BayesCore(params, pitch)
        self.extractor = features.CausalFeatureExtractor(pitch, int(scan_info.get("n_columns", 1024)))
        self.rows = 0

    def step(self, y, row_trace, row_retrace):
        if y != self.rows:
            raise ValueError("rows must arrive in order, once each")
        self.rows += 1
        vector = self.extractor.step(row_trace, row_retrace)
        return self.core.step(self.extractor.base.astype(np.float32), vector)
