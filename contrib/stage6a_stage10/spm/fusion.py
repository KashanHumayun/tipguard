"""Stage 5B: decision-aware fusion of three frozen detectors (GBDT A, change-only
GBDT, CUSUM).

Each base score p_m is mapped to u_m = clip(logit(p_m) - logit(tau_m), -C, C), its
log odds above the detector's own fitting-clean threshold tau_m. The fused evidence
x = sum_m w_m u_m (weights on the simplex) is smoothed by a causal EWMA with half-life
h, and p_deg = sigmoid(S). w and h are chosen by Bayesian optimisation of the official
penalised latency (scripts/stage5b_bo.py). p_deg is a monotone score, not a calibrated
probability of the tip state.

FusionCore is the only fusion code: cached inference and the streaming detector both
call it, one row at a time. Scalar math (math.log, math.exp) is used on purpose so the
two paths give identical floats.
"""

from collections import deque
import json
import math

import numpy as np

from . import ROOT, detector as D, features, supervised as S

WARMUP_ROWS = 96
EPS = 1e-12
CLIP = 4.0
BASES = ("gbdt_A", "changeonly", "cusum")
TREES = ("gbdt_A", "changeonly")
CLEAN_OUTPUT = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
SELECTED_PATH = ROOT / "configs/stage5b_policy.json"


def logit(p):
    p = min(max(float(p), EPS), 1.0 - EPS)
    return math.log(p) - math.log1p(-p)


def centered(p, logit_tau):
    """Clipped log odds above the detector's own threshold (0 = its alarm level)."""
    return min(max(logit(p) - logit_tau, -CLIP), CLIP)


def smoothing(half_life):
    """EWMA weight of the newest row; 1 (no smoothing) at half-life 0."""
    half_life = float(half_life)
    if not 0.0 <= half_life <= 32.0:
        raise ValueError("half-life must lie in [0, 32] rows")
    return 1.0 if half_life == 0.0 else 1.0 - 2.0 ** (-1.0 / half_life)


def conditional(q):
    """A detector's damage-class distribution given damage (classes 1-4)."""
    d = np.asarray(q, dtype=np.float64)[1:]
    total = d.sum()
    return d / total if total > 0 else np.full(4, 0.25)


def check_policy(policy):
    w = [float(policy["weights"][b]) for b in BASES]
    if min(w) < 0 or abs(sum(w) - 1.0) > 1e-12:
        raise ValueError("weights must be non-negative and sum to 1")
    smoothing(policy["half_life"])
    for b in BASES:
        if not 0.0 < float(policy["centers"][b]) < 1.0:
            raise ValueError("centres must be thresholds strictly inside (0, 1)")
    return w


class FusionCore:
    """step(p of the three detectors, class probabilities of the three) -> (p_deg, class_probs).

    One per scan. Rows 0..95 return clean whatever the inputs.
    """

    def __init__(self, policy):
        self.w = check_policy(policy)
        self.logit_tau = [logit(policy["centers"][b]) for b in BASES]
        self.a = smoothing(policy["half_life"])
        self.b = 1.0 - self.a
        self.state = None
        self.rows = 0

    def evidence(self, ps):
        u = [centered(p, c) for p, c in zip(ps, self.logit_tau)]
        return self.w[0] * u[0] + self.w[1] * u[1] + self.w[2] * u[2]

    def step(self, ps, qs):
        t = self.rows
        self.rows += 1
        if t < WARMUP_ROWS:
            return 0.0, CLEAN_OUTPUT.copy()
        x = self.evidence(ps)
        self.state = x if self.state is None else self.a * x + self.b * self.state
        p = 1.0 / (1.0 + math.exp(-self.state))
        mix = (self.w[0] * conditional(qs[0]) + self.w[1] * conditional(qs[1])
               + self.w[2] * conditional(qs[2]))
        return p, np.concatenate([[1.0 - p], p * mix])


def run_cached(policy, base_predictions):
    """(p_deg, class_probs) of one scan from the three stored base outputs.

    base_predictions: [(p_deg (rows,), class_probs (rows, 5))] in BASES order.
    """
    core = FusionCore(policy)
    rows = len(base_predictions[0][0])
    p = np.empty(rows)
    probs = np.empty((rows, 5))
    for t in range(rows):
        p[t], probs[t] = core.step([bp[0][t] for bp in base_predictions],
                                   [bp[1][t] for bp in base_predictions])
    return p, probs


def load_config(path=SELECTED_PATH):
    config = json.loads(path.read_text())
    if config["feature_config_hash"] != features.config_hash():
        raise RuntimeError("base detectors were fitted on a different feature definition")
    check_policy(config)
    return config


class FusionDetector:
    """Official interface: spm.fusion:FusionDetector.

    One causal feature extractor per scan feeds all three base detectors. Uses only
    pixel_size_nm and n_columns of scan_info.
    """

    path = SELECTED_PATH

    def __init__(self, scan_info, config=None):
        config = load_config(type(self).path) if config is None else config
        pitch = float(scan_info["pixel_size_nm"])
        if pitch not in config["pitches_nm"]:
            raise ValueError(f"no training data for pixel size {pitch} nm")
        self.trees, self.windows = {}, {}
        for name in TREES:
            base = config["base_detectors"][name]
            self.trees[name] = S.TreeModel.load(ROOT / base["model_file"])
            self.windows[name] = deque(maxlen=int(base["persistence_rows"]))
        self.cusum = D.StatisticalCore(D.load_params(ROOT / config["base_detectors"]["cusum"]["params_file"]), pitch)
        self.extractor = features.CausalFeatureExtractor(pitch, int(scan_info.get("n_columns", 1024)))
        self.fusion = FusionCore(config)
        self.rows = 0

    def step(self, y, row_trace, row_retrace):
        if y != self.rows:
            raise ValueError("rows must arrive in order, once each")
        self.rows += 1
        vector = self.extractor.step(row_trace, row_retrace)
        # CUSUM sees every row: rows 0..95 build its per-scan reference
        cusum = self.cusum.outputs(*self.cusum.step(
            D.channel_values(self.extractor.base.astype(np.float32), vector)))
        if y < WARMUP_ROWS:
            return self.fusion.step(None, None)
        outs = []
        for name in TREES:
            self.windows[name].append(self.trees[name].probabilities(vector))
            outs.append(S.combine(np.stack(self.windows[name])))
        outs.append(cusum)
        return self.fusion.step([o[0] for o in outs], [o[1] for o in outs])
