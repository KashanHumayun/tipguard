"""Shared by the Stage 5B scripts: base-detector outputs, aligned scores, the policy
domain and the exact official objective. Only fit and dev scans can be loaded; usable
in both the official environment and ml-env (numpy only).
"""

import json
import math

import numpy as np

import stage5_common as C
from stage5_select import at_k
from spm import ROOT, fusion as F, stage2

RUNS = ROOT / "runs/stage5b"
SPEC = json.loads((ROOT / "configs/stage5b_spec.json").read_text())
SEED = 20261214
BUDGET = SPEC["bayesian_optimisation"]["budget"]
N_SOBOL = 8
MAX_HALF_LIFE = 32.0
POINTS = (0, 1, 2)
OOF_TAU_KEY = {"gbdt_A": "gbdt_A", "changeonly": "changeonly", "cusum": "cusum_oof"}
dump = C.dump


def centers():
    """tau_m: each base detector's own official threshold on its OOF clean peaks."""
    tau = json.loads((ROOT / "reports/stage5_oof.json").read_text())["tau"]
    return {b: tau[OOF_TAU_KEY[b]] for b in F.BASES}


def scans_of(split):
    return C.fit_scans() if split in ("oof", "fit") else stage2.scan_table("dev")


def load_bases(split, scans):
    """[[(p_deg, class_probs) of gbdt_A, changeonly, cusum] per scan]."""
    out = []
    for s in scans:
        row = []
        for b in F.BASES:
            with np.load(ROOT / SPEC["base_detectors"][b][split] / f"{s['id']}.npz") as z:
                row.append((z["p_deg"], z["class_probs"]))
        out.append(row)
    return out


def policy(w_a, w_c, half_life, tau=None):
    w_a, w_c = float(w_a), float(w_c)
    w_u = 1.0 - w_a - w_c
    if w_u < 0:  # rounding at the simplex edge
        w_u = 0.0
        w_c = 1.0 - w_a
    out = {"weights": {"gbdt_A": w_a, "changeonly": w_c, "cusum": w_u},
           "half_life": float(half_life), "centers": centers()}
    if tau is not None:
        out["tau"] = tau
    return out


def from_cube(u):
    """Unit cube -> (w_A, w_C, h); uniform on the simplex for uniform (u1, u2)."""
    r = math.sqrt(float(u[0]))
    return 1.0 - r, r * (1.0 - float(u[1])), MAX_HALF_LIFE * float(u[2])


def gp_input(w_a, w_c, half_life):
    return [float(w_a), float(w_c), float(half_life) / MAX_HALF_LIFE]


class Bank:
    """Aligned scores u (scans, rows, 3) and last-row conditional class distributions,
    computed once with fusion.centered / fusion.conditional (the detector's own code)."""

    def __init__(self, split, scans=None):
        self.split = split
        self.scans = scans_of(split) if scans is None else scans
        self.bases = load_bases(split, self.scans)
        self.centers = centers()
        logit_tau = [F.logit(self.centers[b]) for b in F.BASES]
        self.rows = len(self.bases[0][0][0])
        self.u = np.full((len(self.scans), self.rows, 3), np.nan)
        self.final = np.empty((len(self.scans), 3, 4))
        for i, row in enumerate(self.bases):
            for j, (p, q) in enumerate(row):
                self.u[i, F.WARMUP_ROWS:, j] = [F.centered(v, logit_tau[j]) for v in p[F.WARMUP_ROWS:]]
                self.final[i, j] = F.conditional(q[-1])

    def outputs(self, pol):
        """Fast, vectorised over scans; same floating-point operations as FusionCore.
        Returns [(p_deg, final class_probs)] per scan."""
        core = F.FusionCore(pol)  # validation and constants only
        w, a, b = core.w, core.a, core.b
        x = w[0] * self.u[:, :, 0] + w[1] * self.u[:, :, 1] + w[2] * self.u[:, :, 2]
        p = np.zeros((len(self.scans), self.rows))
        state = x[:, F.WARMUP_ROWS]
        for t in range(F.WARMUP_ROWS, self.rows):
            if t > F.WARMUP_ROWS:
                state = a * x[:, t] + b * state
            p[:, t] = [1.0 / (1.0 + math.exp(-s)) for s in state]
        mix = w[0] * self.final[:, 0] + w[1] * self.final[:, 1] + w[2] * self.final[:, 2]
        out = []
        for i in range(len(self.scans)):
            last = p[i, -1]
            out.append((p[i], np.concatenate([[1.0 - last], last * mix[i]])))
        return out

    def reference(self, pol):
        """Row-by-row FusionCore (the streaming code path): [(p_deg, class_probs)]."""
        return [F.run_cached(pol, row) for row in self.bases]


def operating_points(scans, preds, points=POINTS):
    return {str(k): at_k(scans, preds, k) for k in points}
