"""Shared by the Stage 6B scripts (official environment and ml-env; numpy only here):
fresh clean-simulation design, the risk-aware objective of a fusion policy with the
Stage 6A geometric alarm, and helpers. Only fit/dev scans and fresh simulations are read.
"""

import json
import math

import numpy as np

import stage5_common as C
import stage5b_common as B
import stage2_evaluate as E
from spm import ROOT, fusion as F, geometric as GEO, stage2

RUNS = ROOT / "runs/stage6b"
SPEC = json.loads((ROOT / "configs/stage6b_spec.json").read_text())
SIM_ENTROPY = 6206121420261214
BANKS = {"optimisation": 0, "audit": 1}
FAMILIES = ("beads", "linear_fibers", "circular_fibers", "pores", "bacteria", "grating")
PITCHES = (1.0, 5.0)
PER_CELL = 10
N_SIM = len(FAMILIES) * len(PITCHES) * PER_CELL
# official twin.sample_confounders ranges, in Confounders field order
CONFOUNDER_RANGES = {"drift_nm_per_line": (-0.005, 0.005), "drift_settle_nm": (-3, 3),
                     "drift_settle_lines": (30, 300), "tilt_x_nm": (-2, 2), "tilt_y_nm": (-2, 2),
                     "bow_x_nm": (-3, 3), "bow_y_nm": (-1, 1), "line_noise_nm": (0.03, 0.3),
                     "sensor_noise_nm": (0.02, 0.15), "parachute_nm_per_px": (2, 8)}
LINE_RATE_1NM = (1.5, 2.5)
FAR_LIMIT = 0.05
PENALTY = 1024.0
HALF_LIFE_5B = 31.864624440670013
FROZEN = ROOT / "configs/stage6b_frozen.json"


# ---------- simulation design ----------

def _lhs(rng, n, d):
    return (np.argsort(rng.random((d, n)), axis=1).T + rng.random((n, d))) / n


def design(bank):
    """Deterministic list of N_SIM clean-scan specifications of one bank."""
    root = np.random.SeedSequence(SIM_ENTROPY, spawn_key=(BANKS[bank],))
    children = root.spawn(N_SIM + 1)
    rng = np.random.default_rng(children[0])
    cube = _lhs(rng, N_SIM, len(CONFOUNDER_RANGES))
    rates = _lhs(rng, N_SIM // 2, 1)[:, 0]
    out, n_fine = [], 0
    for i in range(N_SIM):
        family = FAMILIES[i // (len(PITCHES) * PER_CELL)]
        pitch = PITCHES[(i // PER_CELL) % len(PITCHES)]
        surface_seed, noise_seed = (int(v) for v in children[i + 1].generate_state(2, np.uint64))
        conf = {k: float(lo + (hi - lo) * cube[i, j]) for j, (k, (lo, hi)) in enumerate(CONFOUNDER_RANGES.items())}
        if pitch < 5:
            rate = LINE_RATE_1NM[0] + (LINE_RATE_1NM[1] - LINE_RATE_1NM[0]) * float(rates[n_fine])
            n_fine += 1
        else:
            rate = 1.0
        out.append({"scan_id": f"sim_{bank[:3]}_{i:03d}", "bank": bank, "family": family, "pixel_size_nm": pitch,
                    "surface_seed": surface_seed, "noise_seed": noise_seed, "line_rate_hz": rate,
                    "confounders": conf, "scan_angle_deg": 0, "tip": "nominal TipState() on every line"})
    return out


def sim_info(spec):
    """Public scan_info, as the official harness would give it (no label, no seed)."""
    return {"scan_id": spec["scan_id"], "pixel_size_nm": spec["pixel_size_nm"],
            "fov_nm": [1024.0 * spec["pixel_size_nm"]] * 2, "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0,
            "sample_source": "analytic", "sample_category": spec["family"], "n_lines": 1024, "n_columns": 1024}


def load_sim(bank):
    """Recorded base outputs and G of a bank: (scans, bases, gs)."""
    specs = design(bank)
    scans, bases, gs = [], [], []
    for s in specs:
        with np.load(RUNS / "sim" / bank / f"{s['scan_id']}.npz") as z:
            p, q, g = z["p"], z["q"], z["G"]
        scans.append({"id": s["scan_id"], "class": 0, "onset": -1, "pitch": s["pixel_size_nm"], "family": s["family"]})
        bases.append([(p[j], q[j]) for j in range(3)])
        gs.append(g)
    return scans, bases, gs


# ---------- banks and objective ----------

class ArrayBank(B.Bank):
    """Stage 5B Bank built from given base outputs (same aligned-score code)."""

    def __init__(self, scans, bases):
        self.split, self.scans, self.bases = "given", scans, bases
        self.centers = B.centers()
        logit_tau = [F.logit(self.centers[b]) for b in F.BASES]
        self.rows = len(bases[0][0][0])
        self.u = np.full((len(scans), self.rows, 3), np.nan)
        self.final = np.empty((len(scans), 3, 4))
        for i, row in enumerate(bases):
            for j, (p, q) in enumerate(row):
                self.u[i, F.WARMUP_ROWS:, j] = [F.centered(v, logit_tau[j]) for v in p[F.WARMUP_ROWS:]]
                self.final[i, j] = F.conditional(q[-1])


def load_g(split, scans):
    folder = ROOT / "runs/stage6a/g" / ("fit" if split in ("oof", "fit") else "dev")
    out = []
    for s in scans:
        with np.load(folder / f"{s['id']}.npz") as z:
            out.append(z["G"])
    return out


def extend(preds, gs):
    """Stage 6A geometric alarm on [(p, final class probs)] (spm.geometric.apply semantics)."""
    out = []
    for (p, final), g in zip(preds, gs):
        fired = np.asarray(g) > GEO.MARGIN_NM
        p2 = np.where(fired, np.maximum(p, GEO.ALARM_SCORE), p)
        if fired[-1]:
            p2[-1], final = GEO.apply(p[-1], final, g[-1])
        out.append((p2, final))
    return out


def threshold(scans, preds, k, idx=None):
    idx = range(len(scans)) if idx is None else idx
    peaks = sorted((float(preds[i][0].max()) for i in idx if not scans[i]["class"]), reverse=True)
    return float(np.nextafter(peaks[k], np.inf)) if k < len(peaks) else math.inf


def point(scans, preds, tau, idx=None):
    idx = range(len(scans)) if idx is None else idx
    sc, pr = [scans[i] for i in idx], [preds[i] for i in idx]
    r = E.evaluate(sc, pr, tau)
    o = r["trigger_outcomes_degraded"]
    return {"tau": tau, "false_alarms": r["false_alarms"], "latency_mean": r["latency_lines"]["mean"],
            "latency_median": r["latency_lines"]["median"], "valid": o["valid"], "premature": o["premature"],
            "missed": o["missed"], "macro_f1": r["macro_f1"],
            "exact_onset": sum(x["degradation_class"] > 0 and x["predicted_onset"] == x["onset_line"] for x in r["per_scan"])}


def far(preds, tau):
    return float(np.mean([p.max() >= tau for p, _ in preds]))


def risk(j0, j1):
    return 0.25 * (j0 + j1) + 0.5 * max(j0, j1)


class Problem:
    """Risk-aware objective on given fitting-scan indices (all 100, or an inner fold set)."""

    def __init__(self, oof_bank, oof_g, sim_bank, sim_g, idx=None):
        self.oof_bank, self.oof_g, self.sim_bank, self.sim_g = oof_bank, oof_g, sim_bank, sim_g
        self.idx = list(range(len(oof_bank.scans))) if idx is None else list(idx)

    def evaluate(self, w_a, w_c, h):
        pol = B.policy(w_a, w_c, h)
        preds = extend(self.oof_bank.outputs(pol), self.oof_g)
        sims = extend(self.sim_bank.outputs(pol), self.sim_g)
        scans = self.oof_bank.scans
        pts = {str(k): point(scans, preds, threshold(scans, preds, k, self.idx), self.idx) for k in (0, 1)}
        j0, j1 = pts["0"]["latency_mean"], pts["1"]["latency_mean"]
        r = far(sims, pts["1"]["tau"])
        R = risk(j0, j1)
        return pol, {"J0": j0, "J1": j1, "R": R, "r": r, "r_tau0": far(sims, pts["0"]["tau"]),
                     "feasible": r <= FAR_LIMIT + 1e-12, "F": R + PENALTY * max(0.0, r - FAR_LIMIT), "points": pts}


def incumbent(history):
    feasible = [i for i, e in enumerate(history) if e["feasible"]]
    if not feasible:
        return None
    return min(feasible, key=lambda i: (history[i]["R"], max(history[i]["J0"], history[i]["J1"]),
                                        history[i]["points"]["1"]["premature"], i))


def wilson(k, n, z=1.959963984540054):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def dump(path, value):
    C.dump(path, value)
