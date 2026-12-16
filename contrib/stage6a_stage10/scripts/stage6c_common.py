"""Shared by the Stage 6C scripts (official environment and ml-env; numpy only here):
matched-pair design, simulation-bank design (same generator as Stage 6B), augmented
training arrays and weights, and paths. Only fit/dev scans and fresh simulations are read.
"""

import json

import numpy as np

import stage3_common as T
import stage5b_common as B
import stage6b_common as K
from spm import ROOT, changeonly as A, fusion as F, stage2, supervised as S

RUNS = ROOT / "runs/stage6c"
SPEC = json.loads((ROOT / "configs/stage6c_spec.json").read_text())
PAIR_KEY = 3
AUDIT_KEY = 2
CLASS_NAMES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")
SYNTHETIC_SHARE = 0.25
MODEL = ROOT / "models/stage6c_changeonly_aug.npz"
CO_CONFIG = ROOT / "configs/stage6c_changeonly_aug.json"
POLICY = ROOT / "configs/stage6c_policy.json"
FROZEN = ROOT / "configs/stage6c_frozen.json"


def _cells(cls):
    fifth = "beads" if cls in (1, 3) else "grating"
    return ([("linear_fibers", 1.0)] * 3 + [("bacteria", 1.0)] * 3 + [("circular_fibers", 1.0), ("pores", 1.0)]
            + [("bacteria", 5.0)] * 2 + [("linear_fibers", 5.0), (fifth, 5.0)])


def pair_design():
    """48 matched pairs: shared surface, scan seed, confounders, line rate; own tip seed."""
    root = np.random.SeedSequence(K.SIM_ENTROPY, spawn_key=(PAIR_KEY,))
    children = root.spawn(49)
    rng = np.random.default_rng(children[0])
    cells = [(c, fam, pitch) for c in range(1, 5) for fam, pitch in _cells(c)]
    cube = K._lhs(rng, len(cells), len(K.CONFOUNDER_RANGES))
    n_fine = sum(p < 5 for _, _, p in cells)
    rates = K._lhs(rng, n_fine, 1)[:, 0]
    out, j = [], 0
    for i, (cls, family, pitch) in enumerate(cells):
        surface_seed, noise_seed, tip_seed = (int(v) for v in children[i + 1].generate_state(3, np.uint64))
        conf = {k: float(lo + (hi - lo) * cube[i, m]) for m, (k, (lo, hi)) in enumerate(K.CONFOUNDER_RANGES.items())}
        if pitch < 5:
            rate = K.LINE_RATE_1NM[0] + (K.LINE_RATE_1NM[1] - K.LINE_RATE_1NM[0]) * float(rates[j])
            j += 1
        else:
            rate = 1.0
        out.append({"pair_id": f"pair_{i:02d}", "class": cls, "kind": CLASS_NAMES[cls], "family": family,
                    "pixel_size_nm": pitch, "surface_seed": surface_seed, "noise_seed": noise_seed, "tip_seed": tip_seed,
                    "line_rate_hz": rate, "confounders": conf, "scan_angle_deg": 0})
    return out


def bank_design(key, prefix):
    """Stage 6B bank design for any spawn key (key 0 reproduces the optimisation bank)."""
    root = np.random.SeedSequence(K.SIM_ENTROPY, spawn_key=(key,))
    children = root.spawn(K.N_SIM + 1)
    rng = np.random.default_rng(children[0])
    cube = K._lhs(rng, K.N_SIM, len(K.CONFOUNDER_RANGES))
    rates = K._lhs(rng, K.N_SIM // 2, 1)[:, 0]
    out, n_fine = [], 0
    for i in range(K.N_SIM):
        family = K.FAMILIES[i // (len(K.PITCHES) * K.PER_CELL)]
        pitch = K.PITCHES[(i // K.PER_CELL) % len(K.PITCHES)]
        surface_seed, noise_seed = (int(v) for v in children[i + 1].generate_state(2, np.uint64))
        conf = {k: float(lo + (hi - lo) * cube[i, j]) for j, (k, (lo, hi)) in enumerate(K.CONFOUNDER_RANGES.items())}
        if pitch < 5:
            rate = K.LINE_RATE_1NM[0] + (K.LINE_RATE_1NM[1] - K.LINE_RATE_1NM[0]) * float(rates[n_fine])
            n_fine += 1
        else:
            rate = 1.0
        out.append({"scan_id": f"sim_{prefix}_{i:03d}", "bank": prefix, "family": family, "pixel_size_nm": pitch,
                    "surface_seed": surface_seed, "noise_seed": noise_seed, "line_rate_hz": rate,
                    "confounders": conf, "scan_angle_deg": 0, "tip": "nominal TipState() on every line"})
    return out


BANKS = {"optimisation": lambda: K.design("optimisation"), "audit2": lambda: bank_design(AUDIT_KEY, "au2")}


def load_pairs():
    """[(pair spec, clean features (1024, 111), degraded features (1024, 111))]."""
    out = []
    for p in pair_design():
        with np.load(RUNS / "pairs" / f"{p['pair_id']}.npz") as z:
            out.append((p | {"onset": int(z["onset"])}, z["clean"], z["degraded"]))
    return out


def duplicate_rows(clean, degraded):
    """Rows whose feature vectors are exactly identical in the two scans of a pair."""
    same = (clean == degraded) | (np.isnan(clean) & np.isnan(degraded))
    return same.all(axis=1)


def augmented_arrays(train_scans, pairs, share=SYNTHETIC_SHARE):
    """(x, y, w, origin) for original fitting scans + synthetic pairs.

    Original rows: Stage 5 weights unchanged. Synthetic rows: row_weights-style relative
    weights (degraded rows before onset, or otherwise identical to the clean partner's
    row, are dropped: they repeat the clean partner exactly), rescaled per class to share / (1 - share) of the original total."""
    x0, y0, w0 = T.training_arrays(train_scans)
    classes = [0] * len(pairs) + [p["class"] for p, _, _ in pairs]
    onsets = [-1] * len(pairs) + [p["onset"] for p, _, _ in pairs]
    ws = S.row_weights(classes, onsets)
    xs, ys, wsyn = [], [], []
    for i, (p, clean, degraded) in enumerate(pairs):
        xs.append(clean[S.WARMUP_ROWS:])
        ys.append(np.zeros(1024 - S.WARMUP_ROWS, dtype=np.int64))
        wsyn.append(ws[i])
    for i, (p, clean, degraded) in enumerate(pairs):
        keep = (np.arange(S.WARMUP_ROWS, 1024) >= p["onset"]) & ~duplicate_rows(clean, degraded)[S.WARMUP_ROWS:]
        xs.append(degraded[S.WARMUP_ROWS:][keep])
        ys.append(S.row_labels(p["class"], p["onset"])[S.WARMUP_ROWS:][keep])
        wsyn.append(ws[len(pairs) + i][keep])
    x1, y1, w1 = np.concatenate(xs), np.concatenate(ys), np.concatenate(wsyn)
    factor = share / (1.0 - share)
    for c in range(S.N_CLASSES):
        total0, total1 = w0[y0 == c].sum(), w1[y1 == c].sum()
        if total1 > 0:
            w1[y1 == c] *= factor * total0 / total1
    origin = np.concatenate([np.zeros(y0.size, dtype=np.int8), np.ones(y1.size, dtype=np.int8)])
    return np.concatenate([x0, x1]), np.concatenate([y0, y1]), np.concatenate([w0, w1]), origin


def columns():
    return A.retained_columns()


def fit_scans():
    return stage2.scan_table("fit")


class CenterBank(K.ArrayBank):
    """Stage 5B aligned-score bank with given centres (the augmented change-only centre)."""

    def __init__(self, scans, bases, centers):
        self.split, self.scans, self.bases, self.centers = "given", scans, bases, dict(centers)
        logit_tau = [F.logit(self.centers[b]) for b in F.BASES]
        self.rows = len(bases[0][0][0])
        self.u = np.full((len(scans), self.rows, 3), np.nan)
        self.final = np.empty((len(scans), 3, 4))
        for i, row in enumerate(bases):
            for j, (p, q) in enumerate(row):
                self.u[i, F.WARMUP_ROWS:, j] = [F.centered(v, logit_tau[j]) for v in p[F.WARMUP_ROWS:]]
                self.final[i, j] = F.conditional(q[-1])


def fit_dev_bases(split, scans, augmented):
    """[[gbdt_A, change-only (original or augmented), CUSUM] (p, q) per scan] for oof or dev."""
    spec = B.SPEC["base_detectors"]
    out = []
    for s in scans:
        row = []
        for b in F.BASES:
            folder = (RUNS / "changeonly_aug" / split) if (augmented and b == "changeonly") else (ROOT / spec[b][split])
            with np.load(folder / f"{s['id']}.npz") as z:
                row.append((z["p_deg"], z["class_probs"]))
        out.append(row)
    return out


def sim_bases(bank, augmented):
    """Recorded bank outputs: (scans, bases, gs) with original or augmented change-only."""
    design = BANKS[bank]()
    scans, bases, gs = [], [], []
    for s in design:
        with np.load(RUNS / "sim" / bank / f"{s['scan_id']}.npz") as z:
            p, q, g, pa, qa = z["p"], z["q"], z["G"], z["p_aug"], z["q_aug"]
        scans.append({"id": s["scan_id"], "class": 0, "onset": -1, "pitch": s["pixel_size_nm"], "family": s["family"]})
        co = (pa, qa) if augmented else (p[1], q[1])
        bases.append([(p[0], q[0]), co, (p[2], q[2])])
        gs.append(g)
    return scans, bases, gs


def policy(centers):
    """Stage 6A fusion weights and half-life with the given centres."""
    cfg = json.loads((ROOT / "configs/stage5b_policy.json").read_text())
    return {"weights": cfg["weights"], "half_life": cfg["half_life"], "centers": dict(centers)}
