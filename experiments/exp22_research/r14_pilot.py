"""R14 feasibility pilot (preregistration A9): reference-conditioned raw-window CNN for double tips.

Input at line y (causal): last W = 16 lines of [trace, retrace, trace - retrace], each line median-levelled, plus the
same three channels of the guaranteed-healthy reference block (lines 87..102); all scaled by the scan's reference
robust height scale (computed from lines < 103 only). No category/source inputs. Native lateral resolution.
Encoder: 3 x [conv3x3-GELU x2, maxpool(1,2)] (32/64/128) -> global mean+max -> linear -> logit (window classifier;
the GRU head is only added on scale-up).

Training (permitted pool only): double-tip (class 3) and clean scans of synthTrain, synthTrain2, synthHard, obsTrain.
24 target lines per scan (double-tip scans: 16 from lines >= first-observable, 8 from healthy lines), one random
256-column crop each, seed 2026121703; 10 % scan hold-out for early stopping (max 12 epochs, patience 3), MPS.

Pilot endpoint (A9): r4Dev 60 matched double/twin pairs + 30 repetitive hard negatives, lines >= 103, score every
4 lines held in between; line-level delta AUC of logistic(x + R14) vs logistic(x) by surface (GroupKFold 5,
2000 surface bootstrap) at lines >= first-observable vs all healthy lines. Go: delta >= 0.03 with CI > 0 AND the
repetitive-negative 95th percentile of the R14 score < the median R14 score on double-tip lines.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r14_pilot.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, line_labels  # noqa: E402

DP = paths.DATA_PROCESSED
W, CROP, CADENCE, NT = 16, 256, 4, 24
REF = slice(REF_END - W, REF_END)
POOL = ("synthTrain", "synthTrain2", "synthHard", "obsTrain")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
SEED = 2026121703


def entries(name):
    return json.loads((DP / "exp09" / "feats" / name / "_entries.json").read_text())


def raw(name, sid):
    with np.load(DP / "synth" / name / f"{sid}.npz") as a:
        return a["height_trace"].astype(np.float32), a["height_retrace"].astype(np.float32)


def prep_scan(t, r):
    """Line-levelled channels and the causal reference scale; returns (3, N, X) array."""
    t = t - np.median(t, axis=1, keepdims=True); r = r - np.median(r, axis=1, keepdims=True)
    scale = float(np.median(np.abs(t[:REF_END])) * 1.4826 + 1e-3)                  # reference lines only
    return np.stack([t, r, t - r]) / scale


def window(C, y, c0=None):
    """(6, W, cols) input for line y from prepared channels C (3, N, X); y >= REF_END - 1."""
    cur = C[:, y - W + 1:y + 1]; ref = C[:, REF]
    if c0 is not None:
        cur, ref = cur[..., c0:c0 + CROP], ref[..., c0:c0 + CROP]
    return np.concatenate([cur, ref], 0)


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        L, c = [], 6
        for o in (32, 64, 128):
            L += [nn.Conv2d(c, o, 3, padding=1), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GELU(), nn.MaxPool2d((1, 2))]
            c = o
        self.f = nn.Sequential(*L)
        self.head = nn.Linear(256, 1)

    def forward(self, x):
        h = self.f(x)
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)).squeeze(1)


def build_train():
    rng = np.random.default_rng(SEED)
    Xs, ys, gs = [], [], []
    for name in POOL:
        for e in entries(name):
            if e["degradation_class"] not in (0, 3):
                continue
            lab = line_labels(e)
            if e["degradation_class"] == 0:
                lab = np.where(np.arange(1024) >= REF_END, 0, -1)
            pos = np.flatnonzero(lab == 1); neg = np.flatnonzero(lab == 0)
            if e["degradation_class"] == 3 and len(pos) == 0:
                continue
            ly = (list(rng.choice(pos, 16)) + list(rng.choice(neg, 8))) if e["degradation_class"] == 3 else list(rng.choice(neg, NT))
            C = prep_scan(*raw(name, e["scan_id"]))
            for y in ly:
                c0 = int(rng.integers(0, C.shape[2] - CROP + 1))
                Xs.append(window(C, int(y), c0).astype(np.float16)); ys.append(int(lab[y] == 1)); gs.append(f"{name}:{e['scan_id']}")
    return np.stack(Xs), np.array(ys, np.float32), np.array(gs)


def train(X, y, g):
    rng = np.random.default_rng(SEED)
    ug = np.unique(g); ho = set(rng.choice(ug, len(ug) // 10, replace=False))
    hm = np.array([x in ho for x in g]); tr = np.flatnonzero(~hm); te = np.flatnonzero(hm)
    torch.manual_seed(0)
    net = Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.BCEWithLogitsLoss()
    best, state, bad = np.inf, None, 0
    for ep in range(12):
        net.train(); perm = rng.permutation(tr); t0 = time.time()
        for b in range(0, len(perm), 64):
            j = perm[b:b + 64]
            xb = torch.from_numpy(X[j].astype(np.float32)).to(DEV); yb = torch.from_numpy(y[j]).to(DEV)
            loss = lossf(net(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); ps = []
        with torch.no_grad():
            for b in range(0, len(te), 256):
                ps.append(net(torch.from_numpy(X[te[b:b + 256]].astype(np.float32)).to(DEV)).cpu())
        z = torch.cat(ps); vl = lossf(z, torch.from_numpy(y[te])).item(); auc = roc_auc_score(y[te], z.numpy())
        print(f"epoch {ep}: holdout loss {vl:.4f} auc {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best - 1e-4:
            best, state, bad = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 3:
                break
    net.load_state_dict(state)
    return net.eval()


def score_scan(net, name, sid):
    """Causal R14 score per line (computed every CADENCE lines at full width, held in between)."""
    C = prep_scan(*raw(name, sid))
    ys = list(range(REF_END - 1, 1024, CADENCE))
    out = np.zeros(1024)
    with torch.no_grad():
        for b in range(0, len(ys), 32):
            yb = ys[b:b + 32]
            xb = torch.from_numpy(np.stack([window(C, y) for y in yb])).to(DEV)
            z = net(xb).cpu().numpy()
            for y, v in zip(yb, z):
                out[y:y + CADENCE] = v
    return out


def main():
    t0 = time.time()
    X, y, g = build_train()
    print(f"train windows {len(y)} (pos {int(y.sum())}) from {len(np.unique(g))} scans [{time.time() - t0:.0f}s]", flush=True)
    net = train(X, y, g)
    torch.save(net.state_dict(), DP / "exp22" / "r14_pilot.pt")
    es = entries("r4Dev")
    with np.load(DP / "exp22" / "llr_r4Dev.npz") as a:
        L = {k: a[k] for k in a.files}
    rows, rep_scores, dbl_scores = [], [], []
    for e in es:
        s = score_scan(net, "r4Dev", e["scan_id"])
        lab = line_labels(e)
        if e["degradation_class"] == 0:
            lab = np.where(np.arange(1024) >= REF_END, 0, -1)
        k = lab >= 0
        surf = e.get("surface", -1)
        if surf >= 100:
            rep_scores.append(s[REF_END:])
        if e["degradation_class"] == 3:
            dbl_scores.append(s[lab == 1])
        rows.append((np.column_stack([np.clip(L[e["scan_id"]], -5, 5), s])[k], lab[k], np.full(k.sum(), surf)))
    print(f"scored r4Dev [{time.time() - t0:.0f}s]", flush=True)
    Xr = np.vstack([r[0] for r in rows]); yr = np.concatenate([r[1] for r in rows]); gr = np.concatenate([r[2] for r in rows])

    def oof(cols):
        p = np.zeros(len(yr))
        for tr, te in GroupKFold(5).split(Xr, yr, gr):
            p[te] = LogisticRegression(max_iter=2000).fit(Xr[tr][:, cols], yr[tr]).predict_proba(Xr[te][:, cols])[:, 1]
        return p
    base, full = oof([0]), oof([0, 1])
    a0, a1 = roc_auc_score(yr, base), roc_auc_score(yr, full)
    groups = np.unique(gr); idx = {k: np.flatnonzero(gr == k) for k in groups}
    rng = np.random.default_rng(20261215); d = []
    for _ in range(2000):
        s_ = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        if len(np.unique(yr[s_])) == 2:
            d.append(roc_auc_score(yr[s_], full[s_]) - roc_auc_score(yr[s_], base[s_]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    rep95 = float(np.percentile(np.concatenate(rep_scores), 95)); dmed = float(np.median(np.concatenate(dbl_scores)))
    res = dict(n_lines=int(len(yr)), auc_bagD=round(a0, 4), auc_plus_r14=round(a1, 4), delta=round(a1 - a0, 4),
               ci=[round(lo, 4), round(hi, 4)], auc_r14_alone=round(roc_auc_score(yr, Xr[:, 1]), 4),
               rep_p95=round(rep95, 3), double_median=round(dmed, 3), runtime_s=round(time.time() - t0))
    res["go"] = bool(res["delta"] >= 0.03 and lo > 0 and rep95 < dmed)
    print("R14 pilot", res, flush=True)
    (paths.RESULTS / "metrics" / "exp22_r14_pilot.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
