"""R13 (preregistration A9): competition-aligned evidence learning vs standard per-line training.

Identical causal model (Linear 83->64, GELU, GRU 64, Linear 64->1) on the 41 cached per-line features
(+ NaN indicators + log pixel size; no category/source), identical data, budget and seeds; two objectives:
  (a) standard: per-line BCE on bagD line labels; deployed as LLR -> CUSUM (k = 1, h = 10), as bagD
  (b) aligned : E[official penalty]/N over degraded scans + lambda * P(false alarm) over clean scans, with
                hazard h_y = sigmoid(z_y) (h = 0 for y < 103); deployed as p_y = 1 - S_{y+1} (monotone)
E[L] = (N - t) - sum_{y>=t} (N - y) h_y S_y,  S_y = prod_{j<y} (1 - h_j)   (checked against metrics.latency)
Evaluation: the official deterministic evaluator only (tau = calibrate_threshold(clean peaks, 0.05); strict tau).
Selection on synthD (+ obsDev healthy); synthB secondary. synthC / official val / hidden data are not read.

  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r13_survival.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp10_scale"))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, cusum_scores, line_labels, llr_from_proba  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
N = 1024
TRAIN_SETS = ("synthTrain", "synthTrain2", "synthHard", "obsTrain")
SEEDS = (0, 1, 2)
MAX_EPOCHS, PATIENCE, BATCH, LR = 60, 8, 64, 1e-3
FA_TARGET, LAMBDA0, DUAL_STEP = 0.05, 1.0, 2.0
K, CLIP, H = 1.0, 5.0, 10.0
torch.set_num_threads(8)


# ------------------------------------------------------------------------------------------------ data
def load(names):
    import train_eval as t10
    es, X = [], []
    for n in names:
        e, d = t10.load_set(n)
        es += e; X += [d[x["scan_id"]][0] for x in e]
    return es, np.stack(X).astype(np.float32)


class Prep:
    def __init__(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mu = np.nanmean(flat, axis=0); self.sd = np.nanstd(flat, axis=0) + 1e-6

    def __call__(self, X, es):
        Z = (X - self.mu) / self.sd
        nanm = ~np.isfinite(Z)
        Z = np.where(nanm, 0.0, np.clip(Z, -10, 10))
        lp = np.log(np.array([float(e["pixel_size_nm"]) for e in es], np.float32))[:, None, None] * np.ones((1, N, 1), np.float32)
        return np.concatenate([Z, nanm.astype(np.float32), lp], axis=2).astype(np.float32)


def targets(es):
    lab = np.stack([line_labels(e) for e in es]).astype(np.float32)          # +1 / 0 / -1 (excluded)
    for i, e in enumerate(es):
        if e["degradation_class"] == 0:
            lab[i] = np.where(np.arange(N) >= REF_END, 0, -1)
    onset = np.array([e["onset_line"] if e["degradation_class"] > 0 else -1 for e in es], np.int64)
    return lab, onset


# ------------------------------------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.inp = nn.Linear(d_in, 64)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        h, _ = self.gru(F.gelu(self.inp(x)))
        return self.out(h).squeeze(-1)                                         # (B, N) logits


ACTIVE = torch.arange(N) >= REF_END


def log_surv_parts(z):
    """log h_y, log(1 - h_y) with h = 0 before REF_END; log S_y (exclusive) and log S incl."""
    act = ACTIVE.to(z.device)
    log_h = torch.where(act, F.logsigmoid(z), torch.full_like(z, -1e4))
    log_1mh = torch.where(act, F.logsigmoid(-z), torch.zeros_like(z))
    incl = torch.cumsum(log_1mh, dim=1)
    excl = incl - log_1mh
    return log_h, excl, incl


def aligned_loss(z, onset, lam):
    log_h, logS, incl = log_surv_parts(z)
    deg = onset >= 0
    y = torch.arange(N, device=z.device)[None, :]
    loss_terms = []
    if deg.any():
        t = onset[deg][:, None]
        w = torch.where(y >= t, (N - y).float(), torch.zeros_like(y, dtype=torch.float32))
        EL = (N - t.squeeze(1)).float() - (w * torch.exp(log_h[deg] + logS[deg])).sum(1)
        loss_terms.append(EL.mean() / N)
    pfa = None
    if (~deg).any():
        pfa = -torch.expm1(incl[~deg][:, -1])
        loss_terms.append(lam * pfa.mean())
    return sum(loss_terms), (pfa.mean().item() if pfa is not None else None)


def bce_loss(z, lab):
    m = lab >= 0
    return F.binary_cross_entropy_with_logits(z[m], lab[m])


def train(arm, Xtr, lab, onset, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n = len(Xtr); idx = rng.permutation(n); ho, tr = idx[: n // 10], idx[n // 10:]
    Xt, Lt, Ot = torch.from_numpy(Xtr), torch.from_numpy(lab), torch.from_numpy(onset)
    net = Net(Xtr.shape[2]); opt = torch.optim.Adam(net.parameters(), lr=LR)
    lam, best, best_state, bad = LAMBDA0, np.inf, None, 0
    for ep in range(MAX_EPOCHS):
        net.train(); perm = rng.permutation(tr); pf = []
        for b in range(0, len(perm), BATCH):
            j = torch.from_numpy(perm[b:b + BATCH])
            z = net(Xt[j])
            if arm == "standard":
                loss = bce_loss(z, Lt[j])
            else:
                loss, p = aligned_loss(z, Ot[j], lam)
                if p is not None:
                    pf.append(p)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if arm == "aligned" and pf:
            lam = max(0.0, lam + DUAL_STEP * (float(np.mean(pf)) - FA_TARGET))
        net.eval()
        with torch.no_grad():
            j = torch.from_numpy(ho); z = net(Xt[j])
            vl = bce_loss(z, Lt[j]).item() if arm == "standard" else aligned_loss(z, Ot[j], LAMBDA0)[0].item()  # fixed lambda: comparable across epochs
        if vl < best - 1e-5:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
        if bad >= PATIENCE:
            break
    net.load_state_dict(best_state)
    return net, dict(epochs=ep + 1, best_holdout=best, final_lambda=lam)


# ------------------------------------------------------------------------------------------------ deployment + scoring
def deploy(arm, nets, X, prior):
    with torch.no_grad():
        Z = [net(torch.from_numpy(X)).numpy().astype(np.float64) for net in nets]
    if arm == "standard":
        L = np.mean([llr_from_proba(1 / (1 + np.exp(-z)), prior) for z in Z], axis=0)
        S = np.stack([cusum_scores(l, K, CLIP) for l in L]); return S / (S + H)
    logs = []
    for z in Z:
        lz = np.where(np.arange(N) >= REF_END, -np.logaddexp(0, z), 0.0)            # log(1 - h)
        logs.append(np.cumsum(lz, axis=1))
    return -np.expm1(np.mean(logs, axis=0))                                          # 1 - S_{y+1}, seed-averaged


def bagd_P(name, es):
    with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
        S = np.stack([cusum_scores(a[e["scan_id"]].astype(np.float64), K, CLIP) for e in es])
    return S / (S + H)


def score(es, P, tau=None, strict=False):
    clean = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
    peaks = sorted((float(P[i].max()) for i in clean), reverse=True)
    if tau is None:
        tau = float(np.nextafter(peaks[0], np.inf)) if strict else metrics.calibrate_threshold(peaks, 0.05)
    lat, oc = {}, {"valid": 0, "premature": 0, "missed": 0}
    for i, e in enumerate(es):
        if e["degradation_class"] > 0:
            l, o = metrics.latency(metrics.predicted_onset(P[i], tau), e["onset_line"], N)
            lat[i] = float(l); oc[o] += 1
    fa = int(sum(P[i].max() >= tau for i in clean))
    return dict(tau=tau, mean=round(float(np.mean(list(lat.values()))), 2), clean_fa=fa, **oc), lat


def paired(a, b, seed=2026121702):
    ids = sorted(a); d = np.array([b[i] - a[i] for i in ids]); rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return dict(delta=round(float(d.mean()), 2), ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])


def healthy(es, P, tau):
    return int(sum(P[i].max() >= tau for i, e in enumerate(es) if e["degradation_class"] == 0))


def main():
    t0 = time.perf_counter()
    es, X = load(TRAIN_SETS)
    prep = Prep(X); Xtr = prep(X, es); lab, onset = targets(es)
    prior = float(lab[lab >= 0].mean())
    print(f"train pool {len(es)} scans, input dim {Xtr.shape[2]}, prior {prior:.3f} [{time.perf_counter() - t0:.0f}s]", flush=True)
    evals = {}
    for name in ("synthD", "synthB", "obsDev"):
        e, Xe = load([name]); evals[name] = (e, prep(Xe, e))
    res = {"train": {}}
    P = {}
    for arm in ("standard", "aligned"):
        nets = []
        for s in SEEDS:
            net, info = train(arm, Xtr, lab, onset, s); nets.append(net.eval())
            res["train"][f"{arm}_{s}"] = info
            print(f"{arm} seed {s}: {info} [{time.perf_counter() - t0:.0f}s]", flush=True)
            torch.save(net.state_dict(), DP / "exp22" / f"r13_{arm}_{s}.pt")
        for name, (e, Xe) in evals.items():
            P[(arm, name)] = deploy(arm, nets, Xe, prior)
        # descriptive cross-deployment
        other = "aligned" if arm == "standard" else "standard"
        P[(f"{arm}_as_{other}", "synthD")] = deploy(other, nets, evals["synthD"][1], prior)
    for name, (e, _) in evals.items():
        P[("bagD", name)] = bagd_P(name, e)

    ed = evals["synthD"][0]; eo = evals["obsDev"][0]
    for name in ("synthD", "synthB"):
        e = evals[name][0]
        base, lb = score(e, P[("bagD", name)]); bs, lbs = score(e, P[("bagD", name)], strict=True)
        res[name] = {"bagD": dict(m5=base, strict=bs)}
        for arm in ("standard", "aligned"):
            a, la = score(e, P[(arm, name)]); st, lst = score(e, P[(arm, name)], strict=True)
            res[name][arm] = dict(m5=a, strict=st, vs_bagD=paired(lb, la), strict_vs_bagD=paired(lbs, lst))
            if name == "synthD":
                res[name][arm]["obsDev_healthy"] = healthy(eo, P[(arm, "obsDev")], a["tau"])
        if name == "synthD":
            res[name]["bagD"]["obsDev_healthy"] = healthy(eo, P[("bagD", "obsDev")], base["tau"])
            la = score(e, P[("standard", name)])[1]; lb2 = score(e, P[("aligned", name)])[1]
            res[name]["aligned_vs_standard"] = paired(la, lb2)
            for k in ("standard_as_aligned", "aligned_as_standard"):
                res[name][k] = score(e, P[(k, name)])[0]
        print(name, json.dumps(res[name]), flush=True)

    b = res["synthD"]["bagD"]
    gate = {}
    for arm in ("standard", "aligned"):
        r = res["synthD"][arm]
        gate[arm] = dict(improve_10=r["vs_bagD"]["delta"] <= -10 and r["vs_bagD"]["ci"][1] < 0,
                         strict_ok=r["strict"]["mean"] <= b["strict"]["mean"],
                         healthy_ok=r["obsDev_healthy"] <= b["obsDev_healthy"] + 3)
        gate[arm]["candidate"] = all(gate[arm].values())
    res["gate"] = gate
    res["r14_objective"] = "aligned" if res["synthD"]["aligned_vs_standard"]["delta"] <= -5 else "standard"
    print("gate", gate, "R14 objective ->", res["r14_objective"], f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    (paths.RESULTS / "metrics" / "exp22_r13.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
