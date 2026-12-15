"""R2 development: pre-declared sequential statistics (preregistration section 3, R2) on the cached bagD evidence.
Scored on synthB ONLY (development). Official train / obsTest / synthC are not read here.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r2_dev.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, cusum_scores, line_labels  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
CLIP = 5.0
KGRID = (0.0, 0.5, 1.0, 2.0, 3.0)


def entries(name):
    return json.loads((DP / "exp09" / "feats" / name / "_entries.json").read_text())


def llr(name):
    with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
        return {k: a[k].astype(np.float64) for k in a.files}


def cusum(x, k):
    return cusum_scores(x, k, CLIP)  # official start at REF_END (lines < REF_END are the reference window)


def glr(x, mu0, var_eff, W, dmin):
    """Window-limited GLR for an upward mean shift >= dmin in a Gaussian stream (causal: uses x[:t+1])."""
    d = np.clip(x, -CLIP, CLIP) - mu0
    c = np.concatenate([[0.0], np.cumsum(d)])
    n = len(d); out = np.zeros(n)
    for t in range(REF_END, n):
        lo = max(REF_END, t + 1 - W)
        nn = (t + 1) - np.arange(lo, t + 1)            # window lengths
        sd = c[t + 1] - c[lo:t + 1]                   # sums over [nu, t]
        mu = np.maximum(dmin, sd / nn)
        out[t] = max(0.0, float(np.max((mu * sd - nn * mu * mu / 2) / var_eff)))
    return out


def score(es, P, strict=False):
    peaks = sorted((float(P[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0), reverse=True)
    tau = float(np.nextafter(peaks[0], np.inf)) if strict else metrics.calibrate_threshold(peaks, 0.05)
    lat, oc = [], {"valid": 0, "premature": 0, "missed": 0}
    for e in es:
        if e["degradation_class"] > 0:
            l, o = metrics.latency(metrics.predicted_onset(P[e["scan_id"]], tau), e["onset_line"], 1024)
            lat.append(l); oc[o] += 1
    return dict(mean=round(float(np.mean(lat)), 2), **oc), np.array(lat)


def main():
    es = entries("synthB"); L = llr("synthB")
    clean = [e["scan_id"] for e in es if e["degradation_class"] == 0]
    cl = [np.clip(L[s][REF_END:], -CLIP, CLIP) for s in clean]
    xc = np.concatenate(cl)
    mu0, s0 = float(xc.mean()), float(xc.std())
    # pooled lag-1 autocorrelation of the centred clean streams (robust to constant streams)
    phi = float(sum(((v[1:] - mu0) * (v[:-1] - mu0)).sum() for v in cl) / sum(((v - mu0) ** 2).sum() for v in cl))
    var_eff = s0 ** 2 * (1 + phi) / (1 - phi)
    print(f"clean evidence: mu0 {mu0:.3f} sd {s0:.3f} AR1 phi {phi:.3f} -> variance inflation {(1+phi)/(1-phi):.2f}")
    res = {"stats": dict(mu0=mu0, sd0=s0, phi=phi, var_eff=var_eff)}

    def run(cid, P):
        a, la = score(es, P); b, lb = score(es, P, strict=True)
        res[cid] = dict(m5=a, strict=b); print(f"{cid:28s} 5%: {a}   strict: {b}", flush=True)

    S = {k: {s: cusum(v, k) for s, v in L.items()} for k in KGRID}
    for k in KGRID:
        run(f"C0_cusum_k{k}", S[k])
    q = {k: float(np.percentile([S[k][s].max() for s in clean], 95)) for k in KGRID}
    run("C1_multichart", {s: np.max([S[k][s] / q[k] for k in KGRID], axis=0) for s in L})
    run("C3_mixture", {s: np.logaddexp.reduce([S[k][s] for k in KGRID], axis=0) for s in L})
    for W in (64, 128, 256):
        for dmin in (0.5, 1.0):
            run(f"C2_glr_W{W}_d{dmin}", {s: glr(v, mu0, var_eff, W, dmin) for s, v in L.items()})
    # C4: isotonic calibration of x -> line-level log-odds, on synthB lines thinned to every 8th line
    xs, ys = [], []
    for e in es:
        lab = line_labels(e)
        idx = np.arange(0, 1024, 8); keep = idx[lab[idx] >= 0]
        xs.append(np.clip(L[e["scan_id"]][keep], -CLIP, CLIP)); ys.append(lab[keep])
    xs, ys = np.concatenate(xs), np.concatenate(ys).astype(float)
    iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(xs, ys)
    prior = ys.mean(); lo_prior = np.log(prior / (1 - prior))
    Lc = {s: np.log(iso.predict(np.clip(v, -CLIP, CLIP))) - np.log1p(-iso.predict(np.clip(v, -CLIP, CLIP))) - lo_prior for s, v in L.items()}
    print(f"C4 calibration: {len(xs)} lines, positive fraction {prior:.3f}")
    for k in (0.0, 0.5, 1.0, 2.0):
        run(f"C4_iso_k{k}", {s: cusum(v, k) for s, v in Lc.items()})
    (paths.RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / "metrics" / "exp22_r2_dev.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
