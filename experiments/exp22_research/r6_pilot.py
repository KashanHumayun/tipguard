"""R6 pilot (amendment A5): do causal cross-sectional geometry features add healthy-vs-degraded evidence beyond bagD?

Per line y (causal: only lines <= y are used):
  peaks on the median-levelled, x-smoothed trace line (prominence >= max(0.4 nm, 4 x robust line noise));
  per peak: prominence h, full width at half prominence w_x (nm), orientation from a structure tensor over
  lines y-4..y (backward y-differences), cross-sectional width w = w_x * |cos(theta_grad)| (only |cos| >= 0.5),
  apex-curvature radius R_hat = w^2 / (4 h)  (parabolic apex z = h - x^2/(2R) gives FWHM = 2 sqrt(R h); holds when the
  imaging apex is blunter than the object; it does NOT need the molecular diameter), and half-width asymmetry.
Window statistics over the last 32 lines' peaks, minus the same statistic over the reference lines 0-102:
  d_logR, d_logw, d_h, d_asym, plus log peak count; "uninformative" (< 5 peaks in window) -> 0 with an indicator.
Test (pre-declared): line-level AUC of healthy (pre-onset, >= line 103) vs degraded (>= first observable) lines,
logistic model on bagD evidence x alone vs x + R6 features, out-of-fold by surface (GroupKFold 5), surface
bootstrap (2000, seed 20261215) for the AUC difference. Go if delta AUC >= 0.02 with CI excluding 0 on DNA-like
surfaces at 1 nm/px.

  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r6_pilot.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, line_labels  # noqa: E402

DP = paths.DATA_PROCESSED
WIN, MINPK = 32, 5
NAMES = ["d_logR", "d_logw", "d_h", "d_asym", "log_npk", "uninf"]


def line_peaks(Z, y, pitch):
    z = ndimage.gaussian_filter1d(Z[y], 1.0)
    noise = 1.4826 * np.median(np.abs(np.diff(Z[y]))) / np.sqrt(2)
    pk, pr = signal.find_peaks(z, prominence=max(0.4, 4 * noise))
    if pk.size == 0:
        return []
    w, _, lft, rgt = signal.peak_widths(z, pk, rel_height=0.5, prominence_data=(pr["prominences"], pr["left_bases"], pr["right_bases"]))
    out = []
    y0 = max(0, y - 4)
    patch_rows = Z[y0:y + 1]
    gy_full = np.diff(Z[max(0, y0 - 1):y + 1], axis=0) if y0 > 0 else np.vstack([np.zeros((1, Z.shape[1])), np.diff(patch_rows, axis=0)])
    gx_full = np.gradient(patch_rows, axis=1)
    for p, h, ww, l_, r_ in zip(pk, pr["prominences"], w, lft, rgt):
        a, b = max(0, p - 6), min(Z.shape[1], p + 7)
        gx, gy = gx_full[:, a:b], gy_full[:, a:b]
        jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
        th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # dominant gradient direction
        c = abs(np.cos(th))
        if c < 0.5:
            continue
        wc = ww * c * pitch
        out.append((np.log(max(wc ** 2 / (4 * h), 1e-3)), np.log(max(wc, 1e-3)), h, (p - l_ - (r_ - p)) / max(ww, 1e-6)))
    return out


def features(trace, pitch):
    Z = np.asarray(trace, dtype=np.float64)
    Z = Z - np.median(Z, axis=1, keepdims=True)
    per = [line_peaks(Z, y, pitch) for y in range(Z.shape[0])]
    ref = [q for y in range(REF_END) for q in per[y]]
    refm = np.median(np.array(ref), axis=0) if len(ref) >= MINPK else None
    F = np.zeros((Z.shape[0], len(NAMES)))
    for y in range(Z.shape[0]):
        win = [q for yy in range(max(0, y - WIN + 1), y + 1) for q in per[yy]]
        F[y, 4] = np.log1p(len(win))
        if refm is None or len(win) < MINPK:
            F[y, 5] = 1.0
            continue
        F[y, :4] = np.median(np.array(win), axis=0) - refm
    return F


def one(args):
    set_name, e = args
    out = DP / "exp22" / "r6" / set_name / f"{e['scan_id']}.npy"
    if out.exists():
        return
    with np.load(DP / "synth" / set_name / f"{e['scan_id']}.npz") as a:
        F = features(a["height_trace"], e["pixel_size_nm"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, F.astype(np.float32))


def load_set(set_name, pitch=1.0, cats=None):
    es = [e for e in json.loads((DP / "exp09" / "feats" / set_name / "_entries.json").read_text())
          if e["pixel_size_nm"] == pitch and (cats is None or e["sample_category"] in cats)]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(one, [(set_name, e) for e in es]))
    with np.load(DP / "exp22" / f"llr_{set_name}.npz") as z:
        L = {k: z[k] for k in z.files}
    X, y, g = [], [], []
    for e in es:
        lab = line_labels(e)
        if e["degradation_class"] == 0:
            lab = np.where(np.arange(1024) >= REF_END, 0, -1)
        keep = lab >= 0
        F = np.load(DP / "exp22" / "r6" / set_name / f"{e['scan_id']}.npy")
        X.append(np.column_stack([np.clip(L[e["scan_id"]], -5, 5), F])[keep]); y.append(lab[keep])
        # group by base surface: r7 levels E and E_acq share surfaces, so the key must not include the set name
        g.append(np.full(keep.sum(), f"r7surf:{e['surface']}" if "surface" in e else f"{set_name}:{e['scan_id']}"))
    return np.vstack(X), np.concatenate(y), np.concatenate(g)


def oof(X, y, g, cols):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = LogisticRegression(max_iter=2000).fit(X[tr][:, cols], y[tr])
        p[te] = m.predict_proba(X[te][:, cols])[:, 1]
    return p


def test(name, X, y, g):
    base, full = oof(X, y, g, [0]), oof(X, y, g, list(range(X.shape[1])))
    a0, a1 = roc_auc_score(y, base), roc_auc_score(y, full)
    groups = np.unique(g); idx = {k: np.flatnonzero(g == k) for k in groups}
    rng = np.random.default_rng(20261215); d = []
    for _ in range(2000):
        s = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        if len(np.unique(y[s])) == 2:
            d.append(roc_auc_score(y[s], full[s]) - roc_auc_score(y[s], base[s]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    r = dict(n_lines=int(len(y)), n_groups=int(len(groups)), auc_bagD=round(a0, 4), auc_plus_r6=round(a1, 4),
             delta=round(a1 - a0, 4), ci=[round(lo, 4), round(hi, 4)], go=bool(a1 - a0 >= 0.02 and lo > 0))
    print(name, r, flush=True)
    return r


def main():
    res = {}
    for name, sets, cats in (("dna_E_1nm", ["r7_E", "r7_E_acq"], None),
                             ("synthB_fibres_1nm", ["synthB"], {"linear_fibers", "circular_fibers"})):
        parts = [load_set(s, 1.0, cats) for s in sets]
        X, y, g = (np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]))
        res[name] = test(name, X, y, g)
    (paths.RESULTS / "metrics" / "exp22_r6_pilot.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
