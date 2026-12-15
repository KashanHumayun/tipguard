"""R4 pilot evaluation (amendment A6) on r4Dev. Nothing is trained except the pre-declared logistic stacking (out-of-fold).

(a) AUC of Z_W at line first_observable + W: double tip vs matched twin (same line), W in {16, 32, 64, 128}
(b) line-level complementarity (W in {32, 64}, Z at cadence 32, held between updates): out-of-fold logistic by
    surface (GroupKFold 5) on bagD evidence x  vs  x + Z, and  x + exp13 ghost  vs  x + ghost + Z;
    surface bootstrap 2000 (seed 20261215) for the AUC differences. Lines: double-tip scans (>= first observable: 1,
    103..onset-1: 0) and twins (>= 103: 0).
(c) hard negatives: Z on repetitive clean scans (grating, beads) at lines 300/500/700/900, 95th percentile vs the
    median Z of double-tip windows from (a).

  EXTRACT_WORKERS=8 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py r4Dev
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r2_cache.py r4Dev
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r4_eval.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
sys.path.insert(0, str(ROOT / "experiments" / "exp13_stack"))
import r4_pilot as R  # noqa: E402
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END  # noqa: E402

DP = paths.DATA_PROCESSED
OUT = DP / "exp22" / "r4"
LINE_W = (32, 64)


def lev(a):
    a = np.asarray(a, dtype=np.float64)
    return a - np.median(a, axis=1, keepdims=True)


def per_scan(e):
    f = OUT / f"{e['scan_id']}.json"
    if f.exists():
        return
    from ghost_stack import ghost_features
    with np.load(R.synth.SYNTH_DIR / R.SET / e["file"]) as a:
        tr, re = a["height_trace"], a["height_retrace"]
    Z, pitch = lev(tr), e["pixel_size_nm"]
    rng = np.random.default_rng(0)
    out = {"scan_id": e["scan_id"]}
    refs = {W: R.residual_map(Z[:REF_END], pitch, rng, W) for W in R.WINDOWS}
    # (a)/(c): windows ending at specific lines
    if e["degradation_class"] == 3 or e["scan_id"].endswith("_cle"):
        pair = e["scan_id"][:-4] + "_dou"
        with open(R.synth.SYNTH_DIR / R.SET / f"{pair}.json") as fh:
            fo = json.load(fh)["first_observable_line"]
        out["fo"] = fo
        out["a"] = {}
        for W in R.WINDOWS:
            y = (fo if fo is not None and fo >= 0 else 10 ** 6) + W
            out["a"][W] = R.window_Z(Z[y - W + 1:y + 1], pitch, rng, refs[W])[0] if REF_END <= y - W + 1 and y < 1024 else None
    else:
        out["c"] = {W: [R.window_Z(Z[y - W + 1:y + 1], pitch, rng, refs[W])[0] for y in (300, 500, 700, 900)] for W in R.WINDOWS}
    # (b): line series
    if "c" not in out:
        ser = {}
        for W in LINE_W:
            s = np.full(1024, np.nan); last = np.nan
            for y in range(1024):
                if y >= REF_END + W - 1 and (y + 1) % 32 == 0:
                    last = R.window_Z(Z[y - W + 1:y + 1], pitch, rng, refs[W])[0]
                s[y] = last
            ser[W] = s
        np.savez(OUT / f"{e['scan_id']}_lines.npz", Z32=ser[32], Z64=ser[64], ghost=ghost_features(tr, re, pitch))
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        return v
    f.write_text(json.dumps(clean(out)))


def auc_boot(y, p0, p1, g, seed=20261215):
    groups = np.unique(g); idx = {k: np.flatnonzero(g == k) for k in groups}
    rng = np.random.default_rng(seed); d = []
    for _ in range(2000):
        s = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        if len(np.unique(y[s])) == 2:
            d.append(roc_auc_score(y[s], p1[s]) - roc_auc_score(y[s], p0[s]))
    return float(roc_auc_score(y, p1) - roc_auc_score(y, p0)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def oof(X, y, g):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = LogisticRegression(max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    es = json.loads((DP / "exp09" / "feats" / R.SET / "_entries.json").read_text())
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(per_scan, es))
    res = {}
    J = {e["scan_id"]: json.loads((OUT / f"{e['scan_id']}.json").read_text()) for e in es}
    # (a)
    pairs = [e for e in es if e["degradation_class"] == 3]
    res["a"] = {}
    for W in R.WINDOWS:
        zd = [J[e["scan_id"]]["a"][str(W)] for e in pairs]; zt = [J[e["scan_id"][:-4] + "_cle"]["a"][str(W)] for e in pairs]
        ok = [i for i in range(len(pairs)) if zd[i] is not None and zt[i] is not None]
        yv = np.r_[np.ones(len(ok)), np.zeros(len(ok))]; sv = np.r_[[zd[i] for i in ok], [zt[i] for i in ok]]
        by_p = {}
        for p in (1.0, 5.0):
            okp = [i for i in ok if pairs[i]["pixel_size_nm"] == p]
            if okp:
                by_p[str(p)] = round(roc_auc_score(np.r_[np.ones(len(okp)), np.zeros(len(okp))], np.r_[[zd[i] for i in okp], [zt[i] for i in okp]]), 3)
        res["a"][W] = dict(n_pairs=len(ok), auc=round(roc_auc_score(yv, sv), 3), auc_by_pitch=by_p,
                           median_double=float(np.median([zd[i] for i in ok])), median_twin=float(np.median([zt[i] for i in ok])))
    # (c)
    rep = [e for e in es if "rep" in e["scan_id"]]
    res["c"] = {}
    for W in R.WINDOWS:
        zc = [v for e in rep for v in J[e["scan_id"]]["c"][str(W)] if v is not None]
        res["c"][W] = dict(n=len(zc), p95_repetitive=float(np.percentile(zc, 95)), median_double=res["a"][W]["median_double"],
                           ok=bool(np.percentile(zc, 95) < res["a"][W]["median_double"]))
    # (b)
    with np.load(DP / "exp22" / f"llr_{R.SET}.npz") as z:
        L = {k: z[k] for k in z.files}
    rows = {W: [] for W in LINE_W}
    for e in es:
        if "rep" in e["scan_id"]:
            continue
        a = np.load(OUT / f"{e['scan_id']}_lines.npz")
        lab = np.full(1024, -1)
        if e["degradation_class"] == 3:
            fo = e.get("first_observable_line")
            lab[REF_END:e["onset_line"]] = 0
            if fo is not None and fo >= 0:
                lab[fo:] = 1
        else:
            lab[REF_END:] = 0
        keep = lab >= 0
        gh = np.nan_to_num(a["ghost"], nan=0.0)
        for W in LINE_W:
            z = a[f"Z{W}"]; miss = ~np.isfinite(z)
            X = np.column_stack([np.clip(L[e["scan_id"]], -5, 5), np.nan_to_num(z), miss, gh])
            rows[W].append((X[keep], lab[keep], np.full(keep.sum(), e["surface"])))
    res["b"] = {}
    for W in LINE_W:
        X = np.vstack([r[0] for r in rows[W]]); y = np.concatenate([r[1] for r in rows[W]]); g = np.concatenate([r[2] for r in rows[W]])
        p_x, p_xz = oof(X[:, :1], y, g), oof(X[:, :3], y, g)
        p_xg, p_xgz = oof(np.column_stack([X[:, :1], X[:, 3:]]), y, g), oof(X, y, g)
        d1, ci1 = auc_boot(y, p_x, p_xz, g); d2, ci2 = auc_boot(y, p_xg, p_xgz, g)
        res["b"][W] = dict(n_lines=int(len(y)), auc_x=round(roc_auc_score(y, p_x), 4), auc_x_Z=round(roc_auc_score(y, p_xz), 4),
                           auc_x_ghost=round(roc_auc_score(y, p_xg), 4), auc_x_ghost_Z=round(roc_auc_score(y, p_xgz), 4),
                           delta_xZ=round(d1, 4), ci_xZ=ci1, delta_ghostZ=round(d2, 4), ci_ghostZ=ci2)
    go = any(res["b"][W]["delta_xZ"] >= 0.03 and res["b"][W]["ci_xZ"][0] > 0 and res["b"][W]["delta_ghostZ"] >= 0.02
             and res["b"][W]["ci_ghostZ"][0] > 0 and res["c"][W]["ok"] for W in LINE_W)
    res["go"] = bool(go)
    print(json.dumps(res, indent=1, default=float))
    (paths.RESULTS / "metrics" / "exp22_r4_pilot.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
