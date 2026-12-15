"""R10 (bead-prior apex inversion) and R11 (onset-innovation q1/q2) pilots, preregistration A7.

Data: r10Dev = 40 bead surfaces at 1 nm/px x {clean, gradual_blunting, abrupt_fracture}, matched seeds
(same surface, confounders and noise), master seed 2026121680; plus the existing r4Dev (double tip / matched clean).
Go rule (A7): line-level delta AUC (logistic stacking, GroupKFold by surface, surface bootstrap) of bagD x + new
features vs x alone >= 0.02 with CI > 0. Same harness as R6.

Causality:
  R11 q1(y) uses lines y-1..y, q2(y) uses lines y-2..y (GPT definitions, verbatim).
  R10 apex at row r is detected with a (2A+1)^2 max filter and fitted on rows r-3..r+3, so it is assigned to line r+A
  (A = 4 >= 3): every quantity used at line y comes from rows <= y. Reference = apices assigned to lines < REF_END.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r10_r11_pilot.py gen
  EXTRACT_WORKERS=6 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py r10Dev
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r2_cache.py r10Dev
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r10_r11_pilot.py eval
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, line_labels  # noqa: E402
from src.preprocessing import synth  # noqa: E402

DP = paths.DATA_PROCESSED
MASTER, SET = 2026121680, "r10Dev"
V2 = "v2" in sys.argv
A, FIT, WIN = 4, 3, 16          # apex neighbourhood, fit half-size (rows/cols), lines pooled per R-hat estimate
MIN_PROM_NM = 1.0


# ------------------------------------------------------------------------------------------------ data
def plan():
    rng = np.random.default_rng(np.random.SeedSequence(MASTER))
    out = []
    for i in range(40):
        s1, s2, s3 = (int(x) for x in rng.integers(0, 2 ** 63 - 1, 3, dtype=np.int64))
        for kind in ("clean", "gradual_blunting", "abrupt_fracture"):
            sid = f"scan_{SET}_{i:03d}_{kind[:3]}"
            out.append(dict(scan_id=sid, file=sid + ".npz", split=SET, kind=kind, category="beads", pitch=1.0,
                            surface_seed=s1, tip_seed=s2, seed=s3, surface=i))
    return out


def gen_one(p):
    d = synth.SYNTH_DIR / SET
    if (d / f"{p['scan_id']}.npz").exists():
        return
    arrays, meta = synth.simulate_entry(p["category"], p["pitch"], p["kind"], surface_seed=p["surface_seed"],
                                        tip_seed=p["tip_seed"], seed=p["seed"])
    meta.update(scan_id=p["scan_id"], file=p["file"], split=SET, surface=p["surface"])
    synth.save(d, p["scan_id"], {k: arrays[k] for k in ("height_trace", "height_retrace")})
    (d / f"{p['scan_id']}.json").write_text(json.dumps(meta))


def gen():
    from src.preprocessing.decode_cache import labels
    p = plan()
    used = {int(e[k]) for e in labels("train") + labels("val") for k in ("seed", "surface_seed", "tip_seed")}
    for mf in synth.SYNTH_DIR.glob("*/manifest_*.json"):
        for m in json.loads(mf.read_text()):
            used |= {int(m[k]) for k in ("seed", "surface_seed", "tip_seed") if m.get(k) is not None}
    for d in synth.SYNTH_DIR.iterdir():
        if d.is_dir() and d.name != SET and not (d / f"manifest_{d.name}.json").exists():
            for j in d.glob("*.json"):
                m = json.loads(j.read_text())
                used |= {int(m[k]) for k in ("seed", "surface_seed", "tip_seed") if isinstance(m.get(k), int)}
    assert not any(q[k] in used for q in p for k in ("seed", "surface_seed", "tip_seed")), "seed collision"
    (synth.SYNTH_DIR / SET).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(gen_one, p))
    print("generated", len(p), flush=True)


# ------------------------------------------------------------------------------------------------ features
def onset_scores(t, r, p):
    """GPT R11 definitions, verbatim."""
    t, r = [uniform_filter1d(np.asarray(v, float), 3, axis=1, mode='nearest') for v in (t, r)]
    dt, dr = np.diff(t, axis=0), np.diff(r, axis=0)
    q1 = np.r_[0, np.minimum(np.ptp(dt, axis=1), np.ptp(dr, axis=1)) - 2 * p / np.tan(np.deg2rad(15))]
    at, ar = np.diff(dt, axis=0), np.diff(dr, axis=0)
    at -= np.median(at, axis=1, keepdims=True); ar -= np.median(ar, axis=1, keepdims=True)
    q2 = np.r_[0, 0, np.max(np.minimum(at, ar), axis=1)]
    return q1, q2


def apex_R(trace, pitch):
    """Causal per-line R-hat evidence from isolated bead apices (R10)."""
    Z = np.asarray(trace, float)
    Z = Z - np.median(Z, axis=1, keepdims=True)                     # per-line offset (uses that line only)
    n, w = Z.shape
    mx = maximum_filter(Z, size=2 * A + 1, mode="nearest")
    base = np.percentile(Z, 10, axis=1)                             # per-line substrate level
    rows, cols = np.nonzero((Z == mx) & (Z - base[:, None] > MIN_PROM_NM))
    keep = (rows >= FIT) & (rows < n - A) & (cols >= FIT) & (cols < w - FIT)
    rows, cols = rows[keep], cols[keep]
    dy, dx = np.mgrid[-FIT:FIT + 1, -FIT:FIT + 1]
    disk = (dy ** 2 + dx ** 2) <= FIT ** 2
    dyv, dxv = dy[disk] * pitch, dx[disk] * pitch
    D = [np.eye(2 * FIT + 1)[(dy[disk] + FIT)]]                    # per-row offsets inside the fit window
    M = np.column_stack([D[0], dxv, dyv, -(dxv ** 2 + dyv ** 2)])
    Rhat = np.full(n, np.nan); acc = [[] for _ in range(n)]
    for r0, c0 in zip(rows, cols):
        z = Z[r0 - FIT:r0 + FIT + 1, c0 - FIT:c0 + FIT + 1][disk]
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
        a2 = coef[-1]
        if a2 <= 1e-4:
            continue
        h = Z[r0, c0] - base[r0]
        R = 1.0 / (2 * a2) - h                                     # z = h - rho^2/(2(r+R)) -> 1/kappa = 1/(2 a2)
        if np.isfinite(R) and -50 < R < 200:
            acc[min(r0 + A, n - 1)].append(R)                      # available once rows <= r0+A are scanned
    out_med, out_n = np.full(n, np.nan), np.zeros(n)
    for y in range(n):
        vals = [v for k in range(max(0, y - WIN + 1), y + 1) for v in acc[k]]
        if vals:
            out_med[y] = np.median(vals); out_n[y] = len(vals)
    ref_vals = [v for k in range(REF_END) for v in acc[k]]
    ref = np.median(ref_vals) if ref_vals else np.nan
    d = out_med - ref
    uninf = ~np.isfinite(d)
    d = np.where(uninf, 0.0, d)
    return np.column_stack([np.clip(d, -50, 50), uninf.astype(float), np.log1p(out_n)])


def apex_R2(trace, pitch, win=64, min_prom=6.0):
    """R10 v2 (A8.1): sphere fit on bead caps; apex at row r with half-size F is assigned to line r + F (causal)."""
    Z = np.asarray(trace, float)
    Z = Z - np.median(Z, axis=1, keepdims=True)
    n, w = Z.shape
    mx = maximum_filter(Z, size=15, mode="nearest")
    rows, cols = np.nonzero((Z == mx) & (Z > min_prom))
    acc = [[] for _ in range(n)]
    for r0, c0 in zip(rows, cols):
        h = Z[r0, c0]
        F = int(np.ceil(h / pitch))
        if r0 - F < 0 or r0 + F >= n or c0 - F < 0 or c0 + F >= w:
            continue
        blk = Z[r0 - F:r0 + F + 1, c0 - F:c0 + F + 1]
        yy, xx = np.mgrid[-F:F + 1, -F:F + 1]
        m = (blk > h - 0.5 * h) & (yy ** 2 + xx ** 2 <= F ** 2)
        if m.sum() < 12:
            continue
        x, y, z = xx[m] * pitch, yy[m] * pitch, blk[m]
        M = np.column_stack([2 * x, 2 * y, 2 * z, np.ones_like(x)])
        sol, *_ = np.linalg.lstsq(M, x * x + y * y + z * z, rcond=None)
        rho2 = sol[3] + sol[0] ** 2 + sol[1] ** 2 + sol[2] ** 2
        if rho2 <= 0:
            continue
        R = np.sqrt(rho2) - h
        if -20 < R < 100:
            acc[r0 + F].append(R)
    med = np.full(n, np.nan); cnt = np.zeros(n)
    for yv in range(n):
        vals = [v for k in range(max(0, yv - win + 1), yv + 1) for v in acc[k]]
        if vals:
            med[yv] = np.median(vals); cnt[yv] = len(vals)
    ref_vals = [v for k in range(REF_END) for v in acc[k]]
    ref = np.median(ref_vals) if ref_vals else np.nan
    d = med - ref
    uninf = ~np.isfinite(d)
    return np.column_stack([np.clip(np.where(uninf, 0.0, d), -50, 50), uninf.astype(float), np.log1p(cnt)]), acc


def feats(args):
    set_name, e = args
    out = DP / "exp22" / ("r10r11v2" if V2 else "r10r11") / set_name / f"{e['scan_id']}.npz"
    if out.exists():
        return
    with np.load(DP / "synth" / set_name / f"{e['scan_id']}.npz") as a:
        t, r = a["height_trace"], a["height_retrace"]
    p = float(e["pixel_size_nm"])
    q1, q2 = onset_scores(t, r, p)
    R10 = apex_R(t, p) if (e["sample_category"] == "beads" and p == 1.0) else np.zeros((len(t), 3))
    R10b = apex_R2(t, p)[0] if (e["sample_category"] == "beads" and p == 1.0) else np.zeros((len(t), 3))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, q=np.column_stack([q1, q2]).astype(np.float32), R=R10.astype(np.float32), R2=R10b.astype(np.float32))


# ------------------------------------------------------------------------------------------------ evaluation
def load(set_name, filt=lambda e: True):
    es = [e for e in json.loads((DP / "exp09" / "feats" / set_name / "_entries.json").read_text()) if filt(e)]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(feats, [(set_name, e) for e in es]))
    with np.load(DP / "exp22" / f"llr_{set_name}.npz") as z:
        L = {k: z[k] for k in z.files}
    rows = []
    for e in es:
        lab = line_labels(e)
        if e["degradation_class"] == 0:
            lab = np.where(np.arange(1024) >= REF_END, 0, -1)
        k = lab >= 0
        with np.load(DP / "exp22" / ("r10r11v2" if V2 else "r10r11") / set_name / f"{e['scan_id']}.npz") as a:
            q, R = a["q"], a["R"]
            R = a["R2"] if V2 else R
        fo = e.get("first_observable_line", -1)
        near = np.zeros(1024, bool)
        if e["degradation_class"] > 0 and fo is not None and fo >= 0:
            near[fo:fo + 8] = True                                 # descriptive: lines just after first-observable
        rows.append((np.column_stack([np.clip(L[e["scan_id"]], -5, 5), q, R])[k], lab[k],
                     np.full(k.sum(), f"{set_name}:{e['surface']}"), near[k], np.full(k.sum(), e["degradation_class"])))
    X, y, g, nr, c = (np.vstack([r[0] for r in rows]), *[np.concatenate([r[i] for r in rows]) for i in (1, 2, 3, 4)])
    return X, y, g, nr, c


def oof(X, y, g, cols):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = LogisticRegression(max_iter=3000).fit(X[tr][:, cols], y[tr])
        p[te] = m.predict_proba(X[te][:, cols])[:, 1]
    return p


def test(name, X, y, g, cols, near=None):
    base, full = oof(X, y, g, [0]), oof(X, y, g, [0] + cols)
    a0, a1 = roc_auc_score(y, base), roc_auc_score(y, full)
    groups = np.unique(g); idx = {k: np.flatnonzero(g == k) for k in groups}
    rng = np.random.default_rng(20261215); d = []
    for _ in range(2000):
        s = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        if len(np.unique(y[s])) == 2:
            d.append(roc_auc_score(y[s], full[s]) - roc_auc_score(y[s], base[s]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    r = dict(n_lines=int(len(y)), n_groups=int(len(groups)), auc_bagD=round(a0, 4), auc_plus=round(a1, 4),
             delta=round(a1 - a0, 4), ci=[round(lo, 4), round(hi, 4)], go=bool(a1 - a0 >= 0.02 and lo > 0))
    if near is not None:  # descriptive only: new features alone, lines fo..fo+7 vs all negative lines
        m = near | (y == 0)
        r["descr_auc_features_alone_near_onset"] = {str(cc): round(roc_auc_score(y[m], X[m][:, cc]), 4) for cc in cols}
    print(name, r, flush=True)
    return r


def evaluate():
    res = {}
    X, y, g, nr, c = load(SET)
    res["R11_r10Dev_all"] = test("R11 r10Dev (blunt+fracture)", X, y, g, [1, 2], nr)
    res["R10_r10Dev_all"] = test("R10 r10Dev (blunt+fracture)", X, y, g, [3, 4, 5], nr)
    for cls, nm in ((1, "blunting"), (2, "fracture")):
        m = (c == 0) | (c == cls)
        res[f"R10_{nm}"] = test(f"R10 r10Dev {nm}", X[m], y[m], g[m], [3, 4, 5], nr[m])
        res[f"R11_{nm}"] = test(f"R11 r10Dev {nm}", X[m], y[m], g[m], [1, 2], nr[m])
    X, y, g, nr, c = load("r4Dev", lambda e: "surface" in e and e["surface"] < 100)
    res["R11_r4Dev_double"] = test("R11 r4Dev double tip", X, y, g, [1, 2], nr)
    res["go_R10"] = bool(res["R10_r10Dev_all"]["go"])
    res["go_R11"] = bool(res["R11_r10Dev_all"]["go"] or res["R11_r4Dev_double"]["go"])
    print("go R10", res["go_R10"], "go R11", res["go_R11"], flush=True)
    (paths.RESULTS / "metrics" / "exp22_r10_r11_pilot.json").write_text(json.dumps(res, indent=1))


def sanity():
    """A8.1 validity gate: late R-hat (blunted - clean) on matched pairs vs true final radius."""
    es = json.loads((DP / "exp09" / "feats" / SET / "_entries.json").read_text())
    by = {}
    for e in es:
        by.setdefault(e["surface"], {})[e["degradation_class"]] = e
    diffs, truth = [], []
    for s_, d in sorted(by.items()):
        late = {}
        for k in (0, 1):
            with np.load(DP / "synth" / SET / f"{d[k]['scan_id']}.npz") as a:
                _, acc = apex_R2(a["height_trace"], 1.0)
            lo = min(d[1]["onset_line"] + 200, 900)
            late[k] = [v for y in range(lo, 1024) for v in acc[y]]
        if late[0] and late[1]:
            diffs.append(np.median(late[1]) - np.median(late[0])); truth.append(d[1]["tip_params"]["max_radius_nm"])
    diffs, truth = np.array(diffs), np.array(truth)
    from scipy.stats import spearmanr
    rho = float(spearmanr(diffs, truth)[0]); pos = float(np.mean(diffs > 0))
    r = dict(n_pairs=len(diffs), spearman=round(rho, 3), frac_pos=round(pos, 3), median_diff=round(float(np.median(diffs)), 2),
             median_true_R=round(float(np.median(truth)), 1), valid=bool(rho >= 0.5 and pos >= 0.7))
    print("A8.1 sanity", r, flush=True)
    (paths.RESULTS / "metrics" / "exp22_r10_v2_sanity.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    {"gen": gen, "eval": evaluate, "sanity": sanity}[sys.argv[1]]()
