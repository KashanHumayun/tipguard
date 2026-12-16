"""Stage 9 diagnosis (exploratory: written after the pre-declared criteria had been evaluated).

Question: why does a healthy tip on a stationary surface produce events in the blind grid, and how much
independent evidence does a double tip leave at its true lag?

Unit of evidence. Violating pixels come in connected groups, roughly one per feature edge that faces
the lag. The pre-declared rule counts pixels (>= 20 before onset); here the groups are counted
(violation mask of the trace channel, 3x3 dilation, 8-connected labelling). Under a healthy tip on a
stationary sample a group falls before or after a row r in proportion to the tested rows, so
"all n groups before r" has probability f_pre ** n. This is the null against which a vanished
violation rate has to be judged.

Part 1  official TRAIN double tips, oracle lag: groups before and after onset; for the 26 replayable
        scans, the groups that the healthy twin shows after onset and the number of rows after onset at
        which its 1st, 3rd, 5th and 10th group begins (how fast "evidence of absence" can accumulate).
Part 2  synthetic Set A. Healthy tip: groups before/after the pseudo-onset on a thinned lag grid
        (dz = 0.5 nm), to test whether low pixel ratios come from hypotheses with few groups and whether
        the binomial null on group counts is calibrated. Double tip: groups at the true lag.

No threshold of the protocol is changed and nothing here feeds a detector.
Writes reports/stage9_diagnose.json.
"""
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_common as C
import stage9_synth as Y
from simulator import tips as TP, twin as TW

S3 = np.ones((3, 3), dtype=bool)
KS = (1, 3, 5, 10)
DZ_THIN = 0.5


def groups(X, D, du, dv, dz, eps, lo, hi):
    """(number of groups, violating pixels, sorted first rows) for image rows lo <= y < hi."""
    ay = abs(dv)
    A, B = C.lag_terms(X, D, du, dv)
    v = (A - dz > eps) & (B + dz > eps)
    a, b = max(lo - ay, 0), max(hi - ay, 0)
    m = v[a:b]
    if b <= a or not m.any():
        return 0, 0, []
    lab, n = ndimage.label(ndimage.binary_dilation(m, structure=S3), structure=S3)
    first = sorted(int(s[0].start) + a + ay for s in ndimage.find_objects(lab))
    return int(n), int(m.sum()), first


def channel(raw, sigma, pitch):
    X = C.level(raw, sigma)[0]
    return X, C.source_bound(X, C.R_SEC_MAX_NM, pitch)


def pre_post(X, D, du, dv, dz, eps, onset):
    (plo, phi), (qlo, qhi) = C.windows(onset, dv)
    n0, p0, _ = groups(X, D, du, dv, dz, eps, plo, phi)
    n1, p1, first = groups(X, D, du, dv, dz, eps, qlo, qhi)
    r0, r1 = max(phi - plo, 0), max(qhi - qlo, 0)
    f_post = r1 / (r0 + r1) if r0 + r1 > 0 else float("nan")
    p = float(stats.binom.cdf(n1, n0 + n1, f_post)) if (n0 + n1) > 0 and r0 > 0 and r1 > 0 else None
    ratio = (p1 / r1) / (p0 / r0) if (p0 >= 20 and r1 > 0) else None
    return {"groups_pre": n0, "groups_post": n1, "px_pre": p0, "px_post": p1, "rows_pre": r0, "rows_post": r1,
            "f_post": f_post, "p_binomial_lower": p, "pixel_ratio": ratio,
            "post_first_rows_after_onset": [y - onset for y in first[:max(KS)]]}


def rows_to_k(first_rel):
    return {str(k): (first_rel[k - 1] if len(first_rel) >= k else None) for k in KS}


# ----------------------------------------------------------------------------- part 1
def train_one(e):
    pitch = float(e["pixel_size_nm"])
    du, dv, dz, _ = C.lag_px(e, pitch)
    onset = int(e["onset_line"])
    a, b = C.load_train(e)
    sigma = C.noise_sigma(a, b)
    eps = 4 * math.sqrt(2) * sigma + 0.1
    X, D = channel(a, sigma, pitch)
    out = {"scan_id": e["scan_id"], "pitch": pitch, "category": e["sample_category"], "source": e["sample_source"],
           "onset": onset, "du": du, "dv": dv, "dz": dz, "eps": eps, "observable": bool(e["first_observable_line"] >= 0),
           "double": pre_post(X, D, du, dv, dz, eps, onset)}
    if e["sample_source"] == "analytic":
        S, _, conf, _ = C.regenerate(e)
        tw = TW.simulate_scan(S, TP.hold_tip_state(TP.TipState(), C.N), pitch, seed=int(e["seed"]), confounders=conf,
                              line_rate_hz=float(e["line_rate_hz"]))
        ta = tw["height_trace"]
        Xt, Dt = channel(ta, C.noise_sigma(ta, tw["height_retrace"]), pitch)
        out["twin"] = pre_post(Xt, Dt, du, dv, dz, eps, onset)
        out["twin_rows_to_k_groups"] = rows_to_k(out["twin"]["post_first_rows_after_onset"])
    return out


# ----------------------------------------------------------------------------- part 2
def thin_lags(pitch):
    step = 8 if pitch == 1.0 else 2
    return [l for l in Y.grid_lags(pitch) if l[0] % step == 0 and l[1] % step == 0]


def synth_one(spec):
    pitch, onset = spec["pitch"], spec["onset"]
    du, dv, dz, _ = C.lag_px(spec["tip_params"], pitch)
    S, _ = Y.build_scene(spec)
    conf = TW.sample_confounders(spec["seed"])
    rate = TW.sample_line_rate_hz(spec["seed"], pitch)
    out = {"scene_id": spec["scene_id"], "kind": spec["kind"], "pitch": pitch, "onset": onset, "du": du, "dv": dv, "dz": dz}
    for tip in ("healthy", "double"):
        sched = (TP.hold_tip_state(TP.TipState(), C.N) if tip == "healthy"
                 else TP.tip_schedule("double_tip", onset, n_lines=C.N, **spec["tip_params"]))
        scan = TW.simulate_scan(S, sched, pitch, seed=spec["seed"], confounders=conf, line_rate_hz=rate)
        a = scan["height_trace"]
        sigma = C.noise_sigma(a, scan["height_retrace"])
        eps = 4 * math.sqrt(2) * sigma + 0.1
        X, D = channel(a, sigma, pitch)
        rec = {"eps": eps, "true": pre_post(X, D, du, dv, dz, eps, onset)}
        if tip == "healthy":
            rec["thin"] = [dict(pre_post(X, D, lu, lv, DZ_THIN, eps, onset), lag=[lu, lv]) for lu, lv in thin_lags(pitch)]
            for t in rec["thin"]:
                t.pop("post_first_rows_after_onset")
        out[tip] = rec
    return out


if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as pool:
        tr = pool.map(train_one, C.train_double_tips(), chunksize=1)
        sy = pool.map(synth_one, [s for s in Y.specs() if s["set"] == "A"], chunksize=1)
    C.dump(C.REPORTS / "stage9_diagnose.json", {"note": "exploratory, see module docstring", "dz_thin": DZ_THIN,
                                                "wall_seconds": time.time() - t0, "train": tr, "synth_A": sy})
    for r in tr:
        d, t = r["double"], r.get("twin")
        print(r["scan_id"][-3:], f"{r['pitch']:.0f}", r["category"][:10].ljust(10), "obs" if r["observable"] else "unobs",
              f"| double: groups pre {d['groups_pre']:4d} post {d['groups_post']:3d} p {d['p_binomial_lower'] if d['p_binomial_lower'] is None else format(d['p_binomial_lower'], '.1e')}",
              f"| twin post groups {t['groups_post']:4d} rows to k {r['twin_rows_to_k_groups']}" if t else "| no twin")
