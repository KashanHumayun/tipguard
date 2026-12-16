"""Stage 9, steps 2-3 and 5: oracle test of the two-point residual on the 30 official TRAIN double tips.

For each scan the released trace and retrace are levelled separately (configs/stage9_protocol.json) and
the violation rate is measured before and after the labelled onset
  * at the true lag (du, dv, dz) from the label manifest (oracle; never available online),
  * at matched control lags (same length, other bearings),
for the primary statistic ("sound") and the three secondary ones ("naive", "maxima", "oracle_R").
Observability comes from the manifest (all 30) and, for the 26 replayable scans, from the noise-free
replay (D, D_ghost, D_blunt). Also stored: the same rates on the noise-free channels, the tolerance of
the sound statistic to errors in lag and dz, and the levelling error against the replay.

Writes reports/stage9_train_oracle.json and runs/stage9/train_oracle/<scan>.npz (per-row counts).
"""
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_common as C
from simulator import tips as TP, twin as TW

KINDS = ("sound", "naive", "maxima", "oracle_R")
TOL = 2e-4
OUT = C.RUNS / "train_oracle"
LAG_ERR = [(1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2), (3, 0), (-3, 0), (0, 3), (0, -3)]
DZ_ERR = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
MIN_PRE = 20


def prepare(a, b, pitch, rsec, eps, sigma=None, do_level=True):
    """Per-channel images and source bounds."""
    chans = []
    for raw in (a, b):
        X = C.level(raw, sigma)[0] if do_level else np.asarray(raw, dtype=np.float64)
        chans.append({"X": X, "D6": C.source_bound(X, C.R_SEC_MAX_NM, pitch),
                      "DR": C.source_bound(X, rsec, pitch) if rsec is not None else None,
                      "peaks": C.local_maxima(X, eps)})
    return chans


def pooled(chans, kind, du, dv, dz, eps):
    cnt = tot = 0
    for c in chans:
        D = {"sound": c["D6"], "naive": c["X"], "maxima": c["X"], "oracle_R": c["DR"]}[kind]
        k, t = C.violation_rows(c["X"], D, du, dv, dz, eps, c["peaks"] if kind == "maxima" else None)
        cnt, tot = cnt + k, tot + t
    return cnt, tot


def summarise(cnt, tot, onset, dv, maxima=False):
    (plo, phi), (qlo, qhi) = C.windows(onset, dv, maxima=maxima)
    pr, pv, pt = C.rate(cnt, tot, plo, phi)
    qr, qv, qt = C.rate(cnt, tot, qlo, qhi)
    ratio = (qr / pr) if (pv >= MIN_PRE and qt > 0) else None
    return {"pre_rate": pr, "pre_viol": pv, "pre_tested": pt, "post_rate": qr, "post_viol": qv, "post_tested": qt,
            "ratio": ratio, "informative": bool(pv >= MIN_PRE)}


def lag_block(chans, du, dv, dz, eps, onset, pitch, kinds=KINDS, keep_rows=None):
    """True-lag and control-lag summaries for each statistic."""
    ctrl = C.control_lags(du, dv, pitch)
    out = {"control_lags": ctrl}
    for kind in kinds:
        mx = kind == "maxima"
        cnt, tot = pooled(chans, kind, du, dv, dz, eps)
        if keep_rows is not None:
            keep_rows[f"{kind}_true_cnt"], keep_rows[f"{kind}_true_tot"] = cnt, tot
        t = summarise(cnt, tot, onset, dv, mx)
        cs = []
        ccnt = ctot = 0
        for cu, cv in ctrl:
            k, n = pooled(chans, kind, cu, cv, dz, eps)
            cs.append(summarise(k, n, onset, cv, mx))
            ccnt, ctot = ccnt + k, ctot + n
        if keep_rows is not None:
            keep_rows[f"{kind}_ctrl_cnt"], keep_rows[f"{kind}_ctrl_tot"] = ccnt, ctot
        ratios = [c["ratio"] for c in cs if c["ratio"] is not None]
        out[kind] = {"true": t, "control_ratios": [c["ratio"] for c in cs],
                     "control_pre_rates": [c["pre_rate"] for c in cs],
                     "control_post_rates": [c["post_rate"] for c in cs],
                     "control_pre_viol": [c["pre_viol"] for c in cs],
                     "control_summary_ratio": float(np.median(ratios)) if ratios else None,
                     "n_informative_controls": len(ratios)}
    return out


def one(e):
    pitch = float(e["pixel_size_nm"])
    du, dv, dz, rsec = C.lag_px(e, pitch)
    onset = int(e["onset_line"])
    a, b = C.load_train(e)
    sigma = C.noise_sigma(a, b)
    eps = 4 * math.sqrt(2) * sigma + 0.1
    out = {"scan_id": e["scan_id"], "pitch": pitch, "source": e["sample_source"], "category": e["sample_category"],
           "onset": onset, "du": du, "dv": dv, "dz": dz, "r_sec": rsec, "lag_nm": float(math.hypot(du, dv) * pitch),
           "sigma_hat": sigma, "sigma_true": e["confounders"]["sensor_noise_nm"], "eps": eps,
           "first_observable_line": int(e["first_observable_line"]), "max_abs_D_nm": float(e["max_abs_D_nm"]),
           "observable": bool(e["first_observable_line"] >= 0),
           "strength": ("unobservable" if e["first_observable_line"] < 0 else
                        "weak" if e["max_abs_D_nm"] < 3.0 else "strong")}
    chans = prepare(a, b, pitch, rsec, eps, sigma)
    rows, twin_rows = {}, {}
    out["observed"] = lag_block(chans, du, dv, dz, eps, onset, pitch, keep_rows=rows)

    # tolerance of the sound statistic to a wrong lag or a wrong dz
    tol = {}
    for eu, ev in LAG_ERR:
        k, n = pooled(chans, "sound", du + eu, dv + ev, dz, eps)
        tol[f"lag{eu:+d},{ev:+d}"] = summarise(k, n, onset, dv + ev)["ratio"]
    for ez in DZ_ERR:
        if dz + ez < 0:
            continue
        k, n = pooled(chans, "sound", du, dv, dz + ez, eps)
        tol[f"dz{ez:+.2f}"] = summarise(k, n, onset, dv)["ratio"]
    out["tolerance_sound"] = tol

    if e["sample_source"] == "analytic":
        S, sched, conf, scan = C.regenerate(e)
        ideal = scan["ideal"].astype(np.float64)
        I0 = C.nominal_image(S, pitch)
        D = (ideal - I0)[onset:]
        sh = np.full_like(I0, -np.inf)
        ys = slice(max(dv, 0), C.N + min(dv, 0)); xs = slice(max(du, 0), C.N + min(du, 0))
        ysrc = slice(max(-dv, 0), C.N + min(-dv, 0)); xsrc = slice(max(-du, 0), C.N + min(-du, 0))
        sh[ys, xs] = I0[ysrc, xsrc]
        Dg = (np.maximum(I0, sh - dz) - I0)[onset:]
        out["replay"] = {"max_D": float(D.max()), "px_D_gt_0.3": int((D > 0.3).sum()), "px_D_gt_eps": int((D > eps).sum()),
                         "rows_D_gt_eps": int((D > eps).any(axis=1).sum()), "post_px": int(D.size),
                         "sum_D": float(D.sum()), "ghost_share": float(Dg.sum() / D.sum()) if D.sum() > 0 else None,
                         "px_Dghost_gt_eps": int((Dg > eps).sum())}
        # healthy-tip twin: same surface, confounders and noise seed, nominal tip throughout
        twin = TW.simulate_scan(S, TP.hold_tip_state(TP.TipState(), C.N), pitch, seed=int(e["seed"]),
                                confounders=conf, line_rate_hz=float(e["line_rate_hz"]))
        ta, tb = twin["height_trace"], twin["height_retrace"]
        out["twin_pre_rows_max_abs_diff"] = float(max(np.abs(ta[:onset] - a[:onset]).max(), np.abs(tb[:onset] - b[:onset]).max()))
        tch = prepare(ta, tb, pitch, rsec, eps, C.noise_sigma(ta, tb))
        out["twin"] = lag_block(tch, du, dv, dz, eps, onset, pitch, keep_rows=twin_rows)
        tr, rt = C.parachuted(ideal, conf, float(e["line_rate_hz"]))
        nf = prepare(tr, rt, pitch, rsec, TOL, do_level=False)
        out["noise_free"] = lag_block(nf, du, dv, dz, TOL, onset, pitch)
        lev = []
        for raw, truth in ((a, tr), (b, rt)):
            err = C.level(raw, sigma)[0] - truth
            re_ = np.median(err, axis=1)
            ce = np.median(err, axis=0)
            k = max(abs(dv), 1), max(abs(du), 1)
            kmax = 40 if pitch == 1.0 else 8
            lev.append({"row_err_true_lag": float(np.abs(re_[k[0]:] - re_[:-k[0]]).max()),
                        "col_err_true_lag": float(np.abs(ce[k[1]:] - ce[:-k[1]]).max()),
                        "row_err_max_lag": float(np.abs(re_[kmax:] - re_[:-kmax]).max()),
                        "col_err_max_lag": float(np.abs(ce[kmax:] - ce[:-kmax]).max())})
        out["level_error"] = lev
    OUT.mkdir(parents=True, exist_ok=True)
    rows.update({f"twin_{k}": v for k, v in twin_rows.items()})
    np.savez_compressed(OUT / f"{e['scan_id']}.npz", **{k: v.astype(np.float32) for k, v in rows.items()})
    return out


if __name__ == "__main__":
    entries = C.train_double_tips()
    with Pool(4) as pool:
        res = pool.map(one, entries, chunksize=1)
    C.dump(C.REPORTS / "stage9_train_oracle.json", {"protocol": str(C.PROTOCOL.relative_to(C.ROOT)), "scans": res})
    for r in res:
        o = r["observed"]
        f = lambda v: "  n/a" if v is None else f"{v:5.2f}"
        print(r["scan_id"][-3:], r["pitch"], r["category"][:10].ljust(10), r["strength"][:6].ljust(6),
              f"eps {r['eps']:.2f}", "| true ratio:", *(f"{k} {f(o[k]['true']['ratio'])}" for k in KINDS),
              "| ctrl:", f(o["sound"]["control_summary_ratio"]),
              f"| pre viol {int(o['sound']['true']['pre_viol'])} post {int(o['sound']['true']['post_viol'])}")
