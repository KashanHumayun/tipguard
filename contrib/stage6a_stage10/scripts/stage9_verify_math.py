"""Stage 9, step 1: check the max-type imaging constraint against the official simulator.

For every analytic TRAIN double-tip scan (26 of 30; the four real-derived scans cannot be replayed
because their base images are not shipped) this script
  1. replays the scan with the official simulator and compares it bit for bit with the released file;
  2. recomputes the official observability fields (max |D|, first observable line) from the replay;
  3. checks Proposition 1:  J = max(I0, I_sec(. - d) - dz) on post-onset rows (noise-free image);
  4. measures the residual of the two-point constraint on the noise-free image for three source bounds
     (naive X, X (+) T_Rsec, X (+) T_6), over all pixels and at 2-D local maxima;
  5. repeats 4 on the noise-free trace, retrace and min(trace, retrace) (feedback tails only).
Writes reports/stage9_math_check.json. Oracle parameters are used; nothing here is a detector.
"""
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_common as C

TOL = 2e-4          # nm; float32 rounding of images holding values up to ~100 nm
ALPHA = math.radians(15.0)


def post_stats(X, D, du, dv, dz, onset, mask=None):
    cnt, tot = C.violation_rows(X, D, du, dv, dz, TOL, mask)
    _, (lo, hi) = C.windows(onset, dv, maxima=mask is not None)
    A, B = C.lag_terms(X, D, du, dv)
    rho = C.residual(A, B, dz)
    a = abs(dv)
    seg = rho[max(lo - a, 0):hi - a]
    if mask is not None:
        seg = np.where(mask[a:C.N - a, abs(du):C.N - abs(du)][max(lo - a, 0):hi - a], seg, 0.0)
    return {"viol": float(cnt[lo:hi].sum()), "tested": float(tot[lo:hi].sum()),
            "max_rho_nm": float(seg.max()) if seg.size else 0.0}


def pre_stats(X, D, du, dv, dz, onset, mask=None):
    cnt, tot = C.violation_rows(X, D, du, dv, dz, TOL, mask)
    (lo, hi), _ = C.windows(onset, dv)
    return {"viol": float(cnt[lo:hi].sum()), "tested": float(tot[lo:hi].sum())}


def one(e):
    pitch = float(e["pixel_size_nm"])
    du, dv, dz, rsec = C.lag_px(e, pitch)
    onset = int(e["onset_line"])
    S, sched, conf, scan = C.regenerate(e)
    out = {"scan_id": e["scan_id"], "pitch": pitch, "category": e["sample_category"], "du": du, "dv": dv,
           "dz": dz, "r_sec": rsec, "onset": onset}

    # 1. bit-exact replay
    a, b = C.load_train(e)
    out["replay_bit_exact"] = bool(np.array_equal(a, scan["height_trace"]) and np.array_equal(b, scan["height_retrace"]))

    # 2. official observability fields
    ideal = scan["ideal"].astype(np.float64)
    I0 = C.nominal_image(S, pitch)
    Dm = np.abs(ideal - I0).max(axis=1)[onset:]
    hit = np.flatnonzero(Dm > e["observable_threshold_nm"])
    out["max_abs_D"] = float(Dm.max())
    out["max_abs_D_manifest"] = float(e["max_abs_D_nm"])
    out["first_observable"] = int(onset + hit[0]) if hit.size else -1
    out["first_observable_manifest"] = int(e["first_observable_line"])
    out["pre_rows_equal_nominal"] = bool(np.array_equal(scan["ideal"][:onset], I0[:onset].astype(np.float32)))

    # 3. Proposition 1 (second-apex image on the grid grown by the lag)
    relief = float(np.ptp(S))
    pad = max(abs(du), abs(dv))
    Isec = C.dilate(S, C.cone_kernel(rsec, pitch, relief), pad=pad)
    ghost = Isec[pad - dv:pad - dv + C.N, pad - du:pad - du + C.N] - dz
    pred = np.maximum(I0, ghost)
    out["prop1_max_abs_err_post"] = float(np.abs(pred[onset:] - ideal[onset:]).max())
    post = ideal[onset:]
    ghost_px = post > I0[onset:] + TOL
    out["ghost_contact_fraction_post"] = float(ghost_px.mean())
    out["second_apex_excess_max"] = float((Isec[pad:pad + C.N, pad:pad + C.N] - I0).max())
    out["second_apex_excess_bound"] = float((rsec - C.R0_NM) * (1 / math.sin(ALPHA) - 1))

    # 4/5. residual of the two-point constraint on noise-free images
    tr, rt = C.parachuted(ideal, conf, float(e["line_rate_hz"]))
    images = {"ideal": ideal, "trace": tr, "retrace": rt, "min": np.minimum(tr, rt)}
    out["tails_fraction"] = float(((tr > ideal + TOL) | (rt > ideal + TOL)).mean())
    out["tail_overlap_fraction"] = float((np.minimum(tr, rt) > ideal + TOL).mean())
    res = {}
    for name, X in images.items():
        bounds = {"naive": X, "T_rsec": C.source_bound(X, rsec, pitch), "T_6": C.source_bound(X, C.R_SEC_MAX_NM, pitch)}
        for bname, D in bounds.items():
            r = post_stats(X, D, du, dv, dz, onset)
            r["pre"] = pre_stats(X, D, du, dv, dz, onset)
            res[f"{name}/{bname}"] = r
        peaks = C.local_maxima(X, -np.inf)
        r = post_stats(X, X, du, dv, dz, onset, peaks)
        r["pre"] = pre_stats(X, X, du, dv, dz, onset, peaks)
        res[f"{name}/naive@maxima"] = r
    out["residual"] = res
    return out


if __name__ == "__main__":
    entries = [e for e in C.train_double_tips() if e["sample_source"] == "analytic"]
    with Pool(4) as pool:
        rows = pool.map(one, entries, chunksize=1)
    summary = {
        "n_scans": len(rows),
        "replay_bit_exact": sum(r["replay_bit_exact"] for r in rows),
        "observability_fields_match": sum(abs(r["max_abs_D"] - r["max_abs_D_manifest"]) < 1e-4
                                          and r["first_observable"] == r["first_observable_manifest"] for r in rows),
        "prop1_max_abs_err": max(r["prop1_max_abs_err_post"] for r in rows),
        "excess_within_bound": sum(r["second_apex_excess_max"] <= r["second_apex_excess_bound"] + TOL for r in rows),
    }
    for key in rows[0]["residual"]:
        summary[f"post_violations[{key}]"] = {
            "scans_with_any": sum(r["residual"][key]["viol"] > 0 for r in rows),
            "total_viol": sum(r["residual"][key]["viol"] for r in rows),
            "total_tested": sum(r["residual"][key]["tested"] for r in rows),
            "max_rho_nm": max(r["residual"][key]["max_rho_nm"] for r in rows)}
    C.dump(C.REPORTS / "stage9_math_check.json", {"tolerance_nm": TOL, "summary": summary, "scans": rows})
    import json
    print(json.dumps(summary, indent=1))
