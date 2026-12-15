"""EXP22 / R1b: knowledge decomposition of the oracle-to-bagD gap (T1 -> T1b -> T1c -> T1d -> bagD).

  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r1b_decomp.py [--workers 4] [--n-synthB-per-class 20] [--train-stride 1]

All tiers are model-based references with privileged knowledge (known surface), not theoretical limits.
T1c (unknown tip geometry, known surface): the alternative is a FIXED union family, the same for every scan and class (class-agnostic):
    cones with cap radius R in {4,8,16,32} nm (nominal half-angle 15 deg), plus double-tip hypotheses: second apex (R2=4 nm, nominal
    half-angle) at offsets (du,dv) in a 17x17 grid (step 5 nm, |.|<=40 nm, (0,0) excluded) with dz in {0.5,1,2} nm  -> 4 + 864 hypotheses.
    No debris hypotheses (debris scans are scored against the same family; they are detected, if at all, as another tip).
    Dilation by max(main, shifted second apex) = max of dilations, so a double-tip image is max(I_nominal, shift(I_R4,(dv,du)) - dz)
    (pixels whose shifted source lies outside the field of view get no second-apex contribution: small edge approximation).
    Statistic: per-hypothesis Gaussian LLR (line offset projected out, trace+retrace summed, true sigma), per-hypothesis Page CUSUM,
    S_t(y) = max_h S_h(y) (the tip is fixed over the scan, so the GLR max is taken over the charts). p = S/(S+10).
T1d: T1c with sigma estimated from the scan's own lines 0-102 (residual vs the known-surface nominal prediction after line-mean projection);
    llr scales with 1/sigma^2 and the CUSUM is positively homogeneous, so S_d = S_c * (sigma/sigma_hat)^2 exactly.
Calibration: matched healthy twins as in R1 (A1), computed on the evaluated subset.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
import r1_limits as R  # noqa: E402
from r1_limits import N, S0, TW, TipState, generate_surface, hold_tip_state, metrics, paths, to_p  # noqa: E402

RADII = (4.0, 8.0, 16.0, 32.0)
DZ = (0.5, 1.0, 2.0)
GRID_NM = np.arange(-40, 41, 5)
CACHE = R.CACHE.parent / "exp22b_cache"
OUT = R.OUT


def fast_parachute(h, drop, retrace):
    a = h[:, ::-1] if retrace else h
    T = np.ascontiguousarray(a.T)
    for x in range(1, T.shape[0]):
        np.maximum(T[x], T[x - 1] - drop, out=T[x])
    o = T.T
    return o[:, ::-1] if retrace else o


def shift_img(I, dv, du):
    """J[y,x] = I[y-dv, x-du]; -inf where the source is outside the field of view."""
    J = np.full_like(I, -np.inf)
    ys, ye = max(0, dv), N + min(0, dv)
    xs, xe = max(0, du), N + min(0, du)
    J[ys:ye, xs:xe] = I[ys - dv:ye - dv, xs - du:xe - du]
    return J


def sumsq_proj(r):
    return np.einsum("ij,ij->i", r, r) - r.sum(1) ** 2 / r.shape[1]


def job(args):
    e, tag = args
    f = CACHE / f"{tag}_{e['scan_id']}.npz"
    if f.exists():
        with np.load(f) as a:
            return e["scan_id"], a["S"], a["S_tw"], float(a["sig"]), float(a["sig_hat"]), float(a["sig_hat_tw"])
    pitch = float(e["pixel_size_nm"])
    m = R.model_parts(e, "actual")
    sigma = m["sigma"]
    seed = int(e["seed"])
    c, rate = TW.sample_confounders(seed), TW.sample_line_rate_hz(seed, pitch)
    drop = c.parachute_nm_per_px * (2.0 / rate)
    S = generate_surface(e["sample_category"], seed=int(e["surface_seed"]), shape=(N, N), pixel_size_nm=pitch)
    imgs = {R_: TW.dilate_rows(S, hold_tip_state(TipState(radius_nm=R_), N), pitch).astype(np.float64) for R_ in RADII}
    Ni = TW.dilate_rows(S, hold_tip_state(TipState(), N), pitch).astype(np.float64)
    I4 = imgs[4.0]
    k = int(round(5.0 / pitch))
    offs = [(dv * k, du * k) for dv in range(-8, 9) for du in range(-8, 9) if (dv, du) != (0, 0)]
    hyps = [("cone", R_) for R_ in RADII] + [("dbl", o, dz) for o in offs for dz in DZ]
    # per-channel base quantities
    base_s = [m["Ga"][r] + m["eta"][r] for r in (0, 1)]
    base_t = [m["Nf"][r] + m["eta_tw"][r] for r in (0, 1)]
    nterm_s = sum(sumsq_proj(base_s[r] - m["Nf"][r]) for r in (0, 1))  # |P(obs-N)|^2 scan
    nterm_t = sum(sumsq_proj(m["eta_tw"][r]) for r in (0, 1))  # twin
    sh = {o: shift_img(I4, *o) for o in offs}
    Smax, Smax_t = np.zeros(N), np.zeros(N)
    for h in hyps:
        img = imgs[h[1]] if h[0] == "cone" else np.maximum(Ni, sh[h[1]] - h[2])
        gs = gt = 0.0
        for r in (0, 1):
            A = fast_parachute(img, drop, r)
            gs = gs + sumsq_proj(base_s[r] - A)
            gt = gt + sumsq_proj(base_t[r] - A)
        l_s, l_t = (nterm_s - gs) / (2 * sigma ** 2), (nterm_t - gt) / (2 * sigma ** 2)
        for l, out in ((l_s, Smax), (l_t, Smax_t)):
            s = 0.0
            for y in range(N):
                s = max(0.0, s + l[y])
                if s > out[y]:
                    out[y] = s
    def sig_hat(res):
        ss = sum(sumsq_proj(res[r][:103]).sum() for r in (0, 1))
        return float(np.sqrt(ss / (2 * 103 * (N - 1))))
    sh_s, sh_t = sig_hat(m["eta"]), sig_hat(m["eta_tw"])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, S=Smax, S_tw=Smax_t, sig=sigma, sig_hat=sh_s, sig_hat_tw=sh_t)
    return e["scan_id"], Smax, Smax_t, sigma, sh_s, sh_t


def outcomes(ents, Sd, Std, scale_fn=None):
    Pd = {i: to_p(Sd[i], S0) for i in Sd}
    peaks = [float(to_p(Std[i], S0).max()) for i in Std]
    taus = dict(t5=metrics.calibrate_threshold(peaks, 0.05), strict=float(np.nextafter(max(peaks), np.inf)))
    res = {e["scan_id"]: {k: metrics.latency(metrics.predicted_onset(Pd[e["scan_id"]], t), e["onset_line"], N) for k, t in taus.items()}
           for e in ents}
    return res, taus


def r1_streams(tag, ents, variant):
    out, tw = {}, {}
    for e in ents:
        with np.load(R.CACHE / (f"{tag}_{e['scan_id']}.npz" if variant == "actual" else f"{variant}_{tag}_{e['scan_id']}.npz")) as a:
            out[e["scan_id"]], tw[e["scan_id"]] = R.cus(a["llr"]), R.cus(a["llr_tw"])
    return out, tw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-synthB-per-class", type=int, default=20)
    ap.add_argument("--train-stride", type=int, default=1)
    ap.add_argument("--time-one", action="store_true")
    a = ap.parse_args()
    synthB = json.loads((paths.DATA_PROCESSED / "synth" / "synthB" / "manifest_synthB.json").read_text())
    train = R.labels("train")
    sb = []
    for cls in (1, 2, 3, 4):
        sb += [e for e in synthB if e["degradation_class"] == cls][:a.n_synthB_per_class]
    tr = [e for e in train if e["degradation_class"] > 0 and e["sample_source"] == "analytic"][::a.train_stride]
    sets = {"synthB": sb, "train": tr}
    print({k: len(v) for k, v in sets.items()}, flush=True)
    if a.time_one:
        import time
        t = time.time(); job((sb[0], "synthB")); print("one scan s:", time.time() - t); return
    rows, summ = [], {}
    with ProcessPoolExecutor(a.workers) as pool:
        for tag, ents in sets.items():
            Sc, Sct, SH, SHt = {}, {}, {}, {}
            for sid, s, st, sig, sh, sht in pool.map(job, [(e, tag) for e in ents], chunksize=1):
                Sc[sid], Sct[sid], SH[sid], SHt[sid] = s, st, (sig, sh), (sig, sht)
            print("T1c streams", tag, flush=True)
            res = {}
            res["T1"], taus1 = outcomes(ents, *r1_streams(tag, ents, "actual"))
            res["T1b"], taus1b = outcomes(ents, *r1_streams(tag, ents, "peak"))
            res["T1c"], taus1c = outcomes(ents, Sc, Sct)
            Sd = {i: Sc[i] * (SH[i][0] / SH[i][1]) ** 2 for i in Sc}
            Sdt = {i: Sct[i] * (SHt[i][0] / SHt[i][1]) ** 2 for i in Sct}
            res["T1d"], taus1d = outcomes(ents, Sd, Sdt)
            sig_ratio = [float(SH[i][1] / SH[i][0]) for i in SH]
            # T2
            if tag == "synthB":
                es_all, P = R.t2_streams("synthB")
                cp = [float(P[e["scan_id"]].max()) for e in es_all if e["degradation_class"] == 0]
                t2tau = dict(t5=metrics.calibrate_threshold(cp, 0.05), strict=float(np.nextafter(max(cp), np.inf)))
                res["bagD"] = {e["scan_id"]: {k: metrics.latency(metrics.predicted_onset(P[e["scan_id"]], t), e["onset_line"], N)
                                              for k, t in t2tau.items()} for e in ents}
            else:
                _, P = R.t2_streams("train")
                df = R._rows(P, None).set_index("scan_id")
                res["bagD"] = {e["scan_id"]: {"t5": (float(df.latency[e["scan_id"]]), df.outcome[e["scan_id"]])} for e in ents}
            for e in ents:
                r = dict(set=tag, scan_id=e["scan_id"], cls=e["degradation_class"], class_name=R.CLASSES[e["degradation_class"]],
                         pitch=e["pixel_size_nm"], onset=e["onset_line"], observable=e["first_observable_line"] >= 0)
                for t, d in res.items():
                    for k, (lat, o) in d[e["scan_id"]].items():
                        r[f"{t}_{k}_lat"], r[f"{t}_{k}_out"] = lat, o
                rows.append(r)
            summ[tag] = dict(taus=dict(T1=taus1, T1b=taus1b, T1c=taus1c, T1d=taus1d), sigma_hat_over_sigma_median=float(np.median(sig_ratio)),
                             sigma_hat_over_sigma_range=[float(min(sig_ratio)), float(max(sig_ratio))], n=len(ents))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp22_r1b_per_scan.csv", index=False)
    for tag in sets:
        g = df[df.set == tag]
        S = {}
        for name, h in [("all", g)] + list(g.groupby("class_name")):
            S[name] = {}
            for t in ("T1", "T1b", "T1c", "T1d", "bagD"):
                for k in ("t5", "strict"):
                    if f"{t}_{k}_lat" not in h or h[f"{t}_{k}_lat"].isna().all():
                        continue
                    o = h[f"{t}_{k}_out"]
                    S[name][f"{t}_{k}"] = dict(mean=float(h[f"{t}_{k}_lat"].mean()), valid=int((o == "valid").sum()),
                                               premature=int((o == "premature").sum()), missed=int((o == "missed").sum()), n=int(len(h)))
            S[name]["decomposition_5pct"] = {
                "onset_knowledge(T1b-T1)": S[name]["T1b_t5"]["mean"] - S[name]["T1_t5"]["mean"],
                "tip_geometry(T1c-T1b)": S[name]["T1c_t5"]["mean"] - S[name]["T1b_t5"]["mean"],
                "noise(T1d-T1c)": S[name]["T1d_t5"]["mean"] - S[name]["T1c_t5"]["mean"],
                "remainder_surface_and_practical(bagD-T1d)": S[name]["bagD_t5"]["mean"] - S[name]["T1d_t5"]["mean"]}
        summ[tag]["tiers"] = S
    (OUT / "exp22_r1b_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    for tag in sets:
        print(tag, summ[tag]["taus"]["T1c"], summ[tag]["sigma_hat_over_sigma_median"])
        for n_, v in summ[tag]["tiers"].items():
            print(n_, {k: (round(x["mean"], 1), x["valid"], x["premature"], x["missed"]) for k, x in v.items() if k != "decomposition_5pct"})
            print("   ", {k: round(x, 1) for k, x in v["decomposition_5pct"].items()})


if __name__ == "__main__":
    main()
