"""EXP22 / R1: physical detection limits (T0 oracle floor, T1 known-model sequential detector, T2 = bagD).

  cd <worktree> && OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r1_limits.py [--workers 3] [--whiteness-only]

Observation model of T1 (reproduced from the official twin, simulator/twin.py:simulate_scan):
    obs_c(y,x) = parachute_c(ideal_y)(x) + background_c(y,x) + offset_c(y) + sigma_s * eps_c(y,x)     c in {trace, retrace}
  deterministic given the confounders: ideal (surface, tip schedule), parachute, drift/tilt/bow background;
  random: offset_c(y) (1/f "line noise", one value per line and channel, constant along x) and sensor noise (iid N(0, sigma_s^2)).
  The oracle knows the true surface, actual tip schedule, nominal tip, confounders, line rate and sigma_s, but not the onset
  and not the noise realisation. The per-line offset is a free nuisance (flat prior), projected out with P = I - 11^T/nx.
  Per line and channel: llr = (|P(obs - N)|^2 - |P(obs - G)|^2) / (2 sigma_s^2), G/N = noise-free observation under the actual /
  held nominal tip. Trace and retrace noise are independent -> summed. CUSUM S_y = max(0, S_{y-1} + llr_y) from line 0 (no k, no clip),
  p = S/(S+10) (same monotone map as bagD) so official predicted_onset/latency/calibrate_threshold apply unchanged.
  Calibration (amendment A1): matched healthy twin per degraded scan (same surface/confounders/rate, nominal tip held, independent
  noise stream PCG64([seed, 55])), same G/N hypotheses; tau(5%) = official calibrate_threshold(twin peaks, .05), tau(strict) = nextafter(max).

CAVEAT (important): with G = the actual schedule, G == N exactly before the onset, so llr == 0 there and T1 cannot alarm
prematurely; the schedule implicitly reveals the onset. Hence T1 ("actual") is an onset-informed oracle. Supplementary T1b is the
onset-agnostic variant: the alternative G is the tip state at the line of largest |ideal_deg - ideal_nominal|, held for the whole scan
(observations are still generated from the true schedule). Everything else (calibration, scoring) is identical.
"""
import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
from src import paths  # noqa: E402

paths.use_official_code()
import obs_eval as O  # noqa: E402
from evaluation import metrics  # noqa: E402
from simulator import twin as TW  # noqa: E402
from simulator.surfaces import generate_surface  # noqa: E402
from simulator.tips import CLASSES, TipState, hold_tip_state, sample_tip_schedule  # noqa: E402
from src.evaluation.cv_eval import _rows  # noqa: E402
from src.models.learned_detector import cusum_scores, llr_from_proba, to_p  # noqa: E402
from src.preprocessing.decode_cache import labels  # noqa: E402
from src.preprocessing.synth import reproduce_manifest_entry  # noqa: E402

N = 1024
S0 = 10.0
OUT = paths.RESULTS / "metrics"
CACHE = Path("/private/tmp/claude-501/s/039151782758/scratchpad/exp22_cache")


def _proj(a):
    return a - a.mean(axis=1, keepdims=True)


def model_parts(e, variant="actual"):
    """Deterministic pieces + the actual noise realisation eta (obs - bg - parachute(ideal)), and a twin's eta'."""
    pitch, seed = float(e["pixel_size_nm"]), int(e["seed"])
    S = generate_surface(e["sample_category"], seed=int(e["surface_seed"]), shape=(N, N), pixel_size_nm=pitch)
    sched, _ = sample_tip_schedule(CLASSES[e["degradation_class"]], seed=int(e["tip_seed"]), pixel_size_nm=pitch, n_lines=N)
    c, rate = TW.sample_confounders(seed), TW.sample_line_rate_hz(seed, pitch)
    nom = hold_tip_state(TipState(), N)
    drop = c.parachute_nm_per_px * (2.0 / rate)
    Gi = TW.dilate_rows(S, sched, pitch).astype(np.float64) + np.array([s.z_offset_nm for s in sched])[:, None]
    Ni = TW.dilate_rows(S, nom, pitch).astype(np.float64) + np.array([s.z_offset_nm for s in nom])[:, None]
    Ga = [TW._parachute(Gi, drop, r) for r in (0, 1)]  # actual noise-free observation (always the true schedule)
    if variant == "peak":  # onset-agnostic alternative: tip state of the line with the largest |ideal_deg - ideal_nominal|, held for all lines
        ystar = int(np.argmax(np.abs(Gi - Ni).max(axis=1)))
        Gi = TW.dilate_rows(S, hold_tip_state(sched[ystar], N), pitch).astype(np.float64) + sched[ystar].z_offset_nm
    Gf = [TW._parachute(Gi, drop, r) for r in (0, 1)]
    Nf = [TW._parachute(Ni, drop, r) for r in (0, 1)]
    bg = [TW._background(c, N, N, r) for r in (0, 1)]

    def noise(key):
        rng = np.random.Generator(np.random.PCG64(key))
        off = TW._pink(rng, 2 * N, c.line_noise_nm).reshape(N, 2)
        return [off[:, r, None] + c.sensor_noise_nm * rng.standard_normal((N, N)) for r in (0, 1)]

    return dict(Gf=Gf, Ga=Ga, Nf=Nf, bg=bg, eta=noise([seed, 5]), eta_tw=noise([seed, 55]), sigma=c.sensor_noise_nm)


def llr_lines(res_N, res_G, sigma):
    """res_* = obs minus noise-free prediction, per channel. Returns per-line summed LLR."""
    out = 0.0
    for rn, rg in zip(res_N, res_G):
        out = out + ((_proj(rn) ** 2).sum(1) - (_proj(rg) ** 2).sum(1)) / (2 * sigma ** 2)
    return out


def job(args):
    e, tag, variant = args
    f = CACHE / (f"{tag}_{e['scan_id']}.npz" if variant == "actual" else f"{variant}_{tag}_{e['scan_id']}.npz")
    if f.exists():
        with np.load(f) as a:
            return e["scan_id"], a["llr"], a["llr_tw"]
    m = model_parts(e, variant)
    # hypotheses: G = m["Gf"] (alternative; the actual schedule for "actual", the peak-damage tip held for "peak"), N = m["Nf"]
    # degraded scan: obs = Ga + eta ; healthy twin: obs = N + eta'
    llr = llr_lines([(a_ - n_) + h for a_, n_, h in zip(m["Ga"], m["Nf"], m["eta"])],
                    [(a_ - g_) + h for a_, g_, h in zip(m["Ga"], m["Gf"], m["eta"])], m["sigma"])
    llr_tw = llr_lines(m["eta_tw"], [(n_ - g_) + h for n_, g_, h in zip(m["Nf"], m["Gf"], m["eta_tw"])], m["sigma"])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, llr=llr, llr_tw=llr_tw)
    return e["scan_id"], llr, llr_tw


def whiteness(entries, tag):
    """Residual (dataset obs - bg - noise-free G) after P: std vs sigma*sqrt(1-1/nx), lag-1 correlation along x and along y."""
    rows = []
    for e in entries:
        arrays, _ = (reproduce_manifest_entry(e, with_truth=False))
        m = model_parts(e)
        for r, name in enumerate(("height_trace", "height_retrace")):
            res = _proj(arrays[name].astype(np.float64) - m["bg"][r] - m["Gf"][r])
            exp = m["sigma"] * np.sqrt(1 - 1 / N)
            cx = float((res[:, 1:] * res[:, :-1]).mean() / res.var())
            cy = float((res[1:] * res[:-1]).mean() / res.var())
            mine = _proj(m["eta"][r])
            rows.append(dict(set=tag, scan_id=e["scan_id"], ch=name, sigma=m["sigma"], resid_std=float(res.std()), expected_std=float(exp),
                             ratio=float(res.std() / exp), lag1_x=cx, lag1_y=cy, max_abs_diff_vs_replica=float(np.abs(res - mine).max()),
                             ks_p=float(__import__("scipy.stats", fromlist=["x"]).kstest(res.ravel()[::97] / exp, "norm").pvalue)))
    return rows


def cus(llr):
    s, out = 0.0, np.empty(llr.size)
    for y, v in enumerate(llr):
        s = max(0.0, s + float(v)); out[y] = s
    return out


def t1_outcomes(ents, L, LT):
    ids = [e["scan_id"] for e in ents]
    Pd = {i: to_p(cus(L[i]), S0) for i in ids}
    peaks = [float(to_p(cus(LT[i]), S0).max()) for i in ids]
    taus = dict(t5=metrics.calibrate_threshold(peaks, 0.05), strict=float(np.nextafter(max(peaks), np.inf)))
    res = {}
    for e in ents:
        r = {}
        for k, t in taus.items():
            lat, o = metrics.latency(metrics.predicted_onset(Pd[e["scan_id"]], t), e["onset_line"], N)
            r[k] = (lat, o)
        res[e["scan_id"]] = r
    return res, taus, peaks


def t2_streams(set_name):
    b = pickle.loads((paths.DATA_PROCESSED / "final" / "tipguard_bagD.pkl").read_bytes())
    es, X = O.load(set_name)
    L = {s: np.mean([llr_from_proba(m.predict_proba(x)[:, 1], p) for m, p in b["members"]], axis=0) for s, x in X.items()}
    return es, {s: to_p(cusum_scores(v, b["k"], b["clip"]), b["s0"]) for s, v in L.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--whiteness-only", action="store_true")
    a = ap.parse_args()
    synthB = json.loads((paths.DATA_PROCESSED / "synth" / "synthB" / "manifest_synthB.json").read_text())
    assert len(synthB) == 500
    train = labels("train")
    sets = {"synthB": [e for e in synthB if e["degradation_class"] > 0],
            "train": [e for e in train if e["degradation_class"] > 0 and e["sample_source"] == "analytic"]}
    print({k: len(v) for k, v in sets.items()}, flush=True)

    # --- whiteness / replica check
    wl = []
    for tag, pick in (("synthB", [sets["synthB"][0], sets["synthB"][150], sets["synthB"][399]]),
                      ("train", [sets["train"][0], sets["train"][50], sets["train"][100]])):
        wl += whiteness(pick, tag)
    wdf = pd.DataFrame(wl)
    print(wdf.to_string(), flush=True)
    wdf.to_csv(OUT / "exp22_r1_whiteness.csv", index=False)
    if a.whiteness_only:
        return

    # --- T1 streams
    T1 = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for variant in ("actual", "peak"):
            for tag, ents in sets.items():
                L, LT = {}, {}
                for sid, l, lt in pool.map(job, [(e, tag, variant) for e in ents], chunksize=1):
                    L[sid], LT[sid] = l, lt
                T1[(variant, tag)] = (L, LT)
                print("T1 streams done", variant, tag, flush=True)

    rows, summ, extra = [], {}, {}
    for tag, ents in sets.items():
        res, taus, peaks = t1_outcomes(ents, *T1[("actual", tag)])
        resb, tausb, peaksb = t1_outcomes(ents, *T1[("peak", tag)])
        # --- T2
        if tag == "synthB":
            es_all, P = t2_streams("synthB")
            cp = [float(P[e["scan_id"]].max()) for e in es_all if e["degradation_class"] == 0]
            t2tau = dict(t5=metrics.calibrate_threshold(cp, 0.05), strict=float(np.nextafter(max(cp), np.inf)))
            t2 = {e["scan_id"]: {k: metrics.latency(metrics.predicted_onset(P[e["scan_id"]], t), e["onset_line"], N) for k, t in t2tau.items()}
                  for e in ents}
        else:
            es_all, P = t2_streams("train")
            df = _rows(P, None)
            d = df[df.cls > 0]
            assert abs(d.latency.mean() - 162.0) < 0.05 and (d.outcome == "valid").sum() == 90 and (d.outcome == "premature").sum() == 13 \
                and (d.outcome == "missed").sum() == 17, (d.latency.mean(), d.outcome.value_counts())
            dd = d.set_index("scan_id")
            t2 = {e["scan_id"]: {"t5": (float(dd.latency[e["scan_id"]]), dd.outcome[e["scan_id"]])} for e in ents}
            t2tau = dict(t5="per-fold leaderboard tau")
        for e in ents:
            sid, fo, on = e["scan_id"], e["first_observable_line"], e["onset_line"]
            obs = fo is not None and fo >= 0
            r = dict(set=tag, scan_id=sid, cls=e["degradation_class"], class_name=CLASSES[e["degradation_class"]], pitch=e["pixel_size_nm"],
                     category=e["sample_category"], onset=on, first_observable=fo, observable=obs, max_abs_D_nm=e["max_abs_D_nm"],
                     T0_delay=(fo - on) if obs else None,
                     T1_5_out=res[sid]["t5"][1], T1_5_lat=res[sid]["t5"][0], T1_strict_out=res[sid]["strict"][1], T1_strict_lat=res[sid]["strict"][0],
                     T1b_5_out=resb[sid]["t5"][1], T1b_5_lat=resb[sid]["t5"][0], T1b_strict_out=resb[sid]["strict"][1], T1b_strict_lat=resb[sid]["strict"][0],
                     T2_5_out=t2[sid]["t5"][1], T2_5_lat=t2[sid]["t5"][0])
            if "strict" in t2[sid]:
                r.update(T2_strict_out=t2[sid]["strict"][1], T2_strict_lat=t2[sid]["strict"][0])
            rows.append(r)
        extra[tag + "_T1b"] = dict(tau_T1b_5=tausb["t5"], tau_T1b_strict=tausb["strict"], twin_peak_p_quantiles=[float(x) for x in np.quantile(peaksb, [0, .5, .9, .95, 1])])
        extra[tag] = dict(tau_T1_5=taus["t5"], tau_T1_strict=taus["strict"], tau_T2=t2tau, n_twins=len(peaks),
                          twin_peak_p_quantiles=[float(x) for x in np.quantile(peaks, [0, .5, .9, .95, 1])])
    df = pd.DataFrame(rows)

    # official train non-analytic degraded: N/A rows
    na = [dict(set="train", scan_id=e["scan_id"], cls=e["degradation_class"], class_name=CLASSES[e["degradation_class"]], pitch=e["pixel_size_nm"],
               category=e["sample_category"], onset=e["onset_line"], first_observable=e["first_observable_line"],
               observable=e["first_observable_line"] is not None and e["first_observable_line"] >= 0, max_abs_D_nm=e["max_abs_D_nm"],
               T1_5_out="N/A", T1_strict_out="N/A", T1b_5_out="N/A", T1b_strict_out="N/A") for e in train if e["degradation_class"] > 0 and e["sample_source"] != "analytic"]
    pd.concat([df, pd.DataFrame(na)], ignore_index=True).to_csv(OUT / "exp22_r1_per_scan.csv", index=False)

    # --- summaries
    def tier(g, col_out, col_lat, only_valid_obs=False):
        return dict(mean=float(g[col_lat].mean()), valid=int((g[col_out] == "valid").sum()), premature=int((g[col_out] == "premature").sum()),
                    missed=int((g[col_out] == "missed").sum()), n=int(len(g)),
                    valid_observable=int(((g[col_out] == "valid") & g.observable).sum()), n_observable=int(g.observable.sum()))

    S = {"taus": extra, "whiteness_check": wl}
    for tag in sets:
        g = df[df.set == tag]
        gg = {}
        for name, h in [("all", g)] + [(c, x) for c, x in g.groupby("class_name")]:
            t0 = h[h.observable]
            gg[name] = dict(n=int(len(h)), n_observable=int(len(t0)), T0_mean_delay_observable=float(t0.T0_delay.mean()) if len(t0) else None,
                            T0_mean_delay_all_unobs_as_missed=float(np.where(h.observable, h.T0_delay.fillna(0), N - h.onset).mean()),
                            T1_5=tier(h, "T1_5_out", "T1_5_lat"), T1_strict=tier(h, "T1_strict_out", "T1_strict_lat"),
                            T1b_5=tier(h, "T1b_5_out", "T1b_5_lat"), T1b_strict=tier(h, "T1b_strict_out", "T1b_strict_lat"), T2_5=tier(h, "T2_5_out", "T2_5_lat"))
            if "T2_strict_lat" in h:
                gg[name]["T2_strict"] = tier(h, "T2_strict_out", "T2_strict_lat")
        S[tag] = gg

        for pre in ("T1", "T1b"):
            n = len(g)
            part = {"i_double_missed_by_T2": [], "ii_other_missed_by_T2": [], "iii_delayed_valid": [], "iv_T2_premature": [], "other": []}
            for _, r in g.iterrows():
                o1, l1 = r[pre + "_5_out"], r[pre + "_5_lat"]
                d = r.T2_5_lat - l1
                if r.T2_5_out == "missed":
                    part["i_double_missed_by_T2" if r.cls == 3 else "ii_other_missed_by_T2"].append((o1, d))
                elif r.T2_5_out == "premature":
                    part["iv_T2_premature"].append((o1, d))
                elif o1 == "valid" and d > 0:
                    part["iii_delayed_valid"].append((o1, d))
                else:
                    part["other"].append((o1, d))
            H = {}
            for k, v in part.items():
                ds = [d for _, d in v]
                H[k] = dict(n=len(v), T1_valid=int(sum(o == "valid" for o, _ in v)), T1_triggers_premature=int(sum(o == "premature" for o, _ in v)),
                            mean_T2_minus_T1_in_group=float(np.mean(ds)) if ds else None, contribution_to_set_mean=float(np.sum(ds) / n))
            H["total_T2_minus_T1_mean"] = float((g.T2_5_lat - g[pre + "_5_lat"]).mean())
            S[tag]["headroom_T2_minus_%s_at_5pct" % pre] = H
            ob = g[g.observable]
            S[tag]["sanity_observable_valid_" + pre] = dict(T1_5=int((ob[pre + "_5_out"] == "valid").sum()), T2_5=int((ob.T2_5_out == "valid").sum()),
                                                            n_observable=int(len(ob)),
                                                            T2_valid_only=int(((ob[pre + "_5_out"] != "valid") & (ob.T2_5_out == "valid")).sum()))

    # R4 stopping-rule check (official train)
    tr = df[df.set == "train"]
    train_all = [e for e in train if e["degradation_class"] == 3]
    cand = tr[(tr.cls == 3) & tr.observable & (tr.T2_5_out == "missed")]
    allmiss = _rows(t2_streams("train")[1], None)
    allmiss = allmiss[(allmiss.cls == 3) & (allmiss.outcome == "missed") & (allmiss.first_obs >= 0)]
    r4 = dict(n_observable_double_missed_by_bagD_official_train=int(len(allmiss)),
              n_of_those_non_analytic_NA=int(len(allmiss) - len(cand)),
              scans=[dict(scan_id=r.scan_id, onset=r.onset, T1_5=(r.T1_5_out, r.T1_5_lat), T1_strict=(r.T1_strict_out, r.T1_strict_lat),
                          max_abs_D_nm=r.max_abs_D_nm) for r in cand.itertuples()],
              T1b_5_valid_delay_lt_300=int(((cand.T1b_5_out == "valid") & (cand.T1b_5_lat < 300)).sum()),
              T1b_strict_valid_delay_lt_300=int(((cand.T1b_strict_out == "valid") & (cand.T1b_strict_lat < 300)).sum()),
              T1b_per_scan=[(r.scan_id, r.T1b_5_out, r.T1b_5_lat) for r in cand.itertuples()],
              T1_5_valid_delay_lt_300=int(((cand.T1_5_out == "valid") & (cand.T1_5_lat < 300)).sum()),
              T1_strict_valid_delay_lt_300=int(((cand.T1_strict_out == "valid") & (cand.T1_strict_lat < 300)).sum()),
              rule="open R4 iff T1 valid with delay<300 on >=6 of the 10 observable bagD-missed double tips")
    S["R4_check"] = r4
    (OUT / "exp22_r1_summary.json").write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps({k: v for k, v in S.items() if k != "whiteness_check"}, indent=1, default=float)[:12000])


if __name__ == "__main__":
    main()
