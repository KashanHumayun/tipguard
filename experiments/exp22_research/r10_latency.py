"""R10 v2 integration, latency and radius endpoints (preregistration A8.2). Estimator frozen (A8.1, apex_R2).

  gen    : r10Train (60 new 1 nm/px bead surfaces x 5 classes, seed 2026121681)
  eval   : fit logistic on r10Train only; latency on synthB (+ obsTrain healthy, r10Dev descriptive); radius RMSE
           on r10Dev cls 1-2 (dev) and synthB beads-1nm cls 1-2 (confirmation); official-CV analytic beads-1nm
           cls 1-2 descriptive. Official val / synthC / hidden data are not read.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r10_latency.py gen
  EXTRACT_WORKERS=6 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py r10Train
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r2_cache.py r10Train
  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r10_latency.py eval
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, cusum_scores, line_labels, tip_bounds  # noqa: E402
from src.models.reconstruction import radius_from_bounds  # noqa: E402
from src.preprocessing import synth  # noqa: E402
from r10_r11_pilot import apex_R2  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
MASTER, TRAIN = 2026121681, "r10Train"
CLIP, K, H, N = 5.0, 1.0, 10.0, 1024
R0 = 2.0


def is_target(e):
    return e["sample_category"] == "beads" and float(e["pixel_size_nm"]) == 1.0


# ------------------------------------------------------------------------------------------------ data
def plan():
    rng = np.random.default_rng(np.random.SeedSequence(MASTER))
    out = []
    for i in range(60):
        s1, s2, s3 = (int(x) for x in rng.integers(0, 2 ** 63 - 1, 3, dtype=np.int64))
        for kind in synth.CLASSES:
            sid = f"scan_{TRAIN}_{i:03d}_{kind[:3]}"
            out.append(dict(scan_id=sid, file=sid + ".npz", split=TRAIN, kind=kind, category="beads", pitch=1.0,
                            surface_seed=s1, tip_seed=s2, seed=s3, surface=i))
    return out


def gen_one(p):
    d = synth.SYNTH_DIR / TRAIN
    if (d / f"{p['scan_id']}.npz").exists():
        return
    arrays, meta = synth.simulate_entry(p["category"], p["pitch"], p["kind"], surface_seed=p["surface_seed"],
                                        tip_seed=p["tip_seed"], seed=p["seed"])
    meta.update(scan_id=p["scan_id"], file=p["file"], split=TRAIN, surface=p["surface"])
    synth.save(d, p["scan_id"], {k: arrays[k] for k in ("height_trace", "height_retrace")})
    (d / f"{p['scan_id']}.json").write_text(json.dumps(meta))


def gen():
    from src.preprocessing.decode_cache import labels
    p = plan()
    used = {int(e[k]) for e in labels("train") + labels("val") for k in ("seed", "surface_seed", "tip_seed")}
    for d in synth.SYNTH_DIR.iterdir():
        if d.is_dir() and d.name != TRAIN:
            for j in d.glob("*.json"):
                m = json.loads(j.read_text())
                for m in (m if isinstance(m, list) else [m]):
                    used |= {int(m[k]) for k in ("seed", "surface_seed", "tip_seed") if isinstance(m.get(k), int)}
    assert not any(q[k] in used for q in p for k in ("seed", "surface_seed", "tip_seed")), "seed collision"
    (synth.SYNTH_DIR / TRAIN).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(gen_one, p))
    print("generated", len(p), flush=True)


# ------------------------------------------------------------------------------------------------ features
def trace_of(set_name, e):
    if set_name == "train":
        from src.preprocessing.decode_cache import load_scan
        s = load_scan("train", e["scan_id"])
        return np.asarray(s[0]), np.asarray(s[1])
    with np.load(DP / "synth" / set_name / f"{e['scan_id']}.npz") as a:
        return a["height_trace"], a["height_retrace"]


def r10_feats(job):
    set_name, e = job
    t, _ = trace_of(set_name, e)
    return e["scan_id"], apex_R2(t, float(e["pixel_size_nm"]))[0]


def entries(name):
    return json.loads((DP / "exp09" / "feats" / name / "_entries.json").read_text())


def llr(name):
    with np.load(DP / "exp22" / f"llr_{name}.npz") as a:
        return {k: a[k].astype(np.float64) for k in a.files}


def feats_for(set_name, es):
    with ProcessPoolExecutor(6) as pool:
        return dict(pool.map(r10_feats, [(set_name, e) for e in es if is_target(e)]))


# ------------------------------------------------------------------------------------------------ scoring
def P_of(es, L, F, model):
    """bagD p and R10 p per scan; R10 changes only target (beads, 1 nm/px) scans."""
    Pb, Pr = {}, {}
    for e in es:
        x = L[e["scan_id"]]
        Sb = cusum_scores(x, K, CLIP); Pb[e["scan_id"]] = Sb / (Sb + H)
        if is_target(e):
            base, full = model
            X = np.column_stack([np.clip(x, -CLIP, CLIP), F[e["scan_id"]]])
            x2 = x + (full.decision_function(X) - base.decision_function(X[:, :1]))
            S2 = cusum_scores(x2, K, CLIP); Pr[e["scan_id"]] = S2 / (S2 + H)
        else:
            Pr[e["scan_id"]] = Pb[e["scan_id"]]
    return Pb, Pr


def tau_of(es, P, strict=False):
    peaks = sorted((float(P[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0), reverse=True)
    return float(np.nextafter(peaks[0], np.inf)) if strict else metrics.calibrate_threshold(peaks, 0.05)


def outcomes(es, P, tau):
    out = {}
    for e in es:
        if e["degradation_class"] > 0:
            l, o = metrics.latency(metrics.predicted_onset(P[e["scan_id"]], tau), e["onset_line"], N)
            out[e["scan_id"]] = (float(l), o)
        else:
            out[e["scan_id"]] = (None, "FA" if P[e["scan_id"]].max() >= tau else "ok")
    return out


def summary(es, R, sel):
    ids = [e["scan_id"] for e in es if sel(e)]
    deg = [i for i in ids if R[i][0] is not None]
    cl = [i for i in ids if R[i][0] is None]
    lat = [R[i][0] for i in deg]
    return dict(n_deg=len(deg), mean=round(float(np.mean(lat)), 2) if lat else None,
                valid=sum(R[i][1] == "valid" for i in deg), premature=sum(R[i][1] == "premature" for i in deg),
                missed=sum(R[i][1] == "missed" for i in deg), n_clean=len(cl), clean_fa=sum(R[i][1] == "FA" for i in cl))


def paired(es, Ra, Rb, sel, seed=2026121682):
    ids = [e["scan_id"] for e in es if sel(e) and e["degradation_class"] > 0]
    d = np.array([Rb[i][0] - Ra[i][0] for i in ids])
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return dict(n=len(d), delta=round(float(d.mean()), 2),
                ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])


def evaluate():
    res = {}
    # ---- fit (r10Train only)
    et, Lt = entries(TRAIN), llr(TRAIN)
    Ft = feats_for(TRAIN, et)
    X, y = [], []
    for e in et:
        lab = line_labels(e)
        if e["degradation_class"] == 0:
            lab = np.where(np.arange(N) >= REF_END, 0, -1)
        k = lab >= 0
        X.append(np.column_stack([np.clip(Lt[e["scan_id"]], -CLIP, CLIP), Ft[e["scan_id"]]])[k]); y.append(lab[k])
    X, y = np.vstack(X), np.concatenate(y)
    base = LogisticRegression(max_iter=3000).fit(X[:, :1], y)
    full = LogisticRegression(max_iter=3000).fit(X, y)
    res["fit"] = dict(n_lines=int(len(y)), base_coef=base.coef_.round(4).tolist(), full_coef=full.coef_.round(4).tolist(),
                      full_intercept=float(full.intercept_[0]), base_intercept=float(base.intercept_[0]))
    print("fit", res["fit"], flush=True)
    model = (base, full)

    # ---- synthB development (official global calibration on all clean peaks of the set)
    eb, Lb = entries("synthB"), llr("synthB")
    Fb = feats_for("synthB", eb)
    Pb, Pr = P_of(eb, Lb, Fb, model)
    tb, tr = tau_of(eb, Pb), tau_of(eb, Pr)
    sb, sr = tau_of(eb, Pb, True), tau_of(eb, Pr, True)
    Rb, Rr = outcomes(eb, Pb, tb), outcomes(eb, Pr, tr)
    Rbs, Rrs = outcomes(eb, Pb, sb), outcomes(eb, Pr, sr)
    groups = {"all": lambda e: True, "beads_1nm": is_target, "other": lambda e: not is_target(e)}
    res["synthB"] = dict(tau=dict(bagD=tb, R10=tr), strict_tau=dict(bagD=sb, R10=sr))
    for g, f in groups.items():
        res["synthB"][g] = dict(bagD=summary(eb, Rb, f), R10=summary(eb, Rr, f), paired=paired(eb, Rb, Rr, f),
                                strict_bagD=summary(eb, Rbs, f), strict_R10=summary(eb, Rrs, f))
        print("synthB", g, res["synthB"][g], flush=True)

    # ---- obsTrain healthy alarms at the synthB tau
    eo, Lo = entries("obsTrain"), llr("obsTrain")
    Fo = feats_for("obsTrain", eo)
    Pob, Por = P_of(eo, Lo, Fo, model)
    hb = {}; hr = {}
    for e in eo:
        if e["degradation_class"] == 0:
            sc = e.get("scenario", "?")
            hb[sc] = hb.get(sc, 0) + int(Pob[e["scan_id"]].max() >= tb)
            hr[sc] = hr.get(sc, 0) + int(Por[e["scan_id"]].max() >= tr)
    res["obsTrain_healthy"] = dict(bagD=hb, R10=hr, total_bagD=sum(hb.values()), total_R10=sum(hr.values()))
    print("obsTrain healthy", res["obsTrain_healthy"], flush=True)

    # ---- r10Dev (descriptive; tau from its own clean scans)
    ed, Ld = entries("r10Dev"), llr("r10Dev")
    Fd = feats_for("r10Dev", ed)
    Pdb, Pdr = P_of(ed, Ld, Fd, model)
    Rdb, Rdr = outcomes(ed, Pdb, tau_of(ed, Pdb)), outcomes(ed, Pdr, tau_of(ed, Pdr))
    res["r10Dev"] = dict(bagD=summary(ed, Rdb, is_target), R10=summary(ed, Rdr, is_target), paired=paired(ed, Rdb, Rdr, is_target))
    print("r10Dev", res["r10Dev"], flush=True)

    # ---- finalist rule (A8.2)
    s = res["synthB"]
    fin = dict(beads_improve_30=s["beads_1nm"]["paired"]["delta"] <= -30 and s["beads_1nm"]["paired"]["ci"][1] < 0,
               other_not_worse_2=s["other"]["paired"]["delta"] <= 2,
               strict_not_worse=s["all"]["strict_R10"]["mean"] <= s["all"]["strict_bagD"]["mean"],
               healthy_ok=res["obsTrain_healthy"]["total_R10"] <= res["obsTrain_healthy"]["total_bagD"] + 3)
    fin["finalist"] = all(fin.values())
    res["finalist_rule"] = fin
    print("finalist rule", fin, flush=True)

    # ---- radius endpoint (independent of detection verdict)
    bundle = pickle.loads((DP / "final" / "tipguard_full.pkl").read_bytes())
    rm = bundle["radius_model"]
    res["radius"] = {}
    for name, es_, truth_fn in (("r10Dev", [e for e in ed if e["degradation_class"] in (1, 2)], "regen"),
                                ("synthB_beads_1nm", [e for e in eb if is_target(e) and e["degradation_class"] in (1, 2)], "npz")):
        a, b = radius_eval(name if name == "r10Dev" else "synthB", es_, rm, truth_fn)
        d = np.array(b) - np.array(a)
        rng = np.random.default_rng(2026121683)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        ci = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
        red = 1 - np.mean(b) / np.mean(a)
        res["radius"][name] = dict(n=len(a), rmse_E5=round(float(np.mean(a)), 3), rmse_R10=round(float(np.mean(b)), 3),
                                   reduction=round(float(red), 3), delta_ci=ci, go=bool(red >= 0.20 and ci[1] < 0))
        print("radius", name, res["radius"][name], flush=True)
    (paths.RESULTS / "metrics" / "exp22_r10_latency.json").write_text(json.dumps(res, indent=1, default=float))


def radius_job(job):
    set_name, e, truth_fn, rm = job
    t, r = trace_of(set_name, e)
    p = float(e["pixel_size_nm"])
    cert, flank = tip_bounds(t, r, p)
    e5 = radius_from_bounds(cert, flank, p, rm)
    F = apex_R2(t, p)[0]
    r10 = np.where(F[:, 1] > 0, e5, R0 + np.maximum(0.0, F[:, 0]))
    if truth_fn == "regen":
        arrays, _ = synth.simulate_entry("beads", 1.0, synth.CLASSES[e["degradation_class"]], surface_seed=e["surface_seed"],
                                         tip_seed=e["tip_seed"], seed=e["seed"])
        truth = np.asarray(arrays["tip_radius_per_line"], float)
    else:
        with np.load(DP / "synth" / set_name / f"{e['scan_id']}.npz") as a:
            truth = a["tip_radius_per_line"].astype(float)
    on = e["onset_line"]
    return metrics.radius_rmse(e5, truth, on), metrics.radius_rmse(r10, truth, on)


def radius_eval(set_name, es, rm, truth_fn):
    with ProcessPoolExecutor(6) as pool:
        out = list(pool.map(radius_job, [(set_name, e, truth_fn, rm) for e in es]))
    return [o[0] for o in out], [o[1] for o in out]


if __name__ == "__main__":
    {"gen": gen, "eval": evaluate}[sys.argv[1]]()
