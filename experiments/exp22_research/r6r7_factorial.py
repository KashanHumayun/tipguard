"""R6 x R7 factorial single-model pilot (preregistration A8).

Cells (one HGB each, bagD member hyperparameters, training scans matched in number so line budgets match):
  ref   : existing 41 features, existing data (bagD member-0 recipe: 2180 synthTrain(2) perm seed 0 + synthHard + obsTrain)
  r6    : 41 + R6 features,     existing data
  r7    : 41 features,          existing data with 160 scans swapped for dnaTrain (R7 level E, new surfaces)
  r6r7  : 41 + R6 features,     as r7
Each cell: CUSUM k = 1, h = 10, tau = 5 % of the evaluated set's own clean peaks. Scored on dnaDev (80) and synthB.
Gate (A8): r6r7 improves dnaDev mean >= 20 vs ref AND >= 10 vs the better single cell; synthB not worse than ref by > 5.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r6r7_factorial.py gen
  EXTRACT_WORKERS=6 PYTHONPATH=. .venv/bin/python experiments/exp09_learned/extract.py dnaTrain dnaDev
  OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r6r7_factorial.py eval
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
sys.path.insert(0, str(ROOT / "experiments" / "exp10_scale"))
from src import paths  # noqa: E402
from src.models.learned_detector import cusum_scores, line_labels, llr_from_proba  # noqa: E402
from src.preprocessing import synth  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
MASTER_DATA, MASTER_SUB = 2026121691, 2026121690
N_TRAIN_SURF, N_DEV_SURF = 40, 20          # x 4 tip states = 160 / 80 scans
K, CLIP, H, N = 1.0, 5.0, 10.0, 1024


# ------------------------------------------------------------------------------------------------ data
def _job(args):
    import r7_gap as G
    set_name, p = args
    S_all, pa = G.surfaces_for(p["surface"], p["surface_seed"], G.P)
    d = synth.SYNTH_DIR / set_name
    for t in p["tips"]:
        sid = f"scan_{set_name}_{p['surface']:03d}_{t['cls']}"
        if (d / f"{sid}.npz").exists():
            continue
        sc, m = G.scan_one(S_all["E"], p["pitch"], t["cls"], t["tip_seed"], t["seed"])
        m.update(scan_id=sid, file=f"{sid}.npz", split=set_name, level="E", surface=p["surface"], seed=t["seed"],
                 tip_seed=t["tip_seed"], surface_seed=p["surface_seed"], pixel_size_nm=p["pitch"], fov_nm=[N * p["pitch"]] * 2,
                 sample_source="r7", sample_category="r7_E", nominal_R0_nm=2.0, nominal_alpha_deg=15.0, surface_params=pa)
        synth.save(d, sid, {"height_trace": sc["height_trace"], "height_retrace": sc["height_retrace"]})
        (d / f"{sid}.json").write_text(json.dumps(m))


def gen():
    import r7_gap as G
    n = N_TRAIN_SURF + N_DEV_SURF
    seeds = np.random.SeedSequence(MASTER_DATA).generate_state(n * (1 + 2 * len(G.TIP_CLASSES)), dtype=np.uint64)
    seeds = [int(s) & (2 ** 63 - 1) for s in seeds]
    old = {int(s) & (2 ** 63 - 1) for s in np.random.SeedSequence(G.MASTER).generate_state(40 * 9, dtype=np.uint64)}
    assert not (set(seeds) & old), "seed collision with R7 diagnosis set"
    jobs = []
    for i in range(n):
        b = seeds[i * 9:(i + 1) * 9]
        set_name = "dnaTrain" if i < N_TRAIN_SURF else "dnaDev"
        p = dict(surface=1000 + i, surface_seed=b[0], pitch=1.0 if i % 4 < 2 else 5.0,
                 tips=[dict(cls=c, tip_seed=b[1 + 2 * j], seed=b[2 + 2 * j]) for j, c in enumerate(G.TIP_CLASSES)])
        jobs.append((set_name, p))
    for s in ("dnaTrain", "dnaDev"):
        (synth.SYNTH_DIR / s).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(_job, jobs))
    print(f"generated dnaTrain/dnaDev in {time.perf_counter() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ features
def load(name):
    import train_eval as t10
    return t10.load_set(name)


def add_r6(scans, data):
    """scans: list of (set_name, entry). Appends the 6 causal R6 columns (cached by r6_pilot.one)."""
    import r6_pilot as R6
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(R6.one, scans))
    return {e["scan_id"]: (np.hstack([data[e["scan_id"]][0], np.load(DP / "exp22" / "r6" / sn / f"{e['scan_id']}.npy").astype(np.float64)]),
                           data[e["scan_id"]][1]) for sn, e in scans}


def fit(es, data):
    Xs, ys = [], []
    for e in es:
        lab = line_labels(e); m = lab >= 0
        Xs.append(data[e["scan_id"]][0][m]); ys.append(lab[m])
    X, y = np.vstack(Xs), np.concatenate(ys)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=0).fit(X, y)
    return model, float(y.mean()), int(y.size)


def score(es, data, model, prior):
    P = {}
    for e in es:
        x = llr_from_proba(model.predict_proba(data[e["scan_id"]][0])[:, 1], prior)
        S = cusum_scores(x, K, CLIP); P[e["scan_id"]] = S / (S + H)
    peaks = sorted((float(P[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0), reverse=True)
    tau = metrics.calibrate_threshold(peaks, 0.05)
    lat, oc = {}, {"valid": 0, "premature": 0, "missed": 0}
    for e in es:
        if e["degradation_class"] > 0:
            l, o = metrics.latency(metrics.predicted_onset(P[e["scan_id"]], tau), e["onset_line"], N)
            lat[e["scan_id"]] = float(l); oc[o] += 1
    fa = sum(P[e["scan_id"]].max() >= tau for e in es if e["degradation_class"] == 0)
    by_pitch = {str(p): round(float(np.mean([lat[e["scan_id"]] for e in es if e["degradation_class"] > 0 and e["pixel_size_nm"] == p])), 2)
                for p in (1.0, 5.0)}
    return dict(tau=tau, mean=round(float(np.mean(list(lat.values()))), 2), clean_fa=int(fa), by_pitch=by_pitch, **oc), lat


def paired(a, b, seed=2026121692):
    ids = sorted(a); d = np.array([b[i] - a[i] for i in ids])
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return dict(delta=round(float(d.mean()), 2), ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])


def evaluate():
    t0 = time.perf_counter()
    res = {}
    src = {}
    data = {}
    for name in ("synthTrain", "synthTrain2", "synthHard", "obsTrain", "dnaTrain", "dnaDev", "synthB"):
        es, d = load(name); src[name] = es; data.update(d)
    S_es = src["synthTrain"] + src["synthTrain2"]
    sub = [S_es[i] for i in np.random.default_rng(0).permutation(len(S_es))[:2180]]        # bagD member-0 recipe
    existing = sub + src["synthHard"] + src["obsTrain"]
    keep = np.random.default_rng(MASTER_SUB).permutation(len(sub))[:len(sub) - len(src["dnaTrain"])]
    with_dna = [sub[i] for i in sorted(keep)] + src["synthHard"] + src["obsTrain"] + src["dnaTrain"]
    assert len(with_dna) == len(existing)
    set_of = {e["scan_id"]: n for n, es in src.items() for e in es}
    need = {e["scan_id"]: e for e in existing + with_dna + src["dnaDev"] + src["synthB"]}
    data6 = add_r6([(set_of[s_], e) for s_, e in need.items()], data)
    print(f"data ready [{time.perf_counter() - t0:.0f}s]", flush=True)
    for cell, tr, D in (("ref", existing, data), ("r7", with_dna, data), ("r6", existing, data6), ("r6r7", with_dna, data6)):
        model, prior, nlines = fit(tr, D)
        sd, ld = score(src["dnaDev"], D, model, prior)
        sb, lb = score(src["synthB"], D, model, prior)
        res[cell] = dict(n_train_scans=len(tr), n_train_lines=nlines, dnaDev=sd, synthB=sb, _lat=dict(dev=ld, b=lb))
        print(f"{cell:5s} lines {nlines}  dnaDev {sd}  synthB {sb['mean']} ({sb['valid']}/{sb['premature']}/{sb['missed']}, FA {sb['clean_fa']})"
              f"  [{time.perf_counter() - t0:.0f}s]", flush=True)
    L = {c: res[c].pop("_lat") for c in res}
    # 2x2 effects with paired scan bootstrap (reporting only; the A8 gate below is unchanged)
    eff = {}
    for ev in ("dev", "b"):
        ids = sorted(L["ref"][ev]); A = {c: np.array([L[c][ev][i] for i in ids]) for c in L}
        terms = dict(feature=(A["r6"] - A["ref"] + A["r6r7"] - A["r7"]) / 2, data=(A["r7"] - A["ref"] + A["r6r7"] - A["r6"]) / 2,
                     interaction=(A["r6r7"] - A["r7"]) - (A["r6"] - A["ref"]))
        rng = np.random.default_rng(2026121693); out = {}
        for k, d in terms.items():
            bs = [d[idx].mean() for idx in (rng.integers(0, len(d), len(d)) for _ in range(4000))]
            out[k] = dict(est=round(float(d.mean()), 2), ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])
        eff["dnaDev" if ev == "dev" else "synthB"] = out
    res["effects_2x2"] = eff
    print("effects", json.dumps(eff), flush=True)
    np.savez(DP / "exp22" / "r6r7_lat.npz", **{f"{c}__{ev}__{i}": v for c in L for ev in L[c] for i, v in L[c][ev].items()})
    for c in ("r6", "r7", "r6r7"):
        res[c]["vs_ref_dnaDev"] = paired(L["ref"]["dev"], L[c]["dev"])
        res[c]["vs_ref_synthB"] = paired(L["ref"]["b"], L[c]["b"])
    best_single = min(("r6", "r7"), key=lambda c: res[c]["dnaDev"]["mean"])
    comb = res["r6r7"]["dnaDev"]["mean"]
    gate = dict(vs_ref=round(res["ref"]["dnaDev"]["mean"] - comb, 2), vs_best_single=round(res[best_single]["dnaDev"]["mean"] - comb, 2),
                best_single=best_single, synthB_change=round(res["r6r7"]["synthB"]["mean"] - res["ref"]["synthB"]["mean"], 2))
    gate["scale_up"] = bool(gate["vs_ref"] >= 20 and gate["vs_best_single"] >= 10 and gate["synthB_change"] <= 5)
    res["gate"] = gate
    print("gate", gate, flush=True)
    (paths.RESULTS / "metrics" / "exp22_r6r7_factorial.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    {"gen": gen, "eval": evaluate}[sys.argv[1]]()
