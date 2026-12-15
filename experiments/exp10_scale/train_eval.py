"""EXP10: exp09 protocol with larger/harder synthetic training sets.

  PYTHONPATH=. .venv/bin/python experiments/exp10_scale/train_eval.py [--curve]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.evaluation.cv_eval import evaluate, build_leaderboard  # noqa: E402
from src.models.learned_detector import cusum_scores, line_labels, llr_from_proba, to_p  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

CFG = json.loads((Path(__file__).parent / "config.json").read_text())
FEATS = paths.DATA_PROCESSED / "exp09" / "feats"
OUT = paths.DATA_PROCESSED / "exp10"
OUT.mkdir(parents=True, exist_ok=True)
MET = paths.RESULTS / "metrics"


def load_set(name):
    es = json.loads((FEATS / name / "_entries.json").read_text())
    data = {}
    for e in es:
        f = FEATS / name / f"{e['scan_id']}.npz"
        if f.exists():
            with np.load(f) as a:
                data[e["scan_id"]] = (a["X"].astype(np.float64), float(a["seconds"]))
    return [e for e in es if e["scan_id"] in data], data


def balanced_subset(es, n, seed):
    if n == "all" or n >= len(es):
        return es
    rng = np.random.default_rng(seed)
    cells = {}
    for e in es:
        cells.setdefault((e["degradation_class"], e["pixel_size_nm"]), []).append(e)
    per = max(1, n // len(cells))
    out = []
    for k in sorted(cells):
        idx = rng.permutation(len(cells[k]))[:per]
        out += [cells[k][i] for i in idx]
    return out


def fit(es, data):
    Xs, ys = [], []
    for e in es:
        lab = line_labels(e)
        m = lab >= 0
        Xs.append(data[e["scan_id"]][0][m]); ys.append(lab[m])
    X, y = np.vstack(Xs), np.concatenate(ys)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=0).fit(X, y)
    return model, float(y.mean()), int(y.size)


def llr_all(model, prior, data):
    return {sid: llr_from_proba(model.predict_proba(X)[:, 1], prior) for sid, (X, _) in data.items()}


def pdeg_all(llr, k):
    c = CFG["cusum"]
    return {sid: to_p(cusum_scores(v, k, c["clip"]), c["s0"]) for sid, v in llr.items()}


def score_set(es, p):
    """Official functions; tau from this set's clean scans (used for synthA only)."""
    peaks = [float(p[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0]
    tau = metrics.calibrate_threshold(peaks, 0.05)
    recs = [dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"],
                 n_lines=1024, p_deg=p[e["scan_id"]], final_class_probs=np.array([0, .25, .25, .25, .25]))
            for e in es]
    r = metrics.score_scans(recs, tau)
    return {k: r[k] for k in ("tau", "false_alarm_rate_clean", "trigger_outcomes_degraded", "latency_lines",
                              "latency_lines_by_class", "latency_lines_valid_triggers_only")}


def run_one(name, sets, es_a, d_a, d_t, loaded):
    es = [e for sname in sets for e in loaded[sname][0]]
    data = {}
    for sname in sets:
        data.update(loaded[sname][1])
    t0 = time.perf_counter()
    model, prior, nrows = fit(es, data)
    print(f"{name}: trained on {len(es)} scans / {nrows} lines, prior {prior:.3f}, {time.perf_counter()-t0:.0f}s", flush=True)
    llr_a, llr_t = llr_all(model, prior, d_a), llr_all(model, prior, d_t)
    sel = {k: score_set(es_a, pdeg_all(llr_a, k)) for k in CFG["cusum"]["k_candidates"]}
    for k, s in sel.items():
        print(f"{name} synthA k={k}: FAR {s['false_alarm_rate_clean']:.2f} {s['trigger_outcomes_degraded']} lat {s['latency_lines']['mean']:.1f}", flush=True)
    best_k = min(sel, key=lambda k: (sel[k]["latency_lines"]["mean"], sel[k]["trigger_outcomes_degraded"]["premature"]))
    p_t = pdeg_all(llr_t, best_k)
    rep = evaluate(name, p_t, None, ms_per_line=8.97, trained=False,
                   config_path="experiments/exp10_scale/config.json",
                   notes=f"HGB (exp09 hyperparameters) trained on {'+'.join(sets)} = {len(es)} synthetic scans only; "
                         f"k={best_k} selected on synthA; CUSUM clip 5, s0 10.")
    other = {k: evaluate(f"{name}_k{k}", pdeg_all(llr_t, k), None, write=False)["all"] for k in CFG["cusum"]["k_candidates"]}
    np.savez_compressed(OUT / f"pdeg_{name}.npz", **{s: v.astype(np.float32) for s, v in p_t.items()})
    import pickle
    (OUT / f"model_{name}.pkl").write_bytes(pickle.dumps(dict(model=model, params=dict(
        prior=prior, k=best_k, clip=CFG["cusum"]["clip"], s0=CFG["cusum"]["s0"]), n_train_scans=len(es), sets=sets)))
    return best_k, dict(n_scans=len(es), n_train_lines=nrows, prior=prior, selected_k=best_k,
                        synthA_by_k={str(k): v for k, v in sel.items()},
                        official_by_k_not_selected={str(k): v for k, v in other.items()}, official=rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", action="store_true")
    a = ap.parse_args()
    loaded = {s: load_set(s) for s in ("synthTrain", "synthTrain2", "synthHard")}
    es_a, d_a = load_set("synthA")
    es_t, d_t = load_set("train")
    assert len(es_t) == 150, "official train features incomplete"
    print({s: len(v[0]) for s, v in loaded.items()}, flush=True)
    summary, ks = {}, {}
    for name, sets in CFG["training_sets"].items():
        ks[name], summary[name] = run_one(name, sets, es_a, d_a, d_t, loaded)
        r = summary[name]["official"]
        print(name, json.dumps(r["all"]), r["delta_mean_latency_vs_baseline"], r["delta_95ci"], flush=True)
        print("by_pitch", {k: (v["latency_mean"], v["n_false_alarms"], v["valid"], v["premature"], v["missed"]) for k, v in r["by_pitch"].items()})
        print("by_class", {k: (v["latency_mean"], v["valid"], v["premature"], v["missed"]) for k, v in r["by_class"].items()}, flush=True)
    if a.curve:
        pool = loaded["synthTrain"][0] + loaded["synthTrain2"][0]
        pdata = {**loaded["synthTrain"][1], **loaded["synthTrain2"][1]}
        k = ks["exp10_n3000"]
        curve = []
        for n in CFG["learning_curve"]["n_scans"]:
            for seed in ([0] if n >= len(pool) else CFG["learning_curve"]["subset_seeds"]):
                sub = balanced_subset(pool, n, seed)
                m, pr, _ = fit(sub, pdata)
                lt = llr_all(m, pr, d_t)
                rt = evaluate("curve", pdeg_all(lt, k), None, write=False)
                curve.append(dict(n=len(sub), seed=seed, official_mean=rt["all"]["latency_mean"], official_far=rt["all"]["FAR"],
                                  official_vpm=[rt["all"][x] for x in ("valid", "premature", "missed")],
                                  official_delta=rt["delta_mean_latency_vs_baseline"]))
                print("curve", curve[-1], flush=True)
        summary["learning_curve"] = curve
    (MET / "exp10_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    build_leaderboard()


if __name__ == "__main__":
    main()
