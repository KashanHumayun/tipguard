"""EXP13: exp09 features + ghost features (V1 global model, V2 per-pitch models). Mirrors exp10 protocol.
  PYTHONPATH=. .venv/bin/python experiments/exp13_stack/train_eval.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.evaluation.cv_eval import evaluate, build_leaderboard, LB_DIR  # noqa: E402
from src.models.learned_detector import cusum_scores, line_labels, llr_from_proba, to_p  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

CFG = json.loads((Path(__file__).parent / "config.json").read_text())
FEATS = paths.DATA_PROCESSED / "exp09" / "feats"
GHOST = paths.DATA_PROCESSED / "exp13" / "ghost"
OUT = paths.DATA_PROCESSED / "exp13"
MET = paths.RESULTS / "metrics"
SEED = 20261215


def load_set(name):
    es = json.loads((FEATS / name / "_entries.json").read_text())
    data, keep = {}, []
    for e in es:
        f, g = FEATS / name / f"{e['scan_id']}.npz", GHOST / name / f"{e['scan_id']}.npz"
        if f.exists() and g.exists():
            with np.load(f) as a, np.load(g) as b:
                X = np.hstack([a["X"].astype(np.float64), b["G"].astype(np.float64)])
                data[e["scan_id"]] = (X, float(a["seconds"]), float(b["seconds"]))
            keep.append(e)
    return keep, data


def fit(es, data):
    Xs, ys = [], []
    for e in es:
        lab = line_labels(e)
        m = lab >= 0
        Xs.append(data[e["scan_id"]][0][m]); ys.append(lab[m])
    X, y = np.vstack(Xs), np.concatenate(ys)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=0).fit(X, y)
    return model, float(y.mean())


def llr_all(models, es, data):
    """models: {pitch: (model, prior)}; pitch key None = global."""
    out = {}
    for e in es:
        m, prior = models.get(float(e["pixel_size_nm"]), models.get(None))
        out[e["scan_id"]] = llr_from_proba(m.predict_proba(data[e["scan_id"]][0])[:, 1], prior)
    return out


def pdeg_all(llr, k):
    c = CFG["cusum"]
    return {sid: to_p(cusum_scores(v, k, c["clip"]), c["s0"]) for sid, v in llr.items()}


def score_set(es, p):
    peaks = [float(p[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0]
    tau = metrics.calibrate_threshold(peaks, 0.05)
    recs = [dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"],
                 n_lines=1024, p_deg=p[e["scan_id"]], final_class_probs=np.array([0, .25, .25, .25, .25]))
            for e in es]
    r = metrics.score_scans(recs, tau)
    return {k: r[k] for k in ("tau", "false_alarm_rate_clean", "trigger_outcomes_degraded", "latency_lines")}


def paired_vs(name, ref="exp09_synth_hgb"):
    a = pd.read_csv(LB_DIR / f"{name}_per_scan.csv").set_index("scan_id")
    b = pd.read_csv(LB_DIR / f"{ref}_per_scan.csv").set_index("scan_id")
    idx = a.index[a.cls > 0]
    diff = (a.loc[idx, "latency"] - b.loc[idx, "latency"]).to_numpy(float)
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(diff, diff.size).mean() for _ in range(2000)]
    return float(diff.mean()), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main():
    t_all = time.perf_counter()
    es_s, d_s = load_set("synthTrain")
    es_a, d_a = load_set("synthA")
    es_t, d_t = load_set("train")
    assert len(es_s) == 1000 and len(es_a) == 100 and len(es_t) == 150, (len(es_s), len(es_a), len(es_t))
    summary = {}
    for name, per_pitch in (("exp13_stack_ghost", False), ("exp13_stack_ghost_pitch", True)):
        t0 = time.perf_counter()
        if per_pitch:
            models = {}
            for p in sorted({float(e["pixel_size_nm"]) for e in es_s}):
                models[p] = fit([e for e in es_s if float(e["pixel_size_nm"]) == p], d_s)
        else:
            models = {None: fit(es_s, d_s)}
        print(f"{name}: trained {time.perf_counter()-t0:.0f}s priors {[round(v[1],3) for v in models.values()]}", flush=True)
        llr_a, llr_t = llr_all(models, es_a, d_a), llr_all(models, es_t, d_t)
        ks = CFG["cusum"]["k_candidates"]
        sel = {k: score_set(es_a, pdeg_all(llr_a, k)) for k in ks}
        for k, s in sel.items():
            print(f"{name} synthA k={k}: FAR {s['false_alarm_rate_clean']:.2f} {s['trigger_outcomes_degraded']} lat {s['latency_lines']['mean']:.1f}", flush=True)
        best_k = min(sel, key=lambda k: (sel[k]["latency_lines"]["mean"], sel[k]["trigger_outcomes_degraded"]["premature"]))
        # timing: extraction (exp09 + ghost, recorded per scan) + single-row inference
        ext_ms = float(np.mean([(v[1] + v[2]) / 1024 * 1000 for v in d_t.values()]))
        X0 = d_t[es_t[0]["scan_id"]][0]
        m0 = next(iter(models.values()))[0]
        tt = time.perf_counter()
        for i in range(200, 400):
            m0.predict_proba(X0[i:i + 1])
        inf_ms = (time.perf_counter() - tt) / 200 * 1000
        ms = ext_ms + inf_ms
        rep = evaluate(name, pdeg_all(llr_t, best_k), None, ms_per_line=ms, trained=False,
                       config_path="experiments/exp13_stack/config.json",
                       notes=f"exp09 features + ghost features ({'per-pitch models' if per_pitch else 'single model'}), HGB (exp09 hyperparameters) "
                             f"trained on synthTrain only; k={best_k} selected on synthA; CUSUM clip 5, s0 10. "
                             f"ms/line = offline feature extraction ({ext_ms:.2f}) + single-row inference ({inf_ms:.2f}), single process.")
        dd, ci = paired_vs(name)
        rep["delta_vs_exp09"], rep["delta_vs_exp09_95ci"] = dd, ci
        summary[name] = dict(selected_k=best_k, synthA_by_k={str(k): v for k, v in sel.items()},
                             ms_extract=ext_ms, ms_infer=inf_ms, official=rep)
        r = rep
        print(name, "ALL", json.dumps(r["all"]), "dBase", r["delta_mean_latency_vs_baseline"], r["delta_95ci"], "dExp09", dd, ci, flush=True)
        print("by_class", {k: (v["latency_mean"], v["valid"], v["premature"], v["missed"]) for k, v in r["by_class"].items()})
        print("by_pitch", {k: (v["latency_mean"], v["n_false_alarms"], v["valid"], v["premature"], v["missed"]) for k, v in r["by_pitch"].items()}, flush=True)
        (LB_DIR / f"{name}.json").write_text(json.dumps(rep, indent=1, default=float))
    summary["runtime_s"] = time.perf_counter() - t_all
    (MET / "exp13_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    build_leaderboard()


if __name__ == "__main__":
    main()
