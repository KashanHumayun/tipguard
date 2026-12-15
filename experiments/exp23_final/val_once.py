"""EXP23: the single, locked evaluation of the frozen final TipGuard detector on the OFFICIAL VALIDATION split.

  PYTHONPATH=. OMP_NUM_THREADS=2 .venv/bin/python experiments/exp23_final/val_once.py --i-am-sure

DO NOT RUN until the team has agreed that the detector is final. One-shot guard: refuses without --i-am-sure, and
refuses if results/metrics/exp23_val_once.json (or the .lock written at start) already exists.

Protocol (official harness, see data/raw/tip_degradation_dataset/README.md and code/evaluation/score.py):
  1. stream the gated val scans (practice key) through `score.py run` with the full detector
     `src.models.tipguard:make_detector` (finalize() -> radius + surface; causality audit per scan);
  2. tau = official `metrics.calibrate_threshold` (the function behind `score.py calibrate`) on the POOLED clean-scan
     peaks of official train (frozen bagD p_deg, computed offline == online, verified in exp22) and val, target FAR 5 %;
  3. a STRICT variant is reported alongside: tau just above the highest pooled clean peak (0 false alarms in-sample);
  4. `metrics.score_scans` at each tau. Radius/surface RMSE need the truth archives (data/release/val/<file>); they are
     scored only if present, otherwise reported as unavailable.
Nothing is tuned on the result. Uses at most 2 worker processes.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "exp18_observability"))
sys.path.insert(0, str(ROOT / "experiments" / "exp20_selection"))
from src import paths  # noqa: E402

OUT = paths.RESULTS / "metrics" / "exp23_val_once.json"
LOCK = OUT.with_suffix(".lock")


def train_clean_peaks():
    import obs_eval as O
    from select_and_compare import P_of, llr_stream
    bag = pickle.loads((paths.DATA_PROCESSED / "final" / "tipguard_bagD.pkl").read_bytes())
    es, X = O.load("train")
    P = P_of(llr_stream(bag["members"], {e["scan_id"]: X[e["scan_id"]] for e in es if e["degradation_class"] == 0}), bag["k"])
    return [float(v.max()) for v in P.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-am-sure", action="store_true", help="required: this evaluation may be run exactly once")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pred-dir", default=str(paths.DATA_PROCESSED / "exp23" / "pred_val"))
    args = ap.parse_args()
    if not args.i_am_sure:
        sys.exit("refusing to run: pass --i-am-sure (single locked official-validation evaluation)")
    if OUT.exists() or LOCK.exists():
        sys.exit(f"refusing to run: {OUT.name} or its lock already exists (one-shot evaluation)")
    if args.workers < 1 or args.workers > 2:
        sys.exit("use 1 or 2 workers")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text("started; delete only if the run crashed before scoring and the team agrees\n")

    paths.use_official_code()
    from evaluation import metrics, score

    gated = paths.GATED_VAL
    pred = Path(args.pred_dir)
    score.main(["run", "--detector", "src.models.tipguard:make_detector", "--manifest", str(gated / "manifest.json"),
                "--scans", str(gated), "--out", str(pred), "--workers", str(args.workers)])
    labels = json.loads(paths.LABELS_VAL.read_text())
    peaks_train = train_clean_peaks()
    peaks_val, records = [], []
    for e in labels:
        with np.load(pred / f"{e['scan_id']}.npz") as a:
            rec = dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"],
                       n_lines=int(a["p_deg"].size), p_deg=a["p_deg"], final_class_probs=a["class_probs"][-1])
            if e["degradation_class"] == 0:
                peaks_val.append(float(a["p_deg"].max()))
            truth = paths.OFFICIAL_ROOT / "data" / "release" / "val" / e["file"]
            if e["onset_line"] >= 0 and truth.is_file():
                with np.load(truth) as t:
                    rec["surface_rmse"] = metrics.surface_rmse(a["surface"], t["true_surface"], e["onset_line"])
                    if e["degradation_class"] in metrics.RADIUS_CLASSES:
                        rec["radius_rmse"] = metrics.radius_rmse(a["tip_radius_per_line"], t["tip_radius_per_line"], e["onset_line"])
        records.append(rec)
    pooled = peaks_train + peaks_val
    tau = metrics.calibrate_threshold(pooled, 0.05)
    tau_strict = float(np.nextafter(max(pooled), np.inf))
    res = dict(protocol="tau: official calibrate_threshold on pooled train+val clean peaks (FAR 5 %); strict: just above the max pooled clean peak",
               n_clean_train=len(peaks_train), n_clean_val=len(peaks_val), tau=float(tau), tau_strict=tau_strict,
               radius_surface_truth_available=any("surface_rmse" in r for r in records))
    for name, t in (("official_tau", tau), ("strict_tau", tau_strict)):
        res[name] = metrics.score_scans(records, t, 0.05)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    r = res["official_tau"]
    print(json.dumps({k: r[k] for k in ("tau", "false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded", "macro_f1")}, indent=1))


if __name__ == "__main__":
    main()
