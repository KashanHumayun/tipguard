"""Dress rehearsal of val_once.py on 6 official TRAIN scans (never touches validation data).

  PYTHONPATH=. OMP_NUM_THREADS=2 .venv/bin/python experiments/exp23_final/rehearsal_train.py

Mirrors val_once.main() line by line with GATED_TRAIN / LABELS_TRAIN, and additionally checks that the online
p_deg from `score.py run` equals the offline frozen bagD p_deg (exp18/exp20 helpers).
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import val_once as V  # noqa: E402  (also puts exp18/exp20 on sys.path)
from src import paths  # noqa: E402

SCANS = ["scan_train_010", "scan_train_013",  # clean (afMLevel, SimuScan)
         "scan_train_011",  # blunting, afMLevel
         "scan_train_005",  # fracture, afMLevel
         "scan_train_001", "scan_train_000"]  # class 3, class 4 (afMLevel)
OUT = paths.RESULTS / "metrics" / "exp23_rehearsal_train.json"
WORK = paths.DATA_PROCESSED / "exp23" / "rehearsal"


def main():
    assert "val" not in str(paths.GATED_TRAIN).split("/")[-1]
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    pred = WORK / "pred_train"  # score.py run (packed mode) requires a fresh dir
    gated = paths.GATED_TRAIN
    man = [e for e in json.loads((gated / "manifest.json").read_text()) if e["scan_id"] in SCANS]
    assert len(man) == len(SCANS)
    (WORK / "manifest.json").write_text(json.dumps(man))

    paths.use_official_code()
    from evaluation import metrics, score
    score.main(["run", "--detector", "src.models.tipguard:make_detector", "--manifest", str(WORK / "manifest.json"),
                "--scans", str(gated), "--out", str(pred), "--workers", "2"])
    run = json.loads((pred / "run.json").read_text())
    secs = {d["scan_id"]: d["seconds"] for d in run["scans"]}

    labels = [e for e in json.loads(paths.LABELS_TRAIN.read_text()) if e["scan_id"] in SCANS]
    peaks_train = V.train_clean_peaks()
    # offline frozen bagD p_deg for the rehearsal scans
    import pickle
    import obs_eval as O
    from select_and_compare import P_of, llr_stream
    bag = pickle.loads((paths.DATA_PROCESSED / "final" / "tipguard_bagD.pkl").read_bytes())
    es, X = O.load("train")
    P_off = P_of(llr_stream(bag["members"], {s: X[s] for s in SCANS}), bag["k"])

    peaks_val, records, maxdiff = [], [], {}
    for e in labels:
        with np.load(pred / f"{e['scan_id']}.npz") as a:
            maxdiff[e["scan_id"]] = float(np.max(np.abs(a["p_deg"] - P_off[e["scan_id"]])))
            rec = dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"],
                       n_lines=int(a["p_deg"].size), p_deg=a["p_deg"], final_class_probs=a["class_probs"][-1])
            if e["degradation_class"] == 0:
                peaks_val.append(float(a["p_deg"].max()))
            truth = paths.OFFICIAL_ROOT / "data" / "release" / "train" / e["file"]
            if e["onset_line"] >= 0 and truth.is_file():
                with np.load(truth) as t:
                    rec["surface_rmse"] = metrics.surface_rmse(a["surface"], t["true_surface"], e["onset_line"])
                    if e["degradation_class"] in metrics.RADIUS_CLASSES:
                        rec["radius_rmse"] = metrics.radius_rmse(a["tip_radius_per_line"], t["tip_radius_per_line"], e["onset_line"])
        records.append(rec)
    pooled = peaks_train + peaks_val
    tau = metrics.calibrate_threshold(pooled, 0.05)
    tau_strict = float(np.nextafter(max(pooled), np.inf))
    res = dict(scans=SCANS, n_clean_train=len(peaks_train), n_clean_rehearsal=len(peaks_val), tau=float(tau),
               tau_strict=tau_strict, max_abs_pdeg_diff_online_vs_offline=maxdiff, seconds_per_scan=secs,
               run_summary_causality_audit=run.get("causality_audit", "n/a (packed/prediction-gated mode: no re-run audit)"),
               truth_path_checked=str(paths.OFFICIAL_ROOT / "data" / "release" / "train" / "<file>"),
               radius_surface_truth_available=any("surface_rmse" in r for r in records))
    for name, t in (("official_tau", tau), ("strict_tau", tau_strict)):
        res[name] = metrics.score_scans(records, t, 0.05)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("tau", "tau_strict", "max_abs_pdeg_diff_online_vs_offline", "seconds_per_scan",
                                          "radius_surface_truth_available")}, indent=1))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"total {time.time() - t0:.0f}s")
