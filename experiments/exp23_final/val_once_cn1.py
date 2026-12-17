"""EXP23 (C+N1): the single, locked evaluation of the frozen finalist C+N1 + SO-HGB + E5 on the OFFICIAL VALIDATION split.

  PYTHONPATH=. OMP_NUM_THREADS=2 .venv/bin/python experiments/exp23_final/val_once_cn1.py --i-am-sure

Runs only if FINAL_FREEZE.json matches (bundle + sources) AND the one-time sealed confirmation passed
(results/metrics/exp22_A12_CONFIRMATION_CN1.json, gate.PASS = true). One-shot: refuses if the result or its lock exists.
Protocol (official harness, data/raw/tip_degradation_dataset/code/evaluation/score.py; nothing is tuned on the result):
  1. stream the 30 CLEAN official-train scans and ALL gated validation scans through `score.py run` (practice key) with the
     actual streaming detector `src.models.tipguard_c_n1:make_detector` and the frozen bundle (finalize() -> radius + surface);
  2. tau = official `score.py calibrate` / metrics.calibrate_threshold on the POOLED 40 clean-scan peaks (30 train + 10 val),
     target FAR 5 %; STRICT variant: just above the highest pooled clean peak;
  3. metrics.score_scans on the validation scans at both taus (detection latency, outcomes, FAR, macro-F1 / confusion,
     surface RMSE only where official truth archives exist (none are shipped); radius RMSE for classes 1-2 against the radius
     truth rebuilt from the manifest tip_params with the official simulator.tips.tip_schedule (exactly as exp06 for train);
     runtime from the harness run records.
Uses at most 2 worker processes."""
import argparse, contextlib, hashlib, io, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402

OUT = paths.RESULTS / "metrics" / "exp23_val_once_cn1.json"
LOCK = OUT.with_suffix(".lock")
FZ = ROOT / "experiments" / "exp22_research" / "FINAL_FREEZE.json"
CONF = paths.RESULTS / "metrics" / "exp22_A12_CONFIRMATION_CN1.json"
ENTRY = "src.models.tipguard_c_n1:make_detector"
# evaluation split (patched only by the train dress rehearsal)
GATED_EVAL, LABELS_EVAL, EVAL_MANIFEST = paths.GATED_VAL, paths.LABELS_VAL, paths.GATED_VAL / "manifest.json"
TRUTH_DIR = paths.OFFICIAL_ROOT / "data" / "release" / "val"
WORK = paths.DATA_PROCESSED / "exp23" / "val_once_cn1"
LABELS_CAL, N_CAL_TRAIN = paths.LABELS_TRAIN, 30  # official-train clean scans pooled into the calibration
N_CLEAN_EXPECTED = 40  # 30 train-clean + 10 val-clean (official pooled calibration)
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731


def runtime(pred_dir, n_lines=1024):
    run = json.loads((Path(pred_dir) / "run.json").read_text())
    s = np.array([d["seconds"] for d in run["scans"]])
    return dict(n_scans=int(s.size), seconds_per_scan_mean=float(s.mean()), seconds_per_scan_max=float(s.max()),
                ms_per_line_mean=float(s.mean() / n_lines * 1e3), ms_per_line_worst_scan=float(s.max() / n_lines * 1e3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-am-sure", action="store_true", help="required: this evaluation may be run exactly once")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not args.i_am_sure:
        sys.exit("refusing to run: pass --i-am-sure (single locked official-validation evaluation)")
    if OUT.exists() or LOCK.exists():
        sys.exit(f"refusing to run: {OUT.name} or its lock already exists (one-shot evaluation)")
    if not 1 <= args.workers <= 2:
        sys.exit("use 1 or 2 workers")
    rec = json.loads(FZ.read_text())
    assert rec["name"].startswith("tipguard_c_n1"), "freeze record is not the C+N1 finalist"
    assert sha(ROOT / rec["bundle"]["path"]) == rec["bundle"]["sha256"], "bundle changed since freeze"
    for f, h in rec["sources"].items():
        assert sha(ROOT / f) == h, f"{f} changed since freeze"
    conf = json.loads(CONF.read_text())
    if not conf["gate"]["PASS"]:
        sys.exit("refusing to run: the sealed confirmation did not pass")
    LOCK.write_text("started; delete only if the run crashed before scoring and the team agrees\n")
    os.environ["TIPGUARD_BUNDLE"] = str(ROOT / rec["bundle"]["path"])
    paths.use_official_code()
    from evaluation import metrics, score

    from simulator.tips import radius_per_line, tip_schedule
    work = WORK; work.mkdir(parents=True, exist_ok=False)
    lab_train = json.loads(LABELS_CAL.read_text()); lab_val = json.loads(LABELS_EVAL.read_text())
    clean_ids = {e["scan_id"] for e in lab_train if e["degradation_class"] == 0}
    man_train = [m for m in json.loads((paths.GATED_TRAIN / "manifest.json").read_text()) if m["scan_id"] in clean_ids]
    assert len(man_train) == N_CAL_TRAIN == len(clean_ids)
    (work / "manifest_train_clean.json").write_text(json.dumps(man_train))
    (work / "labels_train_clean.json").write_text(json.dumps([e for e in lab_train if e["scan_id"] in clean_ids]))
    pred_t, pred_v = work / "pred_train_clean", work / "pred_val"
    score.main(["run", "--detector", ENTRY, "--manifest", str(work / "manifest_train_clean.json"), "--scans", str(paths.GATED_TRAIN),
                "--out", str(pred_t), "--workers", str(args.workers)])
    score.main(["run", "--detector", ENTRY, "--manifest", str(EVAL_MANIFEST), "--scans", str(GATED_EVAL),
                "--out", str(pred_v), "--workers", str(args.workers)])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        score.main(["calibrate", "--pred", str(pred_t), "--labels", str(work / "labels_train_clean.json"),
                    "--pred", str(pred_v), "--labels", str(LABELS_EVAL), "--target-far", "0.05"])
    cal = json.loads(buf.getvalue())
    peaks_t = {s: float(np.load(pred_t / f"{s}.npz")["p_deg"].max()) for s in sorted(clean_ids)}
    with np.load(paths.DATA_PROCESSED / "exp22" / "stream_train_pdeg_CN1.npz") as a:
        parity = max(float(np.max(np.abs(np.load(pred_t / f"{s}.npz")["p_deg"] - a[s]))) for s in clean_ids)
    records, peaks_v = [], []
    for e in lab_val:
        with np.load(pred_v / f"{e['scan_id']}.npz") as a:
            r = dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"],
                     n_lines=int(a["p_deg"].size), p_deg=a["p_deg"], final_class_probs=a["class_probs"][-1])
            if e["degradation_class"] == 0:
                peaks_v.append(float(a["p_deg"].max()))
            truth = TRUTH_DIR / e["file"]
            if e["onset_line"] >= 0 and truth.is_file():
                with np.load(truth) as t:
                    r["surface_rmse"] = metrics.surface_rmse(a["surface"], t["true_surface"], e["onset_line"])
            if e["degradation_class"] in metrics.RADIUS_CLASSES and "radius_rmse" not in r:
                kind = {1: "gradual_blunting", 2: "abrupt_fracture"}[e["degradation_class"]]
                sched = tip_schedule(kind, e["onset_line"], n_lines=int(a["p_deg"].size), **e["tip_params"])
                rt = np.maximum(radius_per_line(sched).astype(np.float64), np.array([q.plateau_radius_nm for q in sched]))
                r["radius_rmse"] = metrics.radius_rmse(a["tip_radius_per_line"], rt, e["onset_line"])
        records.append(r)
    pooled = list(peaks_t.values()) + peaks_v
    tau = metrics.calibrate_threshold(pooled, 0.05)
    assert abs(tau - cal["tau"]) == 0.0 and cal["n_clean_scans"] == N_CLEAN_EXPECTED, (tau, cal)
    tau_strict = float(np.nextafter(max(pooled), np.inf))
    res = dict(freeze=rec["name"], bundle_sha256=rec["bundle"]["sha256"], entry=ENTRY, confirmation_gate=conf["gate"],
               protocol="official score.py run (practice key) on 30 train-clean + all val scans; tau = official calibrate on pooled 40 clean peaks, FAR 5 %; strict = just above the max pooled clean peak",
               official_calibrate=cal, n_clean_train=len(peaks_t), n_clean_val=len(peaks_v), tau=float(tau), tau_strict=tau_strict,
               train_clean_peaks_harness_vs_dev_stream_max_abs=parity,
               train_clean_alarms_at_tau=int(sum(v >= tau for v in peaks_t.values())), val_clean_alarms_at_tau=int(sum(v >= tau for v in peaks_v)),
               surface_truth_available=any("surface_rmse" in r for r in records),
               radius_truth="rebuilt from manifest tip_params with official simulator.tips.tip_schedule (as exp06); classes 1-2",
               runtime=dict(val=runtime(pred_v), train_clean=runtime(pred_t)))
    for name, t in (("official_tau", tau), ("strict_tau", tau_strict)):
        res[name] = metrics.score_scans(records, t, 0.05)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    r = res["official_tau"]
    print(json.dumps({k: r[k] for k in ("tau", "false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded", "macro_f1",
                                        "radius_rmse_nm_classes_1_2", "surface_rmse_nm_degraded")}, indent=1, default=float))


if __name__ == "__main__":
    main()
