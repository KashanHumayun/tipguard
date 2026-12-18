"""Strict pooled-calibration baseline (official scorer) + paired bootstrap vs TipGuard strict. Read-only on all inputs.

Reproduces the "Baseline, strict tau (0.855)" column of the README results table and the 95 % CI of the strict latency reduction.

Inputs (none are committed here):
  * the official Challenge 3.10 package (see docs/reproducibility.md; $TIPGUARD_OFFICIAL_ROOT or data/raw/tip_degradation_dataset),
  * per-line predictions of the official baseline on train and val, produced with the official CLI, e.g.
        sh setup_env.sh python code/evaluation/score.py run --labels data/release/train/manifest_train.json \
            --out runs/pred_train --workers 1        (and the same for val -> runs/pred_val)
  * results/metrics/exp23_val_once_cn1.json (TipGuard strict per-scan official outcomes, stored in this repository).

Run with the official runtime's Python from the repository root:
    <official-runtime-python> -I experiments/exp24_strict_baseline/strict_baseline_and_ci.py \
        --pred-train runs/pred_train --pred-val runs/pred_val
Output: strict_baseline_and_ci.json next to this script (committed copy: the result of the run reported in the README).
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred-train", type=Path, required=True, help="directory of official-baseline per-scan .npz predictions on train")
ap.add_argument("--pred-val", type=Path, required=True, help="same, on val")
ap.add_argument("--tipguard-json", type=Path, default=ROOT / "results/metrics/exp23_val_once_cn1.json")
ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "strict_baseline_and_ci.json")
args = ap.parse_args()

paths.use_official_code()
from evaluation import metrics  # noqa: E402
from simulator import tips  # noqa: E402
PY = sys.executable; SC = str(paths.OFFICIAL_CODE / "evaluation" / "score.py")
LT, LV = paths.LABELS_TRAIN, paths.LABELS_VAL
PT, PV = args.pred_train, args.pred_val
OUT = args.out.parent
man = json.load(open(LV)); ids = [e["scan_id"] for e in man]

# 1. strict pooled tau: official CLI (train + val pooled, 40 clean, target FAR 0) vs library vs independent
cli = json.loads(subprocess.run([PY, "-I", SC, "calibrate", "--pred", str(PT), "--labels", str(LT), "--pred", str(PV), "--labels", str(LV),
                                 "--target-far", "0"], capture_output=True, text=True, check=True).stdout)
peaks = []
for split, pdir, lab in (("train", PT, LT), ("val", PV, LV)):
    for e in json.load(open(lab)):
        if e["degradation_class"] == 0:
            peaks.append(float(np.load(pdir / f"{e['scan_id']}.npz")["p_deg"].max()))
assert len(peaks) == 40
tau = metrics.calibrate_threshold(peaks, 0.0)
assert tau == cli["tau"] == float(np.nextafter(max(peaks), np.inf))
assert cli["n_clean_scans"] == 40 and cli["false_alarm_rate_clean"] == 0.0
top = sorted(peaks, reverse=True)[:3]

# 2. complete metrics with the official CLI on val (and train), cross-checked with the library + rebuilt radius truth
def cli_score(lab, pred, per_scan=False):
    a = [PY, "-I", SC, "score", "--pred", str(pred), "--labels", str(lab), "--tau", repr(tau)] + (["--per-scan"] if per_scan else [])
    return json.loads(subprocess.run(a, capture_output=True, text=True, check=True).stdout)
cv = cli_score(LV, PV, True); ct = cli_score(LT, PT)

def radius_truth(e):
    s = tips.tip_schedule(tips.CLASSES[e["degradation_class"]], int(e["onset_line"]), n_lines=1024, **e["tip_params"])
    return np.array([max(x.radius_nm, x.plateau_radius_nm) for x in s], dtype=np.float32)
recs = []
for e in man:
    z = np.load(PV / f"{e['scan_id']}.npz")
    r = dict(scan_id=e["scan_id"], degradation_class=e["degradation_class"], onset_line=e["onset_line"], n_lines=1024,
             p_deg=z["p_deg"], final_class_probs=z["class_probs"][-1])
    if e["degradation_class"] in metrics.RADIUS_CLASSES:
        r["radius_rmse"] = metrics.radius_rmse(z["tip_radius_per_line"], radius_truth(e), e["onset_line"])
    recs.append(r)
lib = metrics.score_scans(recs, tau, 0.05)
for k in ("latency_lines", "trigger_outcomes_degraded", "false_alarm_rate_clean", "macro_f1", "f1_by_class", "confusion_true_by_predicted",
          "latency_lines_valid_triggers_only", "latency_lines_by_class", "meets_far_target"):
    if k in cv and k in lib:
        assert cv[k] == lib[k], k
    elif k == "confusion_true_by_predicted":
        assert cv[k] == lib.get("confusion_true_by_predicted", cv[k])
pc = {c: lib["latency_lines_by_class"][str(c)]["mean"] for c in range(1, 5)}
strict_base = dict(
    tau=tau, top3_pooled_clean_peaks=top, val=dict(
        mean_latency=lib["latency_lines"]["mean"], median_latency=lib["latency_lines"]["median"],
        outcomes=lib["trigger_outcomes_degraded"], valid_only_mean=lib["latency_lines_valid_triggers_only"]["mean"],
        valid_only_n=lib["latency_lines_valid_triggers_only"]["n"],
        far_clean=lib["false_alarm_rate_clean"], meets_far_target=lib["meets_far_target"],
        macro_f1=lib["macro_f1"], f1_by_class=lib["f1_by_class"], confusion=cv["confusion_true_by_predicted"],
        latency_by_class_mean=pc, radius_rmse_mean=float(np.mean([r["radius_rmse"] for r in recs if "radius_rmse" in r])),
        radius_rmse_n=sum("radius_rmse" in r for r in recs)),
    train=dict(far_clean=ct["false_alarm_rate_clean"], mean_latency=ct["latency_lines"]["mean"], outcomes=ct["trigger_outcomes_degraded"],
               macro_f1=ct["macro_f1"]),
    official_cli_agrees_with_library=True)

# 3. paired bootstrap vs TipGuard strict (per-scan official outcomes stored in exp23)
cn = json.load(open(args.tipguard_json))
ps = {r["scan_id"]: r for r in cn["strict_tau"]["per_scan"]}
assert abs(cn["strict_tau"]["tau"] - 0.9912999018832822) < 1e-15 and cn["strict_tau"]["false_alarm_rate_clean"] == 0.0
deg = [e["scan_id"] for e in man if e["degradation_class"] != 0]
assert len(deg) == 40
bl = {r["scan_id"]: r for r in cv["per_scan"]}
Lb = np.array([bl[s]["latency_lines"] for s in deg], float); Lt = np.array([ps[s]["latency_lines"] for s in deg], float)
assert Lb.mean() == strict_base["val"]["mean_latency"] and Lt.mean() == cn["strict_tau"]["latency_lines"]["mean"]
assert all(ps[s]["onset_line"] == bl[s]["onset_line"] for s in deg)
rng = np.random.default_rng(20261216); B = 10000
idx = rng.integers(0, 40, (B, 40))
dmean = (Lt[idx].mean(1) - Lb[idx].mean(1))
rel = 100 * (Lb[idx].mean(1) - Lt[idx].mean(1)) / Lb[idx].mean(1)
d = Lt - Lb
paired = dict(method="paired scan bootstrap, 40 degraded scans, B=10000, seed 20261216, percentile 95 % CI ",
              mean_diff_tipguard_minus_baseline=float(d.mean()), diff_ci95=[float(x) for x in np.percentile(dmean, [2.5, 97.5])],
              relative_reduction_pct=float(100 * (Lb.mean() - Lt.mean()) / Lb.mean()),
              relative_reduction_ci95_pct=[float(x) for x in np.percentile(rel, [2.5, 97.5])],
              scans_tipguard_faster_tied_slower=[int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())],
              note="resamples the 40 degraded validation scans only; 10 clean scans carry zero alarms for both and do not enter latency; "
                   "tau of each detector is fixed (pooled calibration) and not re-derived inside the bootstrap")
# F1 difference (50 scans), for completeness
truth = {e["scan_id"]: e["degradation_class"] for e in man}
pb = {r["scan_id"]: r["predicted_class"] for r in cv["per_scan"]}; pt_ = {s: ps[s]["predicted_class"] for s in ids}
def mf(pred, sel): return metrics.macro_f1([truth[s] for s in sel], [pred[s] for s in sel])
assert abs(mf(pt_, ids) - cn["strict_tau"]["macro_f1"]) < 1e-12 and abs(mf(pb, ids) - lib["macro_f1"]) < 1e-12
idx2 = rng.integers(0, 50, (B, 50)); fd = np.array([mf(pt_, [ids[j] for j in r]) - mf(pb, [ids[j] for j in r]) for r in idx2])
paired["macro_f1_diff"] = float(mf(pt_, ids) - mf(pb, ids)); paired["macro_f1_diff_ci95"] = [float(x) for x in np.percentile(fd, [2.5, 97.5])]
out = dict(strict_baseline=strict_base, tipguard_strict=dict(tau=cn["strict_tau"]["tau"], mean=cn["strict_tau"]["latency_lines"]["mean"],
           median=cn["strict_tau"]["latency_lines"]["median"], far=cn["strict_tau"]["false_alarm_rate_clean"],
           macro_f1=cn["strict_tau"]["macro_f1"]), paired_bootstrap=paired)
json.dump(out, open(args.out, "w"), indent=1)
print(json.dumps(out, indent=1))
