"""Official validation of all retained detectors on the 50 official validation scans,
with the frozen Stage 6 thresholds (configs/stage6_thresholds.json).

PREPARED IN STAGE 6, NOT RUN. It does nothing without --execute.
  --dry-run   checks hashes, thresholds, detector imports and output paths; reads no scan
  --execute   streams the validation scans through the official gated runner and scores them

Per detector it reports the official metrics (mean / median penalised latency, false-alarm
rate, valid / premature / missed, macro-F1, per-class latency and F1, confusion matrix)
and runtime. Provisional hackathon selection: detectors meeting the empirical validation
FAR target (official meets_far_target), then the lowest mean penalised latency; the
NullDetector is a reference and is not selectable. If none qualifies, this is stated and
the latency-FAR trade-off is reported. The BO policy remains the proposed methodology
whatever the ranking.

This evaluation is separate from the official pooled train/validation calibration used
for a blind-test submission, which is not performed here.

Writes runs/validation/<detector>/, reports/validation_results.json and
reports/validation_comparison.md.
"""

import argparse
import importlib
import json
import shutil
import time

import stage6_common as K
from stage2_stream import official
from spm import ROOT, UPSTREAM

VAL_INPUTS = UPSTREAM / "data/gated/val"
VAL_MANIFEST = VAL_INPUTS / "manifest.json"
VAL_LABELS = UPSTREAM / "data/release/val/manifest_val.json"
OUT = ROOT / "runs/validation"
CLASSES = ("clean", "gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup")


def check(require_absent=True):
    frozen = K.verify_frozen()
    thresholds = json.loads(K.THRESHOLDS.read_text())
    assert set(thresholds["tau"]) == set(K.DETECTORS) == set(frozen["detectors"])
    for name, (_, spec, _, _, _) in K.DETECTORS.items():
        assert thresholds["spec"][name] == spec == frozen["detectors"][name]["spec"]
        module, cls = spec.split(":")
        getattr(importlib.import_module(module), cls)
        assert float(repr(thresholds["tau"][name])) == thresholds["tau"][name]
    for path in (VAL_MANIFEST, VAL_LABELS, K.official_score_py()):
        assert path.exists(), path
    if require_absent and (OUT.exists() or (ROOT / "reports/validation_results.json").exists()):
        raise RuntimeError("validation outputs already exist; refusing to overwrite")
    return thresholds


def select(results):
    candidates = {n: r for n, r in results.items() if n != "null"}
    eligible = [n for n, r in candidates.items() if r["meets_far_target"]]
    if eligible:
        best = min(eligible, key=lambda n: (candidates[n]["latency_lines"]["mean"], n))
        return {"eligible": eligible, "selected": best, "note": "meets the empirical validation FAR target, then lowest mean latency"}
    front = []
    for n, r in sorted(candidates.items(), key=lambda kv: (kv[1]["false_alarm_rate_clean"], kv[1]["latency_lines"]["mean"])):
        if not front or r["latency_lines"]["mean"] < candidates[front[-1]]["latency_lines"]["mean"]:
            front.append(n)
    return {"eligible": [], "selected": None, "note": "no detector meets the empirical validation FAR target",
            "tradeoff_pareto_front": front}


def execute(thresholds):
    OUT.mkdir(parents=True)
    results, runtime = {}, {}
    for name, (label, spec, role, _, _) in K.DETECTORS.items():
        target = OUT / name
        started = time.perf_counter()
        official("run", "--detector", spec, "--manifest", VAL_MANIFEST, "--scans", VAL_INPUTS,
                 "--out", target, "--workers", 4)
        wall = time.perf_counter() - started
        run = json.loads((target / "run.json").read_text())
        report = json.loads(official("score", "--pred", target, "--labels", VAL_LABELS,
                                     "--tau", repr(thresholds["tau"][name]), "--per-scan"))
        results[name] = report
        runtime[name] = {"wall_seconds_4_workers": wall, "seconds_per_scan_mean": run["seconds_per_scan_mean"],
                         "causality_audit": run.get("causality_audit")}
        print(name, report["false_alarm_rate_clean"], report["latency_lines"], report["macro_f1"], flush=True)
    K.verify_frozen()  # nothing changed while running
    selection = select(results)
    K.dump(ROOT / "reports/validation_results.json", {
        "thresholds": thresholds["tau"], "primary_methodology": "policy", "fallback": "changeonly",
        "selection": selection, "runtime": runtime, "results": results,
        "note": "separate from the pooled train/validation calibration for the blind test"})
    lines = ["# Official validation (50 scans, frozen Stage 6 thresholds)", "",
             "| Detector | role | tau | FAR clean | meets target | latency mean | median | valid / premature / missed | macro-F1 | s / scan |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        o = r["trigger_outcomes_degraded"]
        lines.append(f"| {K.DETECTORS[name][0]} | {K.DETECTORS[name][2]} | {thresholds['tau'][name]:.6g} | "
                     f"{r['false_alarm_rate_clean']:.2f} | {r['meets_far_target']} | {r['latency_lines']['mean']:.1f} | "
                     f"{r['latency_lines']['median']:.1f} | {o['valid']} / {o['premature']} / {o['missed']} | "
                     f"{r['macro_f1']:.3f} | {runtime[name]['seconds_per_scan_mean']:.1f} |")
    lines += ["", "Per class: mean / median latency; F1 by class (" + ", ".join(CLASSES) + ")", ""]
    for name, r in results.items():
        cells = ", ".join(f"{CLASSES[int(c)]} {v['mean']:.0f} / {v['median']:.0f}"
                          for c, v in r["latency_lines_by_class"].items() if v["n"])
        lines.append(f"- {K.DETECTORS[name][0]}: {cells}; F1 {[round(v, 2) for v in r['f1_by_class']]}; "
                     f"confusion {r['confusion_true_by_predicted']}")
    lines += ["", f"Provisional selection: {json.dumps(selection)}",
              "The decision-aware BO policy remains the proposed methodology regardless of this ranking."]
    (ROOT / "reports/validation_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    thresholds = check()
    if args.dry_run:
        print(json.dumps({"dry_run": "ok", "detectors": list(thresholds["tau"]), "tau": thresholds["tau"],
                          "outputs": str(OUT)}, indent=1))
        return
    execute(thresholds)


if __name__ == "__main__":
    main()
