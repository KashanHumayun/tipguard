"""Run the frozen Stage 5B policy (spm.fusion:FusionDetector) through the official gated
runner on the dev scans (and the fit scans, as a second causality / consistency check
against in-sample cached predictions), compare with cached inference, score dev with
the official CLI, and time it on one core.

Writes runs/stage5b/official_policy_{dev,fit}/ and reports/stage5b_stream.json.
"""

import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, data, fusion as F, stage2
from stage2_stream import official
from evaluation.harness import public_info

RUNS = ROOT / "runs/stage5b"
SPEC = "spm.fusion:FusionDetector"


def main():
    config = F.load_config()
    results = json.loads((ROOT / "reports/stage5b_results.json").read_text())
    inputs, labels = data.input_entries(), data.label_entries("train")
    manifests = RUNS / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    out = {"detector": SPEC, "interpreter": sys.executable, "tau": config["tau"], "runs": {}}
    for split in ("dev", "fit"):
        ids = stage2.split_ids(split)
        (manifests / f"inputs_{split}.json").write_text(json.dumps([inputs[s] for s in ids], indent=1))
        (manifests / f"labels_{split}.json").write_text(json.dumps([labels[s] for s in ids], indent=1))
        target = RUNS / f"official_policy_{split}"
        if target.exists():
            shutil.rmtree(target)  # only ever this script's own output
        started = time.perf_counter()
        official("run", "--detector", SPEC, "--manifest", manifests / f"inputs_{split}.json",
                 "--scans", data.GATED_TRAIN, "--out", target, "--workers", 4)
        wall = time.perf_counter() - started
        different, max_abs = [], 0.0
        for s in ids:
            with np.load(target / f"{s}.npz") as a, np.load(RUNS / "policy" / split / f"{s}.npz") as b:
                max_abs = max(max_abs, float(np.abs(a["p_deg"] - b["p_deg"]).max()),
                              float(np.abs(a["class_probs"] - b["class_probs"]).max()))
                if not (np.array_equal(a["p_deg"], b["p_deg"]) and np.array_equal(a["class_probs"], b["class_probs"])):
                    different.append(s)
        run = {"n_scans": len(ids), "scans_differing_from_cached": different, "max_abs_difference": max_abs,
               "wall_seconds_4_workers": wall}
        if split == "dev":
            report = json.loads(official("score", "--pred", target, "--labels", manifests / "labels_dev.json",
                                         "--tau", repr(config["tau"])))
            mine = results["results"]["policy"]["dev"]
            keys = ("false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded", "macro_f1",
                    "confusion_true_by_predicted")
            run["official_cli_matches"] = all(report[k] == mine[k] for k in keys)
            run["official_cli"] = {k: report[k] for k in keys}
        out["runs"][split] = run
        print(split, {k: v for k, v in run.items() if k != "official_cli"}, flush=True)

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})  # one core
    chosen = []
    for pitch in (1.0, 5.0):
        chosen += [s["id"] for s in stage2.scan_table("dev") if s["pitch"] == pitch][:2]
    timing = {"1nm": [], "5nm": []}
    fusion_only = []
    for s in chosen:
        trace, retrace = data.load_scan(inputs[s])
        detector = F.FusionDetector(public_info(inputs[s], trace.shape))
        started = time.perf_counter()
        for y, (a, b) in enumerate(zip(trace, retrace)):
            detector.step(y, a, b)
        timing[f"{inputs[s]['pixel_size_nm']:g}nm"].append((time.perf_counter() - started) / len(trace) * 1000)
        bases = []
        for b in F.BASES:
            with np.load(ROOT / json.loads((ROOT / "configs/stage5b_spec.json").read_text())["base_detectors"][b]["dev"]
                         / f"{s}.npz") as z:
                bases.append((z["p_deg"], z["class_probs"]))
        started = time.perf_counter()
        F.run_cached(config, bases)
        fusion_only.append((time.perf_counter() - started) / len(trace) * 1000)
    out["single_core_ms_per_row"] = {k: float(np.mean(v)) for k, v in timing.items()}
    out["fusion_layer_only_ms_per_row"] = float(np.mean(fusion_only))
    out["timing_scans"], out["load_average"] = chosen, os.getloadavg()
    (ROOT / "reports/stage5b_stream.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("single_core_ms_per_row", "fusion_layer_only_ms_per_row", "load_average")}))


if __name__ == "__main__":
    main()
