"""Run Stage 5B + geometric alarm (spm.geometric:GeometricFusionDetector) through the
official gated runner on the dev and fit scans, compare with cached inference (stored
policy outputs + G), score dev with the official CLI, and time it on one core.

Writes runs/stage6a/official_{dev,fit}/ and reports/stage6a_stream.json.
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
from spm import ROOT, data, geometric as GEO, stage2
from stage2_stream import official
from evaluation.harness import public_info

RUNS = ROOT / "runs/stage6a"
SPEC = "spm.geometric:GeometricFusionDetector"


def cached(split, scan_id):
    with np.load(ROOT / f"runs/stage5b/policy/{split}/{scan_id}.npz") as z:
        p, q = z["p_deg"], z["class_probs"]
    with np.load(RUNS / "g" / split / f"{scan_id}.npz") as z:
        g = z["G"]
    return GEO.run_cached(p, q, g)


def main():
    tau = json.loads((ROOT / "configs/stage6a_geometric.json").read_text())["tau_unchanged_stage5b"]
    results = json.loads((ROOT / "reports/stage6a_results.json").read_text())
    inputs, labels = data.input_entries(), data.label_entries("train")
    manifests = RUNS / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    out = {"detector": SPEC, "tau": tau, "runs": {}}
    for split in ("dev", "fit"):
        ids = stage2.split_ids(split)
        (manifests / f"inputs_{split}.json").write_text(json.dumps([inputs[s] for s in ids], indent=1))
        (manifests / f"labels_{split}.json").write_text(json.dumps([labels[s] for s in ids], indent=1))
        target = RUNS / f"official_{split}"
        if target.exists():
            shutil.rmtree(target)  # only ever this script's own output
        started = time.perf_counter()
        official("run", "--detector", SPEC, "--manifest", manifests / f"inputs_{split}.json",
                 "--scans", data.GATED_TRAIN, "--out", target, "--workers", 4)
        wall = time.perf_counter() - started
        different = []
        for s in ids:
            p, q = cached(split, s)
            with np.load(target / f"{s}.npz") as a:
                if not (np.array_equal(a["p_deg"], p) and np.array_equal(a["class_probs"], q)):
                    different.append(s)
        run = {"n_scans": len(ids), "scans_differing_from_cached": different, "wall_seconds_4_workers": wall}
        if split == "dev":
            report = json.loads(official("score", "--pred", target, "--labels", manifests / "labels_dev.json", "--tau", repr(tau)))
            mine = results["dev"]["methods"]["stage6a"]["unchanged_stage5b"]
            run["official_cli_matches"] = (report["latency_lines"]["mean"] == mine["latency_mean"]
                                           and report["latency_lines"]["median"] == mine["latency_median"]
                                           and report["macro_f1"] == mine["macro_f1"]
                                           and report["trigger_outcomes_degraded"] == {k: mine[k] for k in ("valid", "premature", "missed")})
        out["runs"][split] = run
        print(split, run, flush=True)

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    chosen = []
    for pitch in (1.0, 5.0):
        chosen += [s["id"] for s in stage2.scan_table("dev") if s["pitch"] == pitch][:2]
    timing, monitor_only = {"1nm": [], "5nm": []}, []
    for s in chosen:
        trace, retrace = data.load_scan(inputs[s])
        det = GEO.GeometricFusionDetector(public_info(inputs[s], trace.shape))
        started = time.perf_counter()
        for y, (a, b) in enumerate(zip(trace, retrace)):
            det.step(y, a, b)
        timing[f"{inputs[s]['pixel_size_nm']:g}nm"].append((time.perf_counter() - started) / len(trace) * 1000)
        mon = GEO.GeometricMonitor(inputs[s]["pixel_size_nm"])
        started = time.perf_counter()
        for a, b in zip(trace, retrace):
            mon.step(a, b)
        monitor_only.append((time.perf_counter() - started) / len(trace) * 1000)
    out["single_core_ms_per_row"] = {k: float(np.mean(v)) for k, v in timing.items()}
    out["geometric_monitor_only_ms_per_row"] = float(np.mean(monitor_only))
    out["timing_scans"], out["load_average"] = chosen, os.getloadavg()
    (ROOT / "reports/stage6a_stream.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("single_core_ms_per_row", "geometric_monitor_only_ms_per_row")}))


if __name__ == "__main__":
    main()
