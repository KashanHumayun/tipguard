"""Run the Stage 5 candidates through the official gated runner on the fit and dev
scans, compare with cached inference, score with the official CLI, and time them
on one core. The streamed candidate (stage5_selection.json) is the one the frozen
rule names; the other is run too, as a check of its causal implementation.

Fit scans are compared with in-sample cached predictions (full model).
Writes runs/stage5/official_<name>_<split>/ and reports/stage5_stream.json.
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
from spm import ROOT, changeonly as A, data, local as L, stage2, supervised as S
from stage2_stream import official
from evaluation.harness import public_info

RUNS = ROOT / "runs/stage5"
DETECTORS = {"changeonly": ("spm.changeonly:ChangeOnlyDetector", A.ChangeOnlyDetector),
             "local": ("spm.local:LocalDetector", L.LocalDetector)}


def main():
    selection = json.loads((ROOT / "reports/stage5_selection.json").read_text())
    results = json.loads((ROOT / "reports/stage5_results.json").read_text())
    inputs, labels = data.input_entries(), data.label_entries("train")
    manifests = RUNS / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    out = {"streamed_candidate": selection["streamed_candidate"], "interpreter": sys.executable, "runs": {}}
    for split in stage2.ALLOWED:
        ids = stage2.split_ids(split)
        (manifests / f"inputs_{split}.json").write_text(json.dumps([inputs[s] for s in ids], indent=1))
        (manifests / f"labels_{split}.json").write_text(json.dumps([labels[s] for s in ids], indent=1))
    for name, (spec, _) in DETECTORS.items():
        tau = json.loads((ROOT / f"configs/stage5_{name}.json").read_text())["tau"]
        for split in stage2.ALLOWED:
            ids = stage2.split_ids(split)
            target = RUNS / f"official_{name}_{split}"
            if target.exists():
                shutil.rmtree(target)  # only ever this script's own output
            started = time.perf_counter()
            official("run", "--detector", spec, "--manifest", manifests / f"inputs_{split}.json",
                     "--scans", data.GATED_TRAIN, "--out", target, "--workers", 4)
            wall = time.perf_counter() - started
            cached = RUNS / name / ("fit" if split == "fit" else "dev")
            different = []
            for s in ids:
                with np.load(target / f"{s}.npz") as a, np.load(cached / f"{s}.npz") as b:
                    if not (np.array_equal(a["p_deg"], b["p_deg"])
                            and np.array_equal(a["class_probs"], b["class_probs"])):
                        different.append(s)
            report = json.loads(official("score", "--pred", target, "--labels",
                                         manifests / f"labels_{split}.json", "--tau", repr(tau)))
            run = {"n_scans": len(ids), "scans_differing_from_cached": different, "wall_seconds_4_workers": wall}
            if split == "dev":
                mine = results["results"][name]["dev"]
                keys = ("false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded", "macro_f1")
                run["official_cli_matches"] = all(report[k] == mine[k] for k in keys)
            out["runs"][f"{name}_{split}"] = run
            print(name, split, run)

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})  # one core
    chosen = []
    for pitch in (1.0, 5.0):
        chosen += [s["id"] for s in stage2.scan_table("dev") if s["pitch"] == pitch][:2]
    timing = {m: {"1nm": [], "5nm": []} for m in DETECTORS}
    scoring_only = {m: [] for m in DETECTORS}
    trees = S.TreeModel.load(ROOT / "models/stage5_changeonly.npz")
    local = L.load_params(ROOT / "configs/stage5_local.json")
    for s in chosen:
        trace, retrace = data.load_scan(inputs[s])
        for name, (_, factory) in DETECTORS.items():
            detector = factory(public_info(inputs[s], trace.shape))
            started = time.perf_counter()
            for y, (a, b) in enumerate(zip(trace, retrace)):
                detector.step(y, a, b)
            timing[name][f"{inputs[s]['pixel_size_nm']:g}nm"].append(
                (time.perf_counter() - started) / len(trace) * 1000)
        base, matrix = stage2.cached(s)
        started = time.perf_counter()
        S.run_cached(trees, matrix)
        scoring_only["changeonly"].append((time.perf_counter() - started) / len(trace) * 1000)
        started = time.perf_counter()
        L.run_cached(local, inputs[s]["pixel_size_nm"], base)
        scoring_only["local"].append((time.perf_counter() - started) / len(trace) * 1000)
    out["single_core_ms_per_row"] = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in timing.items()}
    out["scoring_only_ms_per_row"] = {m: float(np.mean(v)) for m, v in scoring_only.items()}
    out["timing_scans"], out["load_average"] = chosen, os.getloadavg()
    (ROOT / "reports/stage5_stream.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("single_core_ms_per_row", "scoring_only_ms_per_row", "load_average")}))


if __name__ == "__main__":
    main()
