"""Run the selected supervised detector through the official gated runner on the
fit and dev scans, compare with cached inference, score with the official CLI
and time it on one core. Run with the OFFICIAL environment (no scikit-learn).

Writes runs/stage3/official_<split>/ and reports/stage3_stream.json.
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spm import ROOT, data, detector as D, features, stage2, supervised as S
from stage2_stream import official
from evaluation.baseline import BaselineDetector
from evaluation.harness import public_info

RUNS = ROOT / "runs/stage3"


def main():
    config = S.load_config()
    selected = config["name"]
    results = json.loads((ROOT / "reports/stage3_results.json").read_text())
    inputs, labels = data.input_entries(), data.label_entries("train")
    manifests = RUNS / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    out = {"selected": selected, "interpreter": sys.executable,
           "scikit_learn_available": importlib.util.find_spec("sklearn") is not None, "splits": {}}
    for split in stage2.ALLOWED:
        ids = stage2.split_ids(split)
        manifest = manifests / f"inputs_{split}.json"
        manifest.write_text(json.dumps([inputs[s] for s in ids], indent=1))
        (manifests / f"labels_{split}.json").write_text(json.dumps([labels[s] for s in ids], indent=1))
        target = RUNS / f"official_{split}"
        if target.exists():
            shutil.rmtree(target)  # only ever this script's own output
        started = time.perf_counter()
        official("run", "--detector", "spm.supervised:SupervisedDetector", "--manifest", manifest,
                 "--scans", data.GATED_TRAIN, "--out", target, "--workers", 4)
        wall = time.perf_counter() - started
        different = []
        for s in ids:
            with np.load(target / f"{s}.npz") as a, np.load(RUNS / selected / split / f"{s}.npz") as b:
                if not (np.array_equal(a["p_deg"], b["p_deg"])
                        and np.array_equal(a["class_probs"], b["class_probs"])):
                    different.append(s)
        report = json.loads(official("score", "--pred", target, "--labels",
                                     manifests / f"labels_{split}.json", "--tau", repr(config["tau"])))
        mine = results["results"][selected][split]
        keys = ("false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded", "macro_f1")
        out["splits"][split] = {
            "n_scans": len(ids), "scans_differing_from_cached": different,
            "official_cli_matches": all(report[k] == mine[k] for k in keys),
            "wall_seconds_4_workers": wall}
        print(split, out["splits"][split])

    # one core, same scans, same process
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    chosen = []
    for pitch in (1.0, 5.0):
        chosen += [s["id"] for s in stage2.scan_table("dev") if s["pitch"] == pitch][:2]
    methods = {"supervised": S.SupervisedDetector, "cusum": D.StatisticalDetector,
               "baseline": BaselineDetector}
    timing = {m: {"1nm": [], "5nm": []} for m in methods}
    model = S.TreeModel.load(ROOT / config["model_file"])
    trees = []
    for s in chosen:
        trace, retrace = data.load_scan(inputs[s])
        info = public_info(inputs[s], trace.shape)
        key = f"{inputs[s]['pixel_size_nm']:g}nm"
        for name, factory in methods.items():
            detector = factory(dict(info))
            started = time.perf_counter()
            for y, (a, b) in enumerate(zip(trace, retrace)):
                detector.step(y, a, b)
            timing[name][key].append((time.perf_counter() - started) / len(trace) * 1000)
        matrix = stage2.cached(s)[1][S.WARMUP_ROWS:]
        started = time.perf_counter()
        for row in matrix:
            model.probabilities(row)
        trees.append((time.perf_counter() - started) / len(matrix) * 1000)
    out["single_core_ms_per_row"] = {m: {k: float(np.mean(v)) for k, v in d.items()}
                                     for m, d in timing.items()}
    out["tree_evaluation_ms_per_row"] = float(np.mean(trees))
    out["timing_scans"] = chosen
    out["load_average"] = os.getloadavg()
    (ROOT / "reports/stage3_stream.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("single_core_ms_per_row", "tree_evaluation_ms_per_row",
                                          "load_average", "scikit_learn_available")}))


if __name__ == "__main__":
    main()
