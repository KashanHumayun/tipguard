"""Run the selected detector through the official prediction-gated runner on the
fit and development scans, compare with cached-feature inference, score dev with
the official CLI, and time the detector against the baseline on one core.

Writes runs/stage2/official_<split>/ and reports/stage2_stream.json.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, UPSTREAM, data, detector as D, stage2
from evaluation.baseline import BaselineDetector
from evaluation.harness import public_info

SCORE = UPSTREAM / "code/evaluation/score.py"


def official(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, str(SCORE), *map(str, args)], env=env,
                          capture_output=True, text=True, check=True)
    return done.stdout


def main():
    results = json.loads((ROOT / "reports/stage2_results.json").read_text())
    selected, tau = results["selected"], results["tau"][results["selected"]]
    inputs, labels = data.input_entries(), data.label_entries("train")
    manifests = stage2.RUNS / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    out = {"selected": selected, "splits": {}}
    for split in stage2.ALLOWED:
        ids = stage2.split_ids(split)
        manifest = manifests / f"inputs_{split}.json"
        manifest.write_text(json.dumps([inputs[s] for s in ids], indent=1))
        (manifests / f"labels_{split}.json").write_text(json.dumps([labels[s] for s in ids], indent=1))
        target = stage2.RUNS / f"official_{split}"
        if target.exists():
            shutil.rmtree(target)  # only ever this script's own output
        started = time.perf_counter()
        official("run", "--detector", "spm.detector:StatisticalDetector", "--manifest", manifest,
                 "--scans", data.GATED_TRAIN, "--out", target, "--workers", 4)
        wall = time.perf_counter() - started
        different = []
        for s in ids:
            with np.load(target / f"{s}.npz") as a, np.load(stage2.RUNS / selected / split / f"{s}.npz") as b:
                if not (np.array_equal(a["p_deg"], b["p_deg"])
                        and np.array_equal(a["class_probs"], b["class_probs"])):
                    different.append(s)
        run = json.loads((target / "run.json").read_text())
        report = json.loads(official("score", "--pred", target, "--labels",
                                     manifests / f"labels_{split}.json", "--tau", repr(tau)))
        mine = results["results"][selected][split]
        keys = ("false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded", "macro_f1")
        out["splits"][split] = {
            "n_scans": len(ids), "scans_differing_from_cached": different,
            "official_cli_matches": all(report[k] == mine[k] for k in keys),
            "wall_seconds_4_workers": wall,
            "seconds_per_scan_mean_4_workers": run["seconds_per_scan_mean"],
        }
        print(split, out["splits"][split])

    # one core, same scans, same process
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    timing = {"detector": [], "baseline": []}
    chosen = []
    for pitch in (1.0, 5.0):
        chosen += [s["id"] for s in stage2.scan_table("dev") if s["pitch"] == pitch][:2]
    for s in chosen:
        trace, retrace = data.load_scan(inputs[s])
        info = public_info(inputs[s], trace.shape)
        for name, factory in (("detector", D.StatisticalDetector), ("baseline", BaselineDetector)):
            model = factory(dict(info))
            started = time.perf_counter()
            for y, (a, b) in enumerate(zip(trace, retrace)):
                model.step(y, a, b)
            timing[name].append((inputs[s]["pixel_size_nm"], time.perf_counter() - started))
    out["single_core_ms_per_row"] = {
        name: {f"{p:g}nm": float(np.mean([t for q, t in rows if q == p]) / 1024 * 1000) for p in (1.0, 5.0)}
        for name, rows in timing.items()}
    out["timing_scans"] = chosen
    out["load_average"] = os.getloadavg()
    (ROOT / "reports/stage2_stream.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["single_core_ms_per_row"]), out["load_average"])


if __name__ == "__main__":
    main()
