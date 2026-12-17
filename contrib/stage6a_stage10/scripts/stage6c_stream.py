"""Run spm.augmented:AugmentedGeometricDetector through the official gated runner on the
dev scans, compare with cached inference, score with the official CLI, check streaming on
regenerated simulations and time it. Writes runs/stage6c/official_dev/ and
reports/stage6c_stream.json.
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
import stage6b_common as K
import stage6c_common as P
from stage2_stream import official
from stage6b_simulate import simulate
from spm import ROOT, augmented as AG, data, stage2

SPEC = "spm.augmented:AugmentedGeometricDetector"


def main():
    results = json.loads((ROOT / "reports/stage6c_results.json").read_text())
    frozen = json.loads(P.FROZEN.read_text())
    tau = frozen["stage6c"]["tau_1"]
    inputs, labels = data.input_entries(), data.label_entries("train")
    ids = stage2.split_ids("dev")
    man = P.RUNS / "manifests"
    man.mkdir(parents=True, exist_ok=True)
    (man / "inputs_dev.json").write_text(json.dumps([inputs[s] for s in ids], indent=1))
    (man / "labels_dev.json").write_text(json.dumps([labels[s] for s in ids], indent=1))
    target = P.RUNS / "official_dev"
    if target.exists():
        shutil.rmtree(target)  # only ever this script's own output
    started = time.perf_counter()
    official("run", "--detector", SPEC, "--manifest", man / "inputs_dev.json", "--scans", data.GATED_TRAIN,
             "--out", target, "--workers", 4)
    wall = time.perf_counter() - started
    differing = []
    for s in ids:
        with np.load(target / f"{s}.npz") as a, np.load(P.RUNS / "fused/stage6c/dev" / f"{s}.npz") as c:
            if not (np.array_equal(a["p_deg"], c["p_deg"]) and np.allclose(a["class_probs"][-1], c["final_class_probs"], atol=1e-15)):
                differing.append(s)
    report = json.loads(official("score", "--pred", target, "--labels", man / "labels_dev.json", "--tau", repr(tau)))
    mine = results["methods"]["stage6c"]["dev"]["tau_1"]
    cli = (report["latency_lines"]["mean"] == mine["latency_mean"] and report["macro_f1"] == mine["macro_f1"]
           and report["trigger_outcomes_degraded"] == {k: mine[k] for k in ("valid", "premature", "missed")})
    sims = []
    peaks = results["methods"]["stage6c"]["audit2"]["_peaks"]
    design = P.BANKS["audit2"]()
    for i in (0, 10):
        _, scan = simulate(design[i])
        det = AG.AugmentedGeometricDetector(K.sim_info(design[i]))
        p = np.array([det.step(y, a, b)[0] for y, (a, b) in enumerate(zip(scan["height_trace"], scan["height_retrace"]))])
        sims.append({"scan_id": design[i]["scan_id"], "peak_identical": float(p.max()) == peaks[i]})
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    timing = {}
    for s in ids[:4]:
        tr, rt = data.load_scan(inputs[s])
        det = AG.AugmentedGeometricDetector(inputs[s])
        t = time.perf_counter()
        for y, (a, b) in enumerate(zip(tr, rt)):
            det.step(y, a, b)
        timing.setdefault(f"{inputs[s]['pixel_size_nm']:g}nm", []).append((time.perf_counter() - t) / len(tr) * 1000)
    out = {"detector": SPEC, "tau": tau, "dev_scans": len(ids), "dev_differing_from_cached": differing,
           "official_cli_matches": cli, "wall_seconds_4_workers": wall, "simulation_streaming": sims,
           "single_core_ms_per_row": {k: float(np.mean(v)) for k, v in timing.items()}}
    K.dump(ROOT / "reports/stage6c_stream.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
