"""Stage 6B fresh clean simulations with the official simulator (unchanged).

  verify        bit-exact regeneration of every analytic clean fit/dev scan from its manifest
                metadata; recorder check against stored dev base predictions; seed independence
  optimisation  simulate the 120-scan optimisation bank and record base outputs + G
  audit         the 120-scan audit bank (refused until configs/stage6b_frozen.json exists)

Raw scans are not stored (2 GB); each is regenerated bit-exactly from its provenance
(reports/stage6b_sim_<bank>.json records the design and the sha256 of both channels).
Base outputs are recorded with the full-fit detectors through the detector's own
row-by-row code (FusionDetector components). Four workers.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6b_common as K
from spm import ROOT, data, detector as D, fusion as F, geometric as GEO, stage2, supervised as S
from simulator import surfaces, tips, twin


class Recorder(F.FusionDetector):
    """FusionDetector.step, keeping the three base outputs of every row."""

    def __init__(self, scan_info):
        super().__init__(scan_info)
        self.monitor = GEO.GeometricMonitor(float(scan_info["pixel_size_nm"]))
        self.p, self.q, self.g = [], [], []

    def step(self, y, row_trace, row_retrace):
        if y != self.rows:
            raise ValueError("rows must arrive in order, once each")
        self.rows += 1
        self.g.append(self.monitor.step(row_trace, row_retrace))
        vector = self.extractor.step(row_trace, row_retrace)
        cusum = self.cusum.outputs(*self.cusum.step(D.channel_values(self.extractor.base.astype(np.float32), vector)))
        if y < F.WARMUP_ROWS:
            self.p.append([0.0] * 3)
            self.q.append([F.CLEAN_OUTPUT] * 3)
            return
        outs = []
        for name in F.TREES:
            self.windows[name].append(self.trees[name].probabilities(vector))
            outs.append(S.combine(np.stack(self.windows[name])))
        outs.append(cusum)
        self.p.append([o[0] for o in outs])
        self.q.append([o[1] for o in outs])


def record(trace, retrace, info):
    rec = Recorder(info)
    for y, (a, b) in enumerate(zip(trace, retrace)):
        rec.step(y, a, b)
    p = np.array(rec.p, dtype=np.float64).T          # (3, rows)
    q = np.transpose(np.array(rec.q, dtype=np.float64), (1, 0, 2))  # (3, rows, 5)
    return p, q, np.array(rec.g)


def simulate(spec):
    surface = surfaces.generate_surface(spec["family"], seed=spec["surface_seed"], pixel_size_nm=spec["pixel_size_nm"])
    scan = twin.simulate_scan(surface, [tips.TipState()] * surface.shape[0], spec["pixel_size_nm"],
                              seed=spec["noise_seed"], confounders=twin.Confounders(**spec["confounders"]),
                              line_rate_hz=spec["line_rate_hz"])
    return surface, scan


def job(spec):
    started = time.perf_counter()
    surface, scan = simulate(spec)
    trace, retrace = scan["height_trace"], scan["height_retrace"]
    p, q, g = record(trace, retrace, K.sim_info(spec))
    target = K.RUNS / "sim" / spec["bank"]
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / f"{spec['scan_id']}.npz", p=p, q=q, G=g)
    sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    return {"scan_id": spec["scan_id"], "surface_sha256": sha(surface), "trace_sha256": sha(trace),
            "retrace_sha256": sha(retrace), "ideal_relief_nm": float(np.ptp(scan["ideal"])),
            "max_G": float(g[1:].max()), "seconds": time.perf_counter() - started}


def verify():
    labels, inputs = data.label_entries("train"), data.input_entries()
    ids = stage2.split_ids("fit") + stage2.split_ids("dev")
    regen = []
    for s in ids:
        e = labels[s]
        if e["sample_source"] != "analytic" or e["degradation_class"] != 0:
            continue
        surface = surfaces.generate_surface(e["sample_category"], seed=e["surface_seed"], pixel_size_nm=e["pixel_size_nm"])
        scan = twin.simulate_scan(surface, [tips.TipState()] * 1024, e["pixel_size_nm"], seed=e["seed"],
                                  confounders=twin.Confounders(**e["confounders"]), line_rate_hz=e["line_rate_hz"])
        tr, rt = data.load_scan(inputs[s])
        regen.append({"scan_id": s, "category": e["sample_category"], "pitch": e["pixel_size_nm"],
                      "surface_sha256_matches": hashlib.sha256(surface.tobytes()).hexdigest() == e["surface_sha256"],
                      "trace_identical": bool(np.array_equal(tr, scan["height_trace"])),
                      "retrace_identical": bool(np.array_equal(rt, scan["height_retrace"]))})
    # recorder = the stored full-model dev base predictions (rows >= warm-up)
    recorder = []
    for s in stage2.split_ids("dev")[:3]:
        tr, rt = data.load_scan(inputs[s])
        p, q, g = record(tr, rt, inputs[s])
        same = True
        for j, b in enumerate(F.BASES):
            with np.load(ROOT / K.B.SPEC["base_detectors"][b]["dev"] / f"{s}.npz") as z:
                same &= bool(np.array_equal(z["p_deg"][F.WARMUP_ROWS:], p[j, F.WARMUP_ROWS:])
                             and np.array_equal(z["class_probs"][F.WARMUP_ROWS:], q[j, F.WARMUP_ROWS:]))
        with np.load(ROOT / "runs/stage6a/g/dev" / f"{s}.npz") as z:
            same &= bool(np.array_equal(z["G"], g))
        recorder.append({"scan_id": s, "identical": same})
    # seed independence
    official_seeds = {int(labels[s][k]) for s in ids for k in ("seed", "surface_seed", "tip_seed")}
    official_surfaces = {labels[s]["surface_sha256"] for s in ids if labels[s].get("surface_sha256")}
    specs = K.design("optimisation") + K.design("audit")
    seeds = [x for s in specs for x in (s["surface_seed"], s["noise_seed"])]
    out = {"regeneration": regen, "all_regenerated_bit_exact": all(r["trace_identical"] and r["retrace_identical"]
                                                                   and r["surface_sha256_matches"] for r in regen),
           "recorder_vs_stored_dev_base_predictions": recorder,
           "seeds": {"n_sim_seeds": len(seeds), "all_distinct": len(set(seeds)) == len(seeds),
                     "collisions_with_fit_dev_manifest_seeds": len(set(seeds) & official_seeds)},
           "official_surface_hashes_fit_dev": len(official_surfaces)}
    K.dump(ROOT / "reports/stage6b_sim_verification.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "regeneration"}, indent=1))
    print(len(regen), "analytic clean scans regenerated; all bit-exact:", out["all_regenerated_bit_exact"])


def run_bank(bank):
    if bank == "audit" and not K.FROZEN.exists():
        raise SystemExit("audit bank is generated only after the comparators are frozen")
    specs = K.design(bank)
    started = time.time()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(job, specs))
    surfaces_seen = [r["surface_sha256"] for r in rows]
    labels = data.label_entries("train")
    official = {labels[s]["surface_sha256"] for s in stage2.split_ids("fit") + stage2.split_ids("dev")
                if labels[s].get("surface_sha256")}
    prov = {"bank": bank, "entropy": K.SIM_ENTROPY, "spawn_key": K.BANKS[bank],
            "simulator": "upstream/code/simulator (generate_surface, simulate_scan), unchanged",
            "design": specs, "results": rows, "seconds": time.time() - started,
            "unique_surfaces": len(set(surfaces_seen)) == len(surfaces_seen),
            "surfaces_equal_to_fit_dev": len(set(surfaces_seen) & official),
            "max_G_over_bank": max(r["max_G"] for r in rows),
            "numpy": np.__version__}
    if bank == "audit":
        other = json.loads((ROOT / "reports/stage6b_sim_optimisation.json").read_text())
        prov["surfaces_shared_with_optimisation_bank"] = len(set(surfaces_seen) & {r["surface_sha256"] for r in other["results"]})
    K.dump(ROOT / f"reports/stage6b_sim_{bank}.json", prov)
    print(bank, len(rows), f"{prov['seconds']:.0f} s", "unique", prov["unique_surfaces"],
          "max G", round(prov["max_G_over_bank"], 3))


if __name__ == "__main__":
    {"verify": verify, "optimisation": lambda: run_bank("optimisation"), "audit": lambda: run_bank("audit")}[sys.argv[1]]()
