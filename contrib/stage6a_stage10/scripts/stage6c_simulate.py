"""Stage 6C simulations with the official simulator (unchanged). Four workers.

  verify  bit-exact regeneration of degraded fit scans (all four classes, official tip
          sampler) and features.extract_scan = cached features
  pairs   48 matched clean/degraded pairs -> causal features (runs/stage6c/pairs/)
  banks   after freezing: re-record the Stage 6B optimisation bank and a fresh audit bank
          (spawn key 2) with GBDT A, change-only, CUSUM, augmented change-only and G

Provenance: reports/stage6c_pairs.json, reports/stage6c_bank_<name>.json.
"""

from concurrent.futures import ProcessPoolExecutor
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage6b_common as K
import stage6c_common as P
from stage6b_simulate import Recorder
from spm import ROOT, data, features, fusion as F, stage2, supervised as S
from simulator import surfaces, tips, twin

sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def simulate_pair(p):
    surface = surfaces.generate_surface(p["family"], seed=p["surface_seed"], pixel_size_nm=p["pixel_size_nm"])
    schedule, meta = tips.sample_tip_schedule(p["kind"], seed=p["tip_seed"], pixel_size_nm=p["pixel_size_nm"])
    conf = twin.Confounders(**p["confounders"])
    kw = dict(seed=p["noise_seed"], confounders=conf, line_rate_hz=p["line_rate_hz"])
    clean = twin.simulate_scan(surface, [tips.TipState()] * 1024, p["pixel_size_nm"], **kw)
    degraded = twin.simulate_scan(surface, schedule, p["pixel_size_nm"], **kw)
    return surface, clean, degraded, meta


def pair_job(p):
    started = time.perf_counter()
    surface, clean, degraded, meta = simulate_pair(p)
    onset = meta["onset_line"]
    fc, _ = features.extract_scan(clean["height_trace"], clean["height_retrace"], p["pixel_size_nm"])
    fd, _ = features.extract_scan(degraded["height_trace"], degraded["height_retrace"], p["pixel_size_nm"])
    target = P.RUNS / "pairs"
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / f"{p['pair_id']}.npz", clean=fc, degraded=fd, onset=onset)
    pre = slice(0, onset)
    return {"pair_id": p["pair_id"], "onset_line": onset, "tip_params": meta["tip_params"],
            "surface_sha256": sha(surface), "clean_trace_sha256": sha(clean["height_trace"]),
            "degraded_trace_sha256": sha(degraded["height_trace"]),
            "pre_onset_rows_identical": bool(np.array_equal(clean["height_trace"][pre], degraded["height_trace"][pre])
                                             and np.array_equal(clean["height_retrace"][pre], degraded["height_retrace"][pre])),
            "pre_onset_features_identical": bool(np.array_equal(fc[pre], fd[pre], equal_nan=True)),
            "post_onset_rows_differ": int(np.sum(np.any(clean["height_trace"][onset:] != degraded["height_trace"][onset:], axis=1))),
            "max_post_onset_change_nm": float(np.abs(degraded["ideal"][onset:] - clean["ideal"][onset:]).max()),
            "seconds": time.perf_counter() - started}


def verify():
    labels, inputs = data.label_entries("train"), data.input_entries()
    out = []
    for s in stage2.split_ids("fit") + stage2.split_ids("dev"):
        e = labels[s]
        if e["sample_source"] != "analytic" or e["degradation_class"] == 0:
            continue
        kind = tips.CLASSES[e["degradation_class"]]
        sched, meta = tips.sample_tip_schedule(kind, seed=e["tip_seed"], pixel_size_nm=e["pixel_size_nm"])
        surf = surfaces.generate_surface(e["sample_category"], seed=e["surface_seed"], pixel_size_nm=e["pixel_size_nm"])
        sc = twin.simulate_scan(surf, sched, e["pixel_size_nm"], seed=e["seed"],
                                confounders=twin.Confounders(**e["confounders"]), line_rate_hz=e["line_rate_hz"])
        tr, rt = data.load_scan(inputs[s])
        diff = max(float(np.abs(tr - sc["height_trace"]).max()), float(np.abs(rt - sc["height_retrace"]).max()))
        out.append({"scan_id": s, "class": e["degradation_class"], "onset_matches": meta["onset_line"] == e["onset_line"],
                    "identical": bool(np.array_equal(tr, sc["height_trace"]) and np.array_equal(rt, sc["height_retrace"])),
                    "max_abs_difference_nm": diff})
    s = stage2.split_ids("fit")[0]
    tr, rt = data.load_scan(inputs[s])
    f, b = features.extract_scan(tr, rt, labels[s]["pixel_size_nm"])
    cb, cf = stage2.cached(s)
    res = {"degraded_regeneration": out, "all_identical": all(r["identical"] and r["onset_matches"] for r in out),
           "n_bit_identical": sum(r["identical"] for r in out),
           "all_within_1e-9_nm": all(r["max_abs_difference_nm"] <= 1e-9 and r["onset_matches"] for r in out),
           "classes_covered": sorted({r["class"] for r in out}),
           "extract_scan_equals_cache": {"scan_id": s, "features": bool(np.array_equal(f, cf, equal_nan=True)),
                                         "base": bool(np.array_equal(b, cb, equal_nan=True))}}
    K.dump(ROOT / "reports/stage6c_sim_verification.json", res)
    print(len(out), "degraded analytic fit/dev scans; bit-identical:", res["n_bit_identical"], "within 1e-9 nm:",
          res["all_within_1e-9_nm"], res["classes_covered"],
          res["extract_scan_equals_cache"])


def run_pairs():
    design = P.pair_design()
    started = time.time()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(pair_job, design))
    labels = data.label_entries("train")
    ids = stage2.split_ids("fit") + stage2.split_ids("dev")
    official_seeds = {int(labels[s][k]) for s in ids for k in ("seed", "surface_seed", "tip_seed")}
    official_surfaces = {labels[s]["surface_sha256"] for s in ids}
    seeds = [x for p in design for x in (p["surface_seed"], p["noise_seed"], p["tip_seed"])]
    other = set()
    for b in ("optimisation", "audit"):
        other |= {r["surface_sha256"] for r in json.loads((ROOT / f"reports/stage6b_sim_{b}.json").read_text())["results"]}
        seeds_b = [x for s in K.design(b) for x in (s["surface_seed"], s["noise_seed"])]
        official_seeds |= set(seeds_b)  # also no reuse of Stage 6B bank seeds
    surf = [r["surface_sha256"] for r in rows]
    prov = {"entropy": K.SIM_ENTROPY, "spawn_key": P.PAIR_KEY, "design": design, "results": rows,
            "seconds": time.time() - started, "numpy": np.__version__,
            "all_pre_onset_rows_identical": all(r["pre_onset_rows_identical"] for r in rows),
            "all_pre_onset_features_identical": all(r["pre_onset_features_identical"] for r in rows),
            "all_post_onset_differ": all(r["post_onset_rows_differ"] > 0 for r in rows),
            "seeds_distinct": len(set(seeds)) == len(seeds), "seed_collisions": len(set(seeds) & official_seeds),
            "unique_surfaces": len(set(surf)) == len(surf),
            "surfaces_equal_to_fit_dev": len(set(surf) & official_surfaces),
            "surfaces_shared_with_stage6b_banks": len(set(surf) & other)}
    K.dump(ROOT / "reports/stage6c_pairs.json", prov)
    print({k: v for k, v in prov.items() if k not in ("design", "results")})


class Recorder4(Recorder):
    """Stage 6B recorder + the augmented change-only model (persistence 1)."""

    def __init__(self, scan_info):
        super().__init__(scan_info)
        self.aug = S.TreeModel.load(P.MODEL)
        self.pa, self.qa = [], []

    def step(self, y, row_trace, row_retrace):
        super().step(y, row_trace, row_retrace)
        if y < F.WARMUP_ROWS:
            self.pa.append(0.0)
            self.qa.append(F.CLEAN_OUTPUT)
            return
        # same vector the parent just used: the extractor's last output
        p, q = S.combine(self.aug.probabilities(self._vector)[None, :])
        self.pa.append(p)
        self.qa.append(q)


def record4(trace, retrace, info):
    rec = Recorder4(info)
    orig = rec.extractor.step

    def step(a, b):  # keep the feature vector of the row for the augmented model
        v = orig(a, b)
        rec._vector = v
        return v
    rec.extractor.step = step
    for y, (a, b) in enumerate(zip(trace, retrace)):
        rec.step(y, a, b)
    p = np.array(rec.p, dtype=np.float64).T
    q = np.transpose(np.array(rec.q, dtype=np.float64), (1, 0, 2))
    return p, q, np.array(rec.g), np.array(rec.pa), np.array(rec.qa)


def bank_job(args):
    name, spec = args
    surface = surfaces.generate_surface(spec["family"], seed=spec["surface_seed"], pixel_size_nm=spec["pixel_size_nm"])
    scan = twin.simulate_scan(surface, [tips.TipState()] * 1024, spec["pixel_size_nm"], seed=spec["noise_seed"],
                              confounders=twin.Confounders(**spec["confounders"]), line_rate_hz=spec["line_rate_hz"])
    p, q, g, pa, qa = record4(scan["height_trace"], scan["height_retrace"], K.sim_info(spec))
    target = P.RUNS / "sim" / name
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / f"{spec['scan_id']}.npz", p=p, q=q, G=g, p_aug=pa, q_aug=qa)
    return {"scan_id": spec["scan_id"], "surface_sha256": sha(surface), "trace_sha256": sha(scan["height_trace"]),
            "retrace_sha256": sha(scan["height_retrace"]), "max_G": float(g[1:].max())}


def run_banks():
    if not P.FROZEN.exists():
        raise SystemExit("banks are scored only after the Stage 6C candidate is frozen")
    for name, make in P.BANKS.items():
        design = make()
        started = time.time()
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(bank_job, [(name, s) for s in design]))
        prov = {"bank": name, "design": design, "results": rows, "seconds": time.time() - started,
                "unique_surfaces": len({r["surface_sha256"] for r in rows}) == len(rows)}
        if name == "optimisation":  # regenerated bit-exactly, base outputs identical to Stage 6B
            old = json.loads((ROOT / "reports/stage6b_sim_optimisation.json").read_text())["results"]
            prov["regenerated_bit_exact"] = all(a["trace_sha256"] == b["trace_sha256"] and a["retrace_sha256"] == b["retrace_sha256"]
                                                for a, b in zip(rows, old))
            same = True
            for s in design:
                with np.load(P.RUNS / "sim" / name / f"{s['scan_id']}.npz") as a, \
                        np.load(K.RUNS / "sim/optimisation" / f"{s['scan_id']}.npz") as b:
                    same &= bool(np.array_equal(a["p"], b["p"]) and np.array_equal(a["G"], b["G"]))
            prov["stage6b_base_outputs_identical"] = same
        else:
            labels = data.label_entries("train")
            ids = stage2.split_ids("fit") + stage2.split_ids("dev")
            surf = {r["surface_sha256"] for r in rows}
            prior = set()
            for f in ("reports/stage6b_sim_optimisation.json", "reports/stage6b_sim_audit.json", "reports/stage6c_pairs.json"):
                prior |= {r["surface_sha256"] for r in json.loads((ROOT / f).read_text())["results"]}
            prov["surfaces_equal_to_fit_dev"] = len(surf & {labels[s]["surface_sha256"] for s in ids})
            prov["surfaces_shared_with_earlier_banks_or_pairs"] = len(surf & prior)
        K.dump(ROOT / f"reports/stage6c_bank_{name}.json", prov)
        print(name, {k: v for k, v in prov.items() if k not in ("design", "results")}, flush=True)


if __name__ == "__main__":
    {"verify": verify, "pairs": run_pairs, "banks": run_banks}[sys.argv[1]]()
