"""Audit 2: official decoy-row causality audit on every detector-like component in src/.

Each component is wrapped in the official step() contract and passed to
evaluation.harness.run_scan + audit_causality (decoy future rows at several cuts).
Positive control: official PeekingDetector with leak=True MUST raise CausalityError.
Run: PYTHONPATH=. .venv/bin/python experiments/exp08_audit/causality_audit.py
"""
import importlib, inspect, json, pkgutil, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src import paths
from src.preprocessing.decode_cache import labels, load_scan

paths.use_official_code()
from evaluation import harness  # noqa: E402

CFG = json.loads((paths.PROJECT_ROOT / "experiments/exp08_audit/config.json").read_text())
CUTS = CFG["causality"]["cuts"]
SEED = CFG["causality"]["decoy_seed"]


def _probs(p):
    q = np.full(5, p / 4.0); q[0] = 1.0 - p
    return q


class WrapBoundCusum:
    def __init__(self, info):
        from evaluation.baseline import apparent_log_radius
        from src.features.tip_bounds import FlankBoundStream
        from src.models.tipbound_cusum import BoundCusum
        self.alr, self.pitch = apparent_log_radius, float(info["pixel_size_nm"])
        self.flank, self.cus = FlankBoundStream(self.pitch), BoundCusum()

    def step(self, y, t, r):
        c = float(np.exp(self.alr(t, r, self.pitch))); f = float(self.flank.update(t, r))
        b = np.nanmin([c, f]) if np.isfinite(c) or np.isfinite(f) else np.nan
        self.cus.update(y, b); p = self.cus.probability()
        return p, _probs(p)


class WrapGhost:
    def __init__(self, info):
        from src.features.ghost_features import GhostCorrelationTracker
        self.t = GhostCorrelationTracker(info["n_columns"], float(info["pixel_size_nm"]))

    def step(self, y, t, r):
        s = self.t.step(t, r)["s_pos"]; s = 0.0 if not np.isfinite(s) else max(s, 0.0)
        p = s / (s + 1.0); return p, _probs(p)


class WrapPeakDrop:
    def __init__(self, info):
        from src.features.ghost_features import PeakDropTipTracker
        self.t = PeakDropTipTracker(info["n_columns"], float(info["pixel_size_nm"]))

    def step(self, y, t, r):
        out = self.t.step(t, r)
        vals = [v for v in (out.values() if isinstance(out, dict) else [out])
                if isinstance(v, (float, np.floating)) and np.isfinite(v)]
        s = float(np.sum(np.abs(vals))) if vals else 0.0
        p = s / (s + 1.0); return p, _probs(p)


class WrapLineFeatCusum:
    """exp01 pipeline in streaming form: line features -> static z (0..102) -> CUSUM."""
    def __init__(self, info):
        from src.features.line_features import LineFeatureStream
        from src.features.reference import _robust_scale
        self.s, self.rs, self.F, self.S = LineFeatureStream(float(info["pixel_size_nm"])), _robust_scale, [], 0.0
        self.med = self.sig = None

    def step(self, y, t, r):
        f = np.asarray(self.s.step(t, r), float)
        if y < 103:
            self.F.append(f)
            if y == 102: self.med, self.sig = self.rs(np.array(self.F))
        else:
            z = np.clip(np.nan_to_num((f - self.med) / self.sig), -5, 5)
            self.S = max(0.0, self.S + float(np.abs(z).mean()) - 1.0)
        p = self.S / (self.S + 10.0); return p, _probs(p)


class WrapClassAccumulator:
    """ClassAccumulator descriptors (change line fixed at 120) mapped to class probs each line."""
    def __init__(self, info):
        from src.models.classifier import ClassAccumulator
        self.a = ClassAccumulator(float(info["pixel_size_nm"]), info["n_lines"], info["n_columns"])

    def step(self, y, t, r):
        self.a.update(y, t, r)
        if y < 121 or y % 7:   # descriptors are costly; evaluate on a deterministic subset
            return 0.5, _probs(0.5)
        d = np.nan_to_num(np.asarray(self.a.descriptors(120), float))
        w = np.tanh(d).sum()
        z = np.array([0.0, w, -w, 0.5 * w, -0.5 * w]); e = np.exp(z - z.max()); q = e / e.sum()
        return 0.5, q


def _detectors():
    dets = {"bound_cusum_combined": WrapBoundCusum, "ghost_corr_tracker": WrapGhost,
            "peakdrop_tip_tracker": WrapPeakDrop, "linefeat_static_cusum": WrapLineFeatCusum,
            "class_accumulator": WrapClassAccumulator}
    # every class in src/models with a step(y, trace, retrace) method (Detector contract)
    import src.models as pkg
    for m in pkgutil.iter_modules(pkg.__path__):
        try:
            mod = importlib.import_module(f"src.models.{m.name}")
        except Exception as e:  # noqa: BLE001
            dets[f"IMPORT_FAIL:{m.name}"] = repr(e); continue
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ == mod.__name__ and hasattr(cls, "step"):
                sig = list(inspect.signature(cls.step).parameters)
                if sig[:4] == ["self", "y", "row_trace", "row_retrace"]:
                    dets[f"src.models.{m.name}:{name}"] = cls
    return dets


def scans():
    ents = labels("train"); pick = []
    for c, pitch in ((0, 1.0), (1, 5.0), (2, 1.0), (3, 5.0), (4, 1.0)):
        pick.append(next(e for e in ents if e["degradation_class"] == c and e["pixel_size_nm"] == pitch))
    return pick


def info_of(e):
    return {"scan_id": e["scan_id"], "pixel_size_nm": e["pixel_size_nm"], "fov_nm": e["fov_nm"],
            "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0, "n_lines": 1024, "n_columns": 1024}


def audit_one(job):
    name, e, leak = job
    dets = _detectors(); factory = dets[name]
    if isinstance(factory, str):
        return dict(detector=name, scan=e["scan_id"], status="import_fail", detail=factory)
    if leak:
        from evaluation.reference_detectors import PeekingDetector as factory  # noqa: N813
    tr, re = load_scan("train", e["scan_id"]); tr, re = np.array(tr), np.array(re)
    t0 = time.perf_counter()
    try:
        ref = harness.run_scan(factory, tr, re, info_of(e), leak=leak)
        harness.audit_causality(factory, tr, re, info_of(e), ref, CUTS, seed=SEED, leak=leak)
        status = "pass"; detail = ""
    except harness.CausalityError as err:
        status, detail = "CAUSALITY_ERROR", str(err)
    except harness.ProtocolError as err:
        status, detail = "PROTOCOL_ERROR", str(err)
    except Exception as err:  # noqa: BLE001
        status, detail = "exception", traceback.format_exc(limit=3)
    varied = None
    if status == "pass":
        varied = bool(np.ptp(ref["p_deg"]) > 0 or np.ptp(ref["class_probs"], axis=0).max() > 0)
    return dict(detector=name if not leak else "POSITIVE_CONTROL_PeekingDetector_leak", scan=e["scan_id"],
                pitch=e["pixel_size_nm"], status=status, detail=detail[-600:], outputs_vary=varied,
                seconds=round(time.perf_counter() - t0, 1))


def main():
    names = list(_detectors()); sc = scans()
    jobs = [(n, e, False) for n in names for e in sc] + [(names[0], sc[0], True), (names[0], sc[3], True)]
    with ProcessPoolExecutor(2) as pool:
        res = list(pool.map(audit_one, jobs))
    for r in res:
        print(f"{r['detector'][:48]:48s} {r['scan']} {r.get('pitch','')} {r['status']:16s} vary={r.get('outputs_vary')} {r.get('seconds','')}s {r['detail'][:120]}")
    out = paths.RESULTS / "metrics" / "exp08_causality_audit.json"
    out.write_text(json.dumps({"cuts": CUTS, "decoy_seed": SEED, "results": res}, indent=1))
    print("written", out)




def rerun():
    """Re-run only (detector, scan) pairs without a definitive result, plus newly added detectors."""
    f = paths.RESULTS / "metrics" / "exp08_causality_audit.json"
    old = json.loads(f.read_text())
    done = {(r["detector"], r["scan"]) for r in old["results"] if r["status"] in ("pass", "CAUSALITY_ERROR")}
    names = list(_detectors())
    print("detectors now:", names)
    jobs = [(n, e, False) for n in names for e in scans() if (n, e["scan_id"]) not in done]
    print("re-running", len(jobs), "jobs:", sorted({j[0] for j in jobs}))
    with ProcessPoolExecutor(2) as pool:
        new = list(pool.map(audit_one, jobs))
    for r in new:
        print(f"{r['detector'][:48]:48s} {r['scan']} {r['status']:16s} vary={r.get('outputs_vary')} {r.get('seconds')}s {r['detail'][:200]}")
    old["results"] = [r for r in old["results"] if (r["detector"], r["scan"]) in done] + new
    f.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    rerun() if len(sys.argv) > 1 and sys.argv[1] == "rerun" else main()
