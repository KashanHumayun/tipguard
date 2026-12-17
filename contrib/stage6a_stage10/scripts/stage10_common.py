"""Stage 10: synthetic design and per-scan records (official simulator, unchanged)."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spm import ROOT, classify as C, data, geometric as GEO
from simulator import surfaces, tips, twin

SPEC = json.loads((ROOT / "configs/stage10_spec.json").read_text())
RUNS = ROOT / "runs/stage10"
FROZEN = ROOT / "configs/stage10_frozen.json"
FAMILIES = ("beads", "linear_fibers", "circular_fibers", "pores", "bacteria", "grating")
PITCHES = (1.0, 5.0)
SPLITS = {"train": 0, "selection": 1, "audit": 2}
TAU = SPEC["detector"]["tau_deployed"]


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def design(split):
    """[surface spec]; each holds its scans (class ids)."""
    per = SPEC["synthetic"]["surfaces_per_cell"][split]
    cells = [(f, p, i) for f in FAMILIES for p in PITCHES for i in range(per)]
    kids = np.random.SeedSequence(SPEC["synthetic"]["entropy"], spawn_key=(SPLITS[split],)).spawn(len(cells))
    out = []
    for n, ((family, pitch, i), kid) in enumerate(zip(cells, kids)):
        seeds = [int(v) for v in kid.generate_state(11, np.uint32)]
        out.append({"surface_id": f"{split[:3]}_{n:03d}", "split": split, "family": family, "pitch": pitch,
                    "surface_seed": seeds[0], "scans": [{"class": c, "seed": seeds[1 + 2 * c], "tip_seed": seeds[2 + 2 * c]}
                                                        for c in ((1, 2, 3, 4) if split == "train" else (0, 1, 2, 3, 4))]})
    return out


def info(pitch, scan_id):
    return {"scan_id": scan_id, "pixel_size_nm": pitch, "fov_nm": [1024.0 * pitch] * 2, "nominal_R0_nm": 2.0,
            "nominal_alpha_deg": 15.0, "n_lines": 1024, "n_columns": 1024}


def simulate(surface_spec, scan, surface):
    schedule, meta = tips.sample_tip_schedule(tips.CLASSES[scan["class"]], seed=scan["tip_seed"],
                                              pixel_size_nm=surface_spec["pitch"])
    out = twin.simulate_scan(surface, schedule, surface_spec["pitch"], seed=scan["seed"],
                             confounders=twin.sample_confounders(scan["seed"]),
                             line_rate_hz=twin.sample_line_rate_hz(scan["seed"], surface_spec["pitch"]))
    return out["height_trace"], out["height_retrace"], meta


def make_surface(s):
    return surfaces.generate_surface(s["family"], seed=s["surface_seed"], pixel_size_nm=s["pitch"])


def features_of(p, q, ev, tau):
    """Everything the classifiers need, at every candidate change point."""
    out = {}
    for m in C.CANDIDATES:
        k = C.change_point(p, ev.G, tau, m)
        if k < 0:
            break
        out[m] = {"k": k, "x": C.descriptors(ev, k).tolist(),
                  "mix": {str(w): C.mix_after(q, k, w).tolist() for w in SPEC["arm2_window_candidates"]}}
    return out


def record(trace, retrace, scan_info):
    """Run the unchanged Stage 6A detector and the row evidence over one scan."""
    det = GEO.GeometricFusionDetector(scan_info)
    ev = C.RowEvidence(scan_info["pixel_size_nm"])
    p, q = np.empty(len(trace)), np.empty((len(trace), 5))
    for y, (a, b) in enumerate(zip(trace, retrace)):
        p[y], q[y] = det.step(y, a, b)
        ev.step(a, b)
    return p, q, ev


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
