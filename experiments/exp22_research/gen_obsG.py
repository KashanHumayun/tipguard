"""A20 fresh stress set obsG (prereg A20, commit 50eaf03): exp18 density-masked generator unchanged, 40 per scenario, master 2026121741.
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/gen_obsG.py"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("obsgen18", ROOT / "experiments/exp18_observability/gen/generate.py")
G = importlib.util.module_from_spec(_spec); sys.modules["obsgen18"] = G; _spec.loader.exec_module(G)  # its own `import generate` -> exp14

if __name__ == "__main__":
    G.SETS["obsG"] = (40, 2026121741)
    plan = G.plan_set("obsG")
    used = G.g14.used_seeds(exclude=set())
    for mf in G.synth.SYNTH_DIR.glob("*/manifest_*.json"):
        for m in json.loads(mf.read_text()):
            used |= {int(m[k]) for k in ("seed", "surface_seed", "tip_seed", "surface_seed2", "mask_seed") if m.get(k) is not None}
    allseeds = [int(x) for p in plan for x in (p["seed"], p["tip_seed"], p["sseed"], p["mseed"])]
    assert not (set(allseeds) & used), "seed collision"
    assert len(set(allseeds)) == 4 * len(plan)
    out = G.synth.SYNTH_DIR / "obsG"; out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        metas = list(pool.map(G.generate_one, [(str(out), p) for p in plan], chunksize=4))
    (out / "manifest_obsG.json").write_text(json.dumps(metas, indent=0, default=float))
    print("obsG", len(metas), "scans", f"{time.perf_counter()-t0:.0f}s", "seeds disjoint OK", flush=True)
