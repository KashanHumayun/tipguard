"""exp10: generate synthTrain2 / synthHard (config: experiments/exp10_scale/sets.json). Resumable.
    PYTHONPATH=. .venv/bin/python experiments/exp10_scale/generate_stream.py synthTrain2
"""
import collections, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from src import paths
from src.preprocessing import synth
from src.preprocessing.decode_cache import labels


def plan_hard(name, cfg, weights):
    rng = np.random.default_rng(np.random.SeedSequence(cfg["master_seed"]))
    cats = cfg["categories"]
    p = np.array([weights[c] for c in cats], float); p /= p.sum()
    n = cfg["n_scans"]; n_clean = int(round(n * cfg["frac_clean"]))
    classes = [0] * n_clean + [1 + i % 4 for i in range(n - n_clean)]
    plan = []
    # interleave clean / degraded so every prefix is balanced
    order = sorted(range(n), key=lambda i: ((i if classes[i] == 0 else i - n_clean) / (n_clean if classes[i] == 0 else n - n_clean), classes[i]))
    for j, i in enumerate(order):
        s1, s2, s3 = (int(x) for x in rng.integers(0, 2**63 - 1, size=3, dtype=np.int64))
        plan.append(dict(scan_id=f"scan_{name}_{j:04d}", file=f"scan_{name}_{j:04d}.npz", split=name,
                         kind=synth.CLASSES[classes[i]], category=str(rng.choice(cats, p=p)), pitch=cfg["pitch"],
                         surface_seed=s1, tip_seed=s2, seed=s3))
    return plan


def main():
    name = sys.argv[1]
    cfg = json.loads((paths.PROJECT_ROOT / "experiments/exp10_scale/sets.json").read_text())["sets"][name]
    train = labels("train")
    weights = collections.Counter(e["sample_category"] for e in train if e["sample_source"] == "analytic")
    plan = plan_hard(name, cfg, weights) if name == "synthHard" else synth.plan_set(
        name, cfg["n_per_class_pitch"], cfg["master_seed"], dict(weights), interleave=cfg.get("interleave", False))
    used = {int(e[k]) for e in train + labels("val") for k in ("seed", "surface_seed", "tip_seed")}
    for other in ("synthA", "synthTrain", "synthTrain2", "synthHard"):
        if other == name:
            continue
        mf = synth.SYNTH_DIR / other / f"manifest_{other}.json"
        if mf.exists():
            used |= {int(m[k]) for m in json.loads(mf.read_text()) for k in ("seed", "surface_seed", "tip_seed")}
    assert not any(p[k] in used for p in plan for k in ("seed", "surface_seed", "tip_seed")), "seed collision"
    assert len({p[k] for p in plan for k in ("seed", "surface_seed", "tip_seed")}) == 3 * len(plan)
    out = synth.SYNTH_DIR / name; out.mkdir(parents=True, exist_ok=True)
    manifest = out / f"manifest_{name}.json"
    metas, t0 = {}, time.perf_counter()
    with ProcessPoolExecutor(3) as pool:
        futs = [pool.submit(synth.generate_one, (str(out), p, cfg.get("keep"))) for p in plan]
        for k, f in enumerate(as_completed(futs), 1):
            m = f.result(); metas[m["scan_id"]] = m
            if k % 10 == 0 or k == len(plan):
                tmp = manifest.with_suffix(".tmp")
                tmp.write_text(json.dumps([metas[s] for s in sorted(metas)], indent=0)); tmp.replace(manifest)
            if k % 200 == 0 or k == len(plan):
                print(f"{k} scans, wall {time.perf_counter() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
