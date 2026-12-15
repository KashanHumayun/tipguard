"""Exp02a: exact re-simulation of train double-tip (and debris) scans to verify
observability labels. Analytic base surfaces are regenerated from surface_seed and
checked against surface_sha256; then D = dilate(S, degraded schedule) - dilate(S, nominal)
is computed (noise-free, no confounders) and compared with manifest max_abs_D_nm and
first_observable_line. Train split only."""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src import paths
from src.preprocessing.decode_cache import labels

THRESH = 0.3


def one(e):
    paths.use_official_code()
    from simulator.surfaces import generate_surface
    from simulator.tips import tip_schedule
    from simulator.twin import dilate_rows
    S = generate_surface(e["sample_category"], seed=e["surface_seed"], pixel_size_nm=e["pixel_size_nm"])
    ok = hashlib.sha256(S.astype("<f4").tobytes()).hexdigest() == e["surface_sha256"]
    kind = {3: "double_tip", 4: "debris_pickup"}[e["degradation_class"]]
    y0, n = e["onset_line"], S.shape[0]
    deg = tip_schedule(kind, y0, n_lines=n, **e["tip_params"])
    nom = tip_schedule("clean", -1, n_lines=n)
    D = dilate_rows(S, deg, e["pixel_size_nm"]) .astype(np.float64) - dilate_rows(S, nom, e["pixel_size_nm"])
    rowmax = np.abs(D).max(1)
    hits = np.flatnonzero(rowmax > THRESH)
    return dict(scan_id=e["scan_id"], cls=e["degradation_class"], category=e["sample_category"],
                pitch=e["pixel_size_nm"], tip_params=e["tip_params"], onset=y0, surface_hash_ok=ok,
                relief_nm=float(np.ptp(S)), sim_max_abs_D=float(rowmax.max()),
                manifest_max_abs_D=e["max_abs_D_nm"],
                sim_first_obs=int(hits[0]) if hits.size else -1,
                manifest_first_obs=e["first_observable_line"],
                pre_onset_max_abs_D=float(rowmax[:y0].max()))


if __name__ == "__main__":
    classes = [int(c) for c in sys.argv[1].split(",")] if len(sys.argv) > 1 else [3]
    es = [e for e in labels("train") if e["degradation_class"] in classes and e["sample_source"] == "analytic"]
    with ProcessPoolExecutor(3) as pool:
        res = list(pool.map(one, es))
    out = paths.RESULTS / "metrics" / f"exp02_observability_cls{'_'.join(map(str, classes))}.json"
    out.write_text(json.dumps(res, indent=1))
    agree_obs = sum(r["sim_first_obs"] == r["manifest_first_obs"] for r in res)
    agree_D = sum(abs(r["sim_max_abs_D"] - r["manifest_max_abs_D"]) < 1e-3 for r in res)
    print(f"n={len(res)} hash_ok={sum(r['surface_hash_ok'] for r in res)} first_obs_match={agree_obs} maxD_match(1e-3)={agree_D}")
    for r in sorted(res, key=lambda r: r["sim_max_abs_D"]):
        print(f"{r['scan_id']} {r['category']:15s} p={r['pitch']} relief={r['relief_nm']:6.1f} tp={r['tip_params']} "
              f"simD={r['sim_max_abs_D']:.3f} manD={r['manifest_max_abs_D']:.3f} simFO={r['sim_first_obs']} manFO={r['manifest_first_obs']} y0={r['onset']}")
    print("wrote", out)
