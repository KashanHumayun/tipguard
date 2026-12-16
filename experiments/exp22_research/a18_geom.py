"""A18: Azza's geometric statistic G(t) per row for dev sets, computed with HER functions (slope_bound, g_value, g_series)
loaded verbatim from geometric.py of commit bc2f51d (SHA-checked) via ast, without importing her package.
Output data/processed/exp22/geomG_<set>.npz (ids, G float64 N x 1024). Then her clean-scan gate (G > 2 nm on any clean row)."""
import ast, hashlib, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a15_seam_support import raw  # noqa: E402
from src import paths  # noqa: E402
SRC = HERE / "azza" / "geometric_bc2f51d.py"
assert hashlib.sha256(SRC.read_bytes()).hexdigest() == "b51aeefa5d316e42fd646d1bbcc2ae085d3c32db77dcd8595f8b06c0cd786ca3"
tree = ast.parse(SRC.read_text())
mod = ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("slope_bound", "g_value", "g_series")]
                 + [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("HALF_ANGLE_DEG", "MARGIN_NM", "ALARM_SCORE")], [])
NS = {"np": np, "math": math}
exec(compile(mod, str(SRC), "exec"), NS)
assert (NS["HALF_ANGLE_DEG"], NS["MARGIN_NM"], NS["ALARM_SCORE"]) == (15.0, 2.0, 0.999)


def job(arg):
    name, sid, pitch = arg
    t, r = raw(name, sid)
    return NS["g_series"](t, r, pitch)


def main():
    gate = {}
    for name in sys.argv[1:]:
        with np.load(paths.DATA_PROCESSED / "exp22" / f"a12_dev_{name}.npz") as a:
            ids = [str(v) for v in a["ids"]]
        ents = {e["scan_id"]: e for e in json.loads((paths.DATA_PROCESSED / "exp09" / "feats" / name / "_entries.json").read_text())}
        with ProcessPoolExecutor(6) as pool:
            G = np.stack(list(pool.map(job, [(name, s, ents[s]["pixel_size_nm"]) for s in ids], chunksize=4)))
        np.savez_compressed(paths.DATA_PROCESSED / "exp22" / f"geomG_{name}.npz", ids=np.array(ids), G=G)
        clean = [i for i, s in enumerate(ids) if ents[s]["degradation_class"] == 0]
        fired = [(ids[i], ents[ids[i]].get("scenario"), ents[ids[i]].get("sample_source"), ents[ids[i]]["pixel_size_nm"], int(np.argmax(G[i] > 2)), round(float(G[i].max()), 2))
                 for i in clean if (G[i] > 2).any()]
        deg = [i for i, s in enumerate(ids) if ents[s]["degradation_class"] > 0]
        gate[name] = dict(n_clean=len(clean), clean_fired=fired, n_deg=len(deg), deg_fired=int(sum((G[i] > 2).any() for i in deg)),
                          clean_maxG_quantiles=np.percentile([G[i][1:].max() for i in clean], [50, 90, 99, 100]).round(2).tolist())
        print(name, json.dumps({k: (v if k != "clean_fired" else len(v)) for k, v in gate[name].items()}), flush=True)
    out = paths.RESULTS / "metrics" / "exp22_a18_geom_gate.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(gate); out.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
