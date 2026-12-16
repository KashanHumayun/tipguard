"""Build the provisional finalist bundle PS40 + DT1 + SO-HGB + E5 (user decision 2026-12-16).
= tipguard_ps40_dt1_full.pkl with classifier replaced by the final SO-HGB (A13 arm, all 120 official degraded scans x lags +
2,400 synthetic descriptors, exp05 HGB_aug settings, exp05 seed). E5 (radius/surface) unchanged. Existing bundles only read.
Checks: the wrapper reproduces exp05.predict exactly; class order 1..4."""
import hashlib, importlib.util, json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.preprocessing.decode_cache import labels  # noqa: E402
from src.models.type_hgb import HGBTypeClassifier  # noqa: E402
spec = importlib.util.spec_from_file_location("exp05run", ROOT / "experiments/exp05_classify/run.py")
x5 = importlib.util.module_from_spec(spec); sys.modules["exp05run"] = x5; spec.loader.exec_module(x5)
DP, FINAL = paths.DATA_PROCESSED, paths.DATA_PROCESSED / "final"
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
src_b = FINAL / "tipguard_ps40_dt1_full.pkl"; src_bytes = src_b.read_bytes(); base = pickle.loads(src_bytes)
ents = {e["scan_id"]: e for e in labels("train")}
D = {}
z = np.load(x5.OUT / "descriptors.npz")
for k in z.files:
    s, c = k.rsplit("__", 1); D.setdefault(s, {})[int(c)] = z[k]
X, y, pt = [], [], []
for s, e in ents.items():
    if e["degradation_class"] > 0:
        for l in x5.LAGS_AUG:
            X.append(D[s][min(e["onset_line"] + l, 1000)]); y.append(e["degradation_class"]); pt.append(e["pixel_size_nm"])
sm = json.loads((DP / "exp05" / "a13_synth_meta.json").read_text()); sz = np.load(DP / "exp05" / "a13_synth_descriptors.npz")
for k in sz.files:
    s = k.rsplit("__", 1)[0]; X.append(sz[k]); y.append(sm[s]["cls"]); pt.append(sm[s]["pitch"])
X, y, pt = np.array(X), np.array(y, int), np.array(pt, float)
kind, m = x5.fit("HGB_aug", X, y, pt)
clf = HGBTypeClassifier(m)
rng = np.random.default_rng(0)
for i in rng.integers(0, len(X), 200):
    assert np.array_equal(clf.predict_proba(X[i], pt[i]), x5.predict((kind, m), X[i], pt[i]))
import sklearn  # noqa: E402
out = dict(base, name="tipguard_ps40_dt1_sohgb_full", classifier=clf,
           classifier_info=dict(arm="SO-HGB (A13)", n_official_rows=int(4 * sum(e["degradation_class"] > 0 for e in ents.values())),
                                n_synthetic_rows=len(sz.files), sklearn_version=sklearn.__version__, seed=int(x5.SEED)),
           provenance=base["provenance"] + "; classifier = SO-HGB (A13, official train + synthTrain/synthTrain2), E5 unchanged")
f = FINAL / "tipguard_ps40_dt1_sohgb_full.pkl"
f.write_bytes(pickle.dumps(out))
assert src_b.read_bytes() == src_bytes
print(json.dumps(dict(bundle=str(f.name), sha256=sha(f), rows=len(X), class_counts=np.bincount(y).tolist(), **out["classifier_info"])))
