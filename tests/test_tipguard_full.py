"""EXP22: optional classifier + finalize() on TipGuardDetector; the default p_deg path must not change."""
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src import paths
from src.models.classifier import DESCRIPTOR_NAMES, TypeClassifier
from src.models.learned_detector import FEATURE_COLUMNS
from src.models.reconstruction import offline_line_features
from src.models.tipguard import TipGuardDetector

DECODED = paths.DATA_PROCESSED / "decoded" / "train"
pytestmark = pytest.mark.skipif(not DECODED.is_dir(), reason="decoded train cache missing")
N = 220
INFO = {"pixel_size_nm": 1.0, "n_lines": N, "n_columns": 1024}


def _scan(sid="scan_train_010"):
    from src.preprocessing.decode_cache import load_scan
    t, r = load_scan("train", sid)
    return np.array(t[:N]), np.array(r[:N])


def _bundle(full):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURE_COLUMNS)))
    y = (X[:, 2] + X[:, 20] > 0).astype(int)
    m = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, y)
    b = dict(members=[(m, 0.5)], k=0.0, clip=5.0, s0=10.0)
    if full:
        d = len(DESCRIPTOR_NAMES) + 1
        clf = TypeClassifier(np.zeros(d), np.ones(d), rng.normal(size=(4, d)), rng.normal(size=4))
        F = offline_line_features(np.full(64, 5.0), np.full(64, 6.0), 1.0)
        reg = HistGradientBoostingRegressor(max_iter=5).fit(np.vstack([F, F + 1]), np.r_[np.full(64, 3.0), np.full(64, 9.0)])
        b.update(classifier=clf, radius_model=reg, tau_internal=0.2)
    return b


def _run(bundle, t, r, info=INFO):
    det = TipGuardDetector(dict(info), bundle)
    out = [det.step(y, t[y], r[y]) for y in range(t.shape[0])]
    return det, np.array([o[0] for o in out]), np.array([o[1] for o in out])


def test_default_path_unchanged_and_extras_do_not_touch_p_deg():
    t, r = _scan()
    _, p0, c0 = _run(_bundle(False), t, r)
    det, p1, c1 = _run(_bundle(True), t, r)
    assert np.array_equal(p0, p1)                                   # p_deg bit-identical
    assert np.array_equal(c0[:-1], c1[:-1])                         # class vector differs only at the last line
    assert det.finalize() is not None and _run(_bundle(False), t, r)[0].finalize() is None
    assert abs(c1[-1].sum() - 1) < 1e-9 and (c1[-1] >= 0).all()
    if p1.max() > 0:
        assert c1[-1, 0] == pytest.approx(1 - p1.max())             # q = running peak of p_deg


def test_finalize_contract():
    t, r = _scan()
    det, _, _ = _run(_bundle(True), t, r)
    out = det.finalize()
    assert out["tip_radius_per_line"].shape == (N,) and out["tip_radius_per_line"].min() > 0
    assert out["surface"].shape == t.shape and np.isfinite(out["surface"]).all()


def test_causality_audit_with_classifier_every_50_lines():
    from evaluation import harness
    t, r = _scan()
    b = dict(_bundle(True), class_every=50)
    fac = TipGuardDetector.factory(b)
    res = harness.run_scan(fac, t, r, dict(INFO))
    harness.audit_causality(fac, t, r, dict(INFO), res, [130, 180], seed=1)
    assert res["outputs"].keys() == {"tip_radius_per_line", "surface"}
