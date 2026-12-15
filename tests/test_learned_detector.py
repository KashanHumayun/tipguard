"""EXP09: online LearnedDetector must reproduce the offline feature matrix and be causal."""
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src import paths
from src.models.learned_detector import (FEATURE_COLUMNS, REF_END, LearnedDetector, cusum_scores,
                                         feature_matrix, line_labels, llr_from_proba, to_p)

DECODED = paths.DATA_PROCESSED / "decoded" / "train"
pytestmark = pytest.mark.skipif(not DECODED.is_dir(), reason="decoded train cache missing")
N = 150  # lines used in the tests (reference 0..102 plus 47 scored lines)


def _scan(sid):
    from src.preprocessing.decode_cache import load_scan
    tr, re = load_scan("train", sid)
    return np.array(tr[:N]), np.array(re[:N])


def _model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURE_COLUMNS)))
    y = (X[:, 2] + X[:, 20] > 0).astype(int)
    return HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, y)


@pytest.mark.parametrize("sid,pitch", [("scan_train_010", 1.0), ("scan_train_038", 5.0)])
def test_online_matches_offline(sid, pitch):
    tr, re = _scan(sid)
    X = feature_matrix(tr, re, pitch)
    model = _model()
    par = dict(prior=0.3, k=0.5, clip=5.0, s0=10.0)
    det = LearnedDetector({"pixel_size_nm": pitch}, model, par)
    p_on = []
    for y in range(N):
        p, probs = det.step(y, tr[y], re[y])
        assert abs(probs.sum() - 1) < 1e-9
        if y >= REF_END:
            np.testing.assert_allclose(det.last_x, X[y], rtol=1e-9, atol=1e-9, equal_nan=True)
        p_on.append(p)
    llr = llr_from_proba(model.predict_proba(np.nan_to_num(X, nan=np.nan))[:, 1], 0.3)
    p_off = to_p(cusum_scores(llr, 0.5, 5.0), 10.0)
    np.testing.assert_allclose(p_on, p_off, atol=1e-12)


def test_causality_decoy_future():
    """Outputs up to a cut line must not change when later lines are replaced."""
    tr, re = _scan("scan_train_010")
    model, par = _model(), dict(prior=0.3, k=0.5, clip=5.0, s0=10.0)
    cut = 120
    rng = np.random.default_rng(1)
    tr2, re2 = tr.copy(), re.copy()
    tr2[cut + 1:] = rng.normal(size=tr2[cut + 1:].shape) * 50
    re2[cut + 1:] = rng.normal(size=re2[cut + 1:].shape) * 50
    outs = []
    for a, b in ((tr, re), (tr2, re2)):
        det = LearnedDetector({"pixel_size_nm": 1.0}, model, par)
        outs.append([det.step(y, a[y], b[y])[0] for y in range(N)])
    assert outs[0][:cut + 1] == outs[1][:cut + 1]
    assert outs[0][cut + 1:] != outs[1][cut + 1:]


def test_line_labels():
    e = dict(degradation_class=2, onset_line=300, first_observable_line=305)
    lab = line_labels(e)
    assert (lab[:REF_END] == -1).all() and (lab[REF_END:300] == 0).all()
    assert (lab[300:305] == -1).all() and (lab[305:] == 1).all()
    e = dict(degradation_class=3, onset_line=300, first_observable_line=-1)
    assert (line_labels(e)[300:] == -1).all()
    assert (line_labels(dict(degradation_class=0, onset_line=-1))[REF_END:] == 0).all()
