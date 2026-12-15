"""Causality and sanity tests for per-line features, normalisation and CUSUM."""

import numpy as np
import pytest

from src.features.line_features import FEATURE_NAMES, LineFeatureStream, image_features, level_rows
from src.features.reference import cusum, cusum_drift, rolling_z, static_z


def _scan(seed=0, n=160, nx=256):
    rng = np.random.default_rng(seed)
    x = np.arange(nx)
    base = 5 * np.exp(-((x - 80) / 6.0) ** 2) + 3 * np.exp(-((x - 170) / 3.0) ** 2)
    trace = base + 0.05 * rng.standard_normal((n, nx)) + rng.standard_normal((n, 1))
    retrace = base + 0.05 * rng.standard_normal((n, nx)) + rng.standard_normal((n, 1))
    return trace.astype(np.float32), retrace.astype(np.float32)


@pytest.mark.parametrize("pitch", [1.0, 5.0])
def test_features_are_causal(pitch):
    t, r = _scan()
    full = image_features(t, r, pitch)
    cut = 120
    t2, r2 = t.copy(), r.copy()
    rng = np.random.default_rng(1)
    t2[cut + 1:] = rng.standard_normal(t2[cut + 1:].shape) * 50
    r2[cut + 1:] = rng.standard_normal(r2[cut + 1:].shape) * 50
    decoy = image_features(t2, r2, pitch)
    np.testing.assert_array_equal(full[: cut + 1], decoy[: cut + 1])
    assert not np.allclose(full[cut + 1:], decoy[cut + 1:], equal_nan=True)


def test_stream_matches_batch():
    t, r = _scan(n=30)
    batch = image_features(t, r, 1.0)
    s = LineFeatureStream(1.0)
    for y in range(30):
        f = s.step(t[y], r[y])
        np.testing.assert_allclose(f, batch[y], rtol=1e-9, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("zfun", [static_z, rolling_z])
def test_normalisation_and_cusum_are_causal(zfun):
    rng = np.random.default_rng(2)
    F = rng.standard_normal((400, len(FEATURE_NAMES)))
    cut = 250
    G = F.copy()
    G[cut + 1:] += 100.0
    for f in (lambda z: cusum(z, k=1.0), lambda z: cusum_drift(z, k=0.5)):
        a, b = f(zfun(F)), f(zfun(G))
        np.testing.assert_array_equal(a[: cut + 1], b[: cut + 1])


def test_reference_period_is_silent():
    F = np.random.default_rng(3).standard_normal((300, 4)) * 10
    assert np.all(static_z(F)[:103] == 0) and np.all(rolling_z(F)[:103] == 0)


def test_level_rows_removes_quadratic():
    x = np.linspace(-1, 1, 100)
    rows = np.vstack([3 + 2 * x + 5 * x ** 2, -1 + x ** 2])
    assert np.abs(level_rows(rows)).max() < 1e-9


def test_cusum_detects_mean_shift():
    z = np.concatenate([np.zeros(200), np.full(50, 3.0)])
    S = cusum(z, k=1.0)
    assert S[199] == 0 and S[-1] == pytest.approx(100.0)
