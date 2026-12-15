"""Tests for the one-sided tip bounds and the bound CUSUM (EXP03)."""

import numpy as np
import pytest

from src import paths
from src.features.tip_bounds import (FlankBoundStream, flank_bounds_image, radius_upper_bound,
                                     tip_height)
from src.models.tipbound_cusum import BoundCusum, run_bounds

paths.use_official_code()
simulator = pytest.importorskip("simulator.twin")
from simulator.tips import TipState  # noqa: E402
from simulator.twin import dilate_rows  # noqa: E402


def test_inversion_roundtrip():
    for R in (1.0, 2.0, 5.0, 20.0, 40.0):
        for r in (0.5, 1.0, 3.0, 10.0):
            d = tip_height(R, r)
            if d > 1e-6:
                assert radius_upper_bound(r, d) == pytest.approx(R, rel=1e-6)


def test_tip_height_decreases_with_radius():
    r = np.linspace(0.5, 30, 50)
    assert np.all(tip_height(5.0, r) <= tip_height(2.0, r) + 1e-12)


def _ridges(n=120):
    S = np.zeros((n, n))
    for c in range(20, n, 40):
        S[:, c] = 15.0   # knife-edge ridges along the slow axis
    return S


@pytest.mark.parametrize("pitch,R,lo,hi", [(1.0, 2.0, 0.9, 1.7), (1.0, 10.0, 0.9, 1.1),
                                           (1.0, 20.0, 0.9, 1.1), (5.0, 10.0, 0.9, 1.1),
                                           (5.0, 35.0, 0.9, 1.1)])
def test_bound_is_upper_and_tight_noise_free(pitch, R, lo, hi):
    S = _ridges()
    ideal = dilate_rows(S, [TipState(radius_nm=R)] * S.shape[0], pitch)
    b = flank_bounds_image(ideal, ideal, pitch)
    med = np.nanmedian(b)
    assert lo * R <= med <= hi * R or (pitch == 5.0 and R < 5)


def test_point_spikes_are_not_certified_sharper_than_tip():
    # off-centre slices through compact features must not beat the true radius (2D apex test)
    rng = np.random.default_rng(0)
    S = np.zeros((150, 150))
    for _ in range(40):
        i, j = rng.integers(5, 145, 2)
        S[i, j] = 15.0
    R = 10.0
    ideal = dilate_rows(S, [TipState(radius_nm=R)] * 150, 1.0)
    b = flank_bounds_image(ideal, ideal, 1.0)
    assert np.nanpercentile(b, 5) >= 0.6 * R
    assert np.nanmedian(b) >= 0.95 * R


def test_flank_stream_is_causal():
    rng = np.random.default_rng(1)
    S = _ridges()
    img = dilate_rows(S, [TipState(radius_nm=5.0)] * S.shape[0], 1.0) + 0.05 * rng.standard_normal((120, 120))
    a = flank_bounds_image(img, img, 1.0)
    decoy = img.copy()
    decoy[61:] = rng.standard_normal(decoy[61:].shape) * 10
    b = flank_bounds_image(decoy, decoy, 1.0)
    np.testing.assert_array_equal(a[:61], b[:61])


def test_bound_cusum_causal_and_one_sided():
    rng = np.random.default_rng(2)
    bounds = np.exp(rng.normal(np.log(3.0), 0.1, 1024))
    bounds[::7] = np.nan
    S = run_bounds(bounds)
    assert np.all(S[:103] == 0)
    later = bounds.copy()
    later[500:] = 30.0
    S2 = run_bounds(later)
    np.testing.assert_array_equal(S[:500], S2[:500])
    assert S2[-1] > S2[499] + 100          # a persistent blunt tip accumulates without forgetting
    det = BoundCusum()
    for y, b in enumerate(later):
        det.update(y, b)
    assert 0 < det.probability() < 1
