"""Unit tests for src/models/reconstruction.py (fast; no dataset needed except the simulator code)."""

import numpy as np
import pytest

from src import paths
from src.models import reconstruction as rc

paths.use_official_code()
simulator = pytest.importorskip("simulator.twin")
from simulator.surfaces import generate_surface  # noqa: E402
from simulator.tips import tip_schedule  # noqa: E402


def test_isotonic_up_is_non_decreasing_and_nan_safe():
    v = np.array([np.nan, 3.0, 2.0, 5.0, np.nan, 4.0])
    out = rc.isotonic_up(v)
    assert np.all(np.diff(out) >= -1e-12) and np.isfinite(out).all()


def test_offline_features_shape_and_finite_scan_constants():
    rng = np.random.default_rng(0)
    cert = np.exp(rng.normal(2.5, 0.3, 1024)); cert[rng.random(1024) < 0.3] = np.nan
    flank = np.exp(rng.normal(2.8, 0.3, 1024))
    X = rc.offline_line_features(cert, flank, 1.0)
    assert X.shape[0] == 1024 and X.shape[1] == 38
    assert np.isfinite(X[:, -1]).all() and np.isfinite(X[:, -2]).all()


def test_radius_fallback_without_model():
    cert = np.full(300, 20.0)
    assert np.allclose(rc.radius_from_bounds(cert, cert, 1.0, None, trigger_line=-1), rc.R0_NM)
    r = rc.radius_from_bounds(cert, cert, 1.0, None, trigger_line=100, gain=0.8)
    assert np.allclose(r[:100], rc.R0_NM) and np.allclose(r[150:], 16.0, atol=1e-6)
    assert np.all(np.diff(r) >= -1e-12)


def test_erosion_with_true_tip_beats_raw_image_on_twin():
    """Noise-free twin image of beads with a blunt (R=15 nm) tip: eroding with the true radius
    must bring the surface closer to the truth than the raw dilated image.
    (Use >= ~384 px: on tiny crops official level_image is dominated by beads and fails.)"""
    paths.use_official_code()
    from evaluation.metrics import surface_rmse
    S = generate_surface("beads", seed=3, shape=(384, 384), pixel_size_nm=1.0).astype(np.float64)
    sched = tip_schedule("abrupt_fracture", 0, n_lines=384, radius_nm=15.0)
    image = simulator.dilate_rows(S, sched, 1.0)
    r = np.full(384, 15.0)
    rec = rc.surface_from_radius(image, image, r, 1.0, depth_nm=40.0, quantise=None)
    assert surface_rmse(rec, S, 0) < surface_rmse(image, S, 0)
