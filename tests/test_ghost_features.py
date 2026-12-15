"""Tests for src.features.ghost_features: causality and ghost-offset geometry."""

import numpy as np
import pytest

from src import paths
from src.features.ghost_features import GhostCorrelationTracker, expected_peak

pytestmark = pytest.mark.skipif(not paths.OFFICIAL_CODE.is_dir(), reason="official code missing")


def _simulate(offset, onset=140, n=320, seed=3, kind="beads"):
    paths.use_official_code()
    from simulator.surfaces import generate_surface
    from simulator.tips import tip_schedule
    from simulator.twin import Confounders, simulate_scan

    surface = generate_surface(kind, seed=seed, shape=(n, n), pixel_size_nm=1.0)
    sched = tip_schedule("double_tip", onset, n_lines=n, offset_nm=offset, radius_nm=3.0)
    quiet = Confounders(drift_nm_per_line=0, drift_settle_nm=0, drift_settle_lines=1, tilt_x_nm=0,
                        tilt_y_nm=0, bow_x_nm=0, bow_y_nm=0, line_noise_nm=0.05,
                        sensor_noise_nm=0.02, parachute_nm_per_px=0)
    scan = simulate_scan(surface, sched, 1.0, confounders=quiet, seed=seed)
    return scan["height_trace"], scan["height_retrace"]


def _run(tr, re, upto=None):
    t = GhostCorrelationTracker(tr.shape[1], 1.0, max_offset_nm=30.0)
    return [t.step(tr[y], re[y]) for y in range(tr.shape[0] if upto is None else upto + 1)]


def test_causal_outputs_unchanged_by_future_lines():
    tr, re = _simulate((15.0, 8.0, 0.3))
    cut = 200
    ref = _run(tr, re)
    tr2, re2 = tr.copy(), re.copy()
    rng = np.random.default_rng(0)
    tr2[cut + 1:] = rng.normal(size=tr2[cut + 1:].shape)
    re2[cut + 1:] = rng.normal(size=re2[cut + 1:].shape)
    dec = _run(tr2, re2)
    for a, b in zip(ref[:cut + 1], dec[:cut + 1]):
        assert a == b or (np.isnan(a["s_max"]) and np.isnan(b["s_max"]))


@pytest.mark.xfail(reason="exp02 negative result: lobe not localised in sparse synthetic bead scenes", strict=False)
@pytest.mark.parametrize("offset", [(15.0, 8.0, 0.3), (-12.0, -9.0, 0.3)])
def test_peak_location_matches_geometry(offset):
    tr, re = _simulate(offset)
    out = _run(tr, re)
    post = out[-1]
    assert (post["m"], post["k"]) == expected_peak(offset[0], offset[1], 1.0)
    pre = max(o["s_max"] for o in out[103:140])
    assert post["s_max"] > 3 * max(pre, 1.0)


from src.features.ghost_features import PeakDropTipTracker, expected_cell


def _run_pd(tr, re):
    t = PeakDropTipTracker(tr.shape[1], 1.0, max_offset_nm=30.0)
    return [t.step(tr[y], re[y]) for y in range(tr.shape[0])]


def test_peakdrop_causal():
    tr, re = _simulate((15.0, 8.0, 0.3))
    cut = 200
    ref = _run_pd(tr, re)
    tr2, re2 = tr.copy(), re.copy()
    tr2[cut + 1:] = 0.0
    re2[cut + 1:] = 0.0
    dec = _run_pd(tr2, re2)
    for a, b in zip(ref[:cut + 1], dec[:cut + 1]):
        assert a == b or (np.isnan(a["s_max"]) and np.isnan(b["s_max"]))


@pytest.mark.xfail(reason="exp02 negative result: lobe not localised in sparse synthetic bead scenes", strict=False)
@pytest.mark.parametrize("offset", [(15.0, 8.0, 0.3), (-12.0, -9.0, 0.3)])
def test_peakdrop_finds_lobe(offset):
    tr, re = _simulate(offset, onset=250, n=512)
    out = _run_pd(tr, re)
    post = out[-1]
    assert (post["v"], post["k"]) == expected_cell(offset[0], offset[1], 1.0)
    pre = max(o["s_max"] for o in out[103:250])
    assert post["s_max"] > 2 * max(pre, 1.0)
