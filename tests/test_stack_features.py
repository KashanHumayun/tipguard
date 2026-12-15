"""EXP13 causality: ghost feature row y is unchanged when rows > y are replaced by random data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "exp13_stack"))
from ghost_stack import GHOST_COLUMNS, ghost_features  # noqa: E402


@pytest.mark.parametrize("pitch", [5.0, 1.0])
def test_ghost_causal(pitch):
    rng = np.random.default_rng(0)
    ny, nx = 150, 96
    base = np.cumsum(rng.normal(size=(ny, nx)), axis=1) * 0.2
    tr, re = base + rng.normal(size=(ny, nx)) * 0.05, base + rng.normal(size=(ny, nx)) * 0.05
    full = ghost_features(tr, re, pitch)
    assert full.shape == (ny, len(GHOST_COLUMNS))
    assert np.isfinite(full[-1]).any()
    for y in (60, 110, 125):
        tr2, re2 = tr.copy(), re.copy()
        tr2[y + 1:] = rng.normal(size=(ny - y - 1, nx)) * 5
        re2[y + 1:] = rng.normal(size=(ny - y - 1, nx)) * 5
        alt = ghost_features(tr2, re2, pitch)
        np.testing.assert_array_equal(full[:y + 1], alt[:y + 1])
