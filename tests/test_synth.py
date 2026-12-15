"""Synthetic generator: determinism, label consistency, bit-exact replay of an official scan."""
import json

import numpy as np
import pytest

from src import paths
from src.preprocessing import synth


def test_determinism_small():
    a, ma = synth.simulate_entry("beads", 1.0, "abrupt_fracture", surface_seed=1, tip_seed=2, seed=3, n=64)
    b, mb = synth.simulate_entry("beads", 1.0, "abrupt_fracture", surface_seed=1, tip_seed=2, seed=3, n=64)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert ma == mb
    c, _ = synth.simulate_entry("beads", 1.0, "abrupt_fracture", surface_seed=1, tip_seed=2, seed=4, n=64)
    assert not np.array_equal(a["height_trace"], c["height_trace"])


@pytest.mark.parametrize("kind", synth.CLASSES)
def test_label_consistency(kind):
    arr, m = synth.simulate_entry("pores", 5.0, kind, surface_seed=11, tip_seed=12, seed=13, n=64)
    R = arr["tip_radius_per_line"]
    if kind == "clean":
        assert m["onset_line"] == -1 and m["first_observable_line"] == -1
        assert np.all(R == 2.0)
    else:
        y0 = m["onset_line"]
        assert 64 // 10 < y0 < 9 * 64 // 10 + 1
        assert np.all(R[:y0] == 2.0)
        assert m["first_observable_line"] == -1 or m["first_observable_line"] >= y0
    if kind in ("gradual_blunting", "abrupt_fracture"):
        assert R[-1] > 2.0


def test_synthA_manifest_if_present():
    mf = synth.SYNTH_DIR / "synthA" / "manifest_synthA.json"
    if not mf.exists():
        pytest.skip("synthA not generated")
    ms = json.loads(mf.read_text())
    assert len(ms) == 100
    counts = np.zeros((5, 2), int)
    for m in ms:
        counts[m["degradation_class"], int(m["pixel_size_nm"] == 5.0)] += 1
        assert (m["degradation_class"] == 0) == (m["onset_line"] == -1)
    assert (counts == 10).all()


def test_official_train_scan_replays_bit_exact():
    if not (paths.DATA_PROCESSED / "decoded" / "train").is_dir():
        pytest.skip("decoded train cache missing")
    from src.preprocessing.decode_cache import labels, load_scan
    e = next(e for e in labels("train") if e["scan_id"] == "scan_train_015")  # analytic, 5 nm/px, fast
    arr, meta = synth.reproduce_manifest_entry(e, with_truth=False)
    tr, re = load_scan("train", e["scan_id"])
    assert np.array_equal(arr["height_trace"], tr) and np.array_equal(arr["height_retrace"], re)
