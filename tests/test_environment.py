"""Environment and official-package smoke tests (Phase 1-2). No model code here."""

import json

import numpy as np
import pytest

from src import paths

pytestmark = pytest.mark.skipif(not paths.OFFICIAL_ROOT.is_dir(),
                                reason="official dataset not extracted into data/raw/")


def test_official_layout_and_counts():
    train = json.loads(paths.LABELS_TRAIN.read_text())
    val = json.loads(paths.LABELS_VAL.read_text())
    assert len(train) == 150 and len(val) == 50
    assert len(list(paths.GATED_TRAIN.glob("*.afmr"))) == 150
    assert len(list(paths.GATED_VAL.glob("*.afmr"))) == 50
    for entries, per_class in ((train, 30), (val, 10)):
        counts = np.bincount([e["degradation_class"] for e in entries], minlength=5)
        assert counts.tolist() == [per_class] * 5


def test_label_consistency():
    for e in json.loads(paths.LABELS_TRAIN.read_text()):
        if e["degradation_class"] == 0:
            assert e["onset_line"] == -1
        else:
            assert 103 <= e["onset_line"] <= 921


def test_gated_stream_one_scan_is_causal_and_complete():
    paths.use_official_code()
    from evaluation.row_container import open_rows

    entry = json.loads((paths.GATED_VAL / "manifest.json").read_text())[0]
    probs = np.array([1.0, 0, 0, 0, 0])
    with open_rows(paths.GATED_VAL / entry["file"], entry) as rows:
        ny, nx = rows.shape
        for _ in range(ny):
            y, trace, retrace = rows.next_line()
            assert trace.shape == retrace.shape == (nx,) and trace.dtype == np.float32
            assert np.isfinite(trace).all() and np.isfinite(retrace).all()
            rows.submit(y, (0.0, probs))
    assert y == ny - 1 == 1023
