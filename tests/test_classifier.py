"""Tests for src/models/classifier.py (exp05): causality and API shape."""

import numpy as np
import pytest

from src.models.classifier import (DESCRIPTOR_NAMES, ClassAccumulator, TypeClassifier,
                                   class_probs, descriptors_from_arrays, main_rows)


def _scan(seed, n=260, nx=128):
    rng = np.random.default_rng(seed)
    x = np.arange(nx)
    base = np.stack([2.0 * np.exp(-((x - 40 - 0.1 * y) / 3.0) ** 2) for y in range(n)])
    t = (base + 0.05 * rng.standard_normal((n, nx))).astype(np.float32)
    r = (base + 0.05 * rng.standard_normal((n, nx))).astype(np.float32)
    return t, r


def test_descriptor_length_and_finite():
    t, r = _scan(0)
    acc = ClassAccumulator(1.0, n_lines=t.shape[0], n_columns=t.shape[1])
    for y in range(t.shape[0]):
        acc.update(y, t[y], r[y])
    d = acc.descriptors(150)
    assert d.shape == (len(DESCRIPTOR_NAMES),)
    assert np.isfinite(d).all()


def test_outputs_at_line_y_do_not_depend_on_later_lines():
    t, r = _scan(1)
    t2, r2 = t.copy(), r.copy()
    cut = 200
    rng = np.random.default_rng(7)
    t2[cut + 1:] = rng.normal(5, 3, t2[cut + 1:].shape)   # decoy future
    r2[cut + 1:] = rng.normal(-5, 3, r2[cut + 1:].shape)
    a = ClassAccumulator(1.0, n_lines=t.shape[0], n_columns=t.shape[1])
    b = ClassAccumulator(1.0, n_lines=t.shape[0], n_columns=t.shape[1])
    for y in range(t.shape[0]):
        a.update(y, t[y], r[y])
        b.update(y, t2[y], r2[y])
        if y == cut:
            np.testing.assert_array_equal(a.descriptors(150), b.descriptors(150))
    assert not np.array_equal(a.descriptors(150), b.descriptors(150))


def test_streaming_matches_offline_arrays():
    t, r = _scan(2)
    acc = ClassAccumulator(1.0, n_lines=t.shape[0], n_columns=t.shape[1])
    for y in range(t.shape[0]):
        acc.update(y, t[y], r[y])
    main = main_rows(t.astype(np.float64), r.astype(np.float64))
    np.testing.assert_allclose(acc.main, main, atol=1e-9)
    d_off = descriptors_from_arrays(main, acc.F, acc.cert, 150, t.shape[0] - 1, 1.0)
    np.testing.assert_allclose(acc.descriptors(150), d_off)


def test_class_probs_vector():
    model = TypeClassifier(np.zeros(len(DESCRIPTOR_NAMES) + 1), np.ones(len(DESCRIPTOR_NAMES) + 1),
                           np.zeros((4, len(DESCRIPTOR_NAMES) + 1)), np.array([0.0, 1.0, 0.0, 0.0]))
    p4 = model.predict_proba(np.zeros(len(DESCRIPTOR_NAMES)), 1.0)
    assert p4.shape == (4,) and np.argmax(p4) == 1
    v = class_probs(0.7, p4)
    assert v.shape == (5,) and abs(v.sum() - 1) < 1e-12 and v[0] == pytest.approx(0.3)
