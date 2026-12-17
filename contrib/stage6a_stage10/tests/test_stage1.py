"""Stage 1 tests: causality, cache equivalence, numerics, definitions, splits.

Run after scripts/stage1_splits.py and scripts/stage1_extract.py.
"""

import collections
import json
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spm import ROOT, data, features as F
from evaluation.baseline import apparent_log_radius
from evaluation.harness import decoy_after
import stage1_splits

CACHE = ROOT / "cache/features/train"
SPLITS = json.loads((ROOT / "configs/splits.json").read_text())
LABELS = data.label_entries("train")
INPUTS = data.input_entries()


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def column(name):
    return F.FEATURE_NAMES.index(name)


def sample_ids():
    """One fit scan of every (class, pitch) stratum."""
    out = {}
    for s in SPLITS["splits"]["fit"]:
        out.setdefault((LABELS[s]["degradation_class"], LABELS[s]["pixel_size_nm"]), s)
    return [out[k] for k in sorted(out)]


def rough_image(seed, shape=(400, 1024), sigma=2.0):
    rng = np.random.default_rng(seed)
    z = gaussian_filter(rng.standard_normal(shape), sigma)
    return (z / z.std()).astype(np.float32)


def noisy_pair(image, seed=1, noise=0.03):
    rng = np.random.default_rng(seed)
    return tuple((image + noise * rng.standard_normal(image.shape)).astype(np.float32)
                 for _ in range(2))


class CausalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        by_pitch = {LABELS[s]["pixel_size_nm"]: s for s in sample_ids()}
        cls.scans = []
        for pitch, scan_id in sorted(by_pitch.items()):
            trace, retrace = data.load_scan(INPUTS[scan_id])
            trace, retrace = trace[:320], retrace[:320]
            cls.scans.append((pitch, trace, retrace, F.extract_scan(trace, retrace, pitch)[0]))

    def test_prefix_consistency(self):
        for pitch, trace, retrace, full in self.scans:
            for k in (1, 9, 95, 96, 97, 200):
                got = F.extract_scan(trace[:k], retrace[:k], pitch)[0]
                self.assertTrue(same(got, full[:k]), f"pitch {pitch}, prefix {k}")

    def assert_future_has_no_effect(self, extract, trace, retrace, pitch, cut, reference=None):
        reference = extract(trace, retrace, pitch) if reference is None else reference
        rng = np.random.default_rng(cut)
        noise = [a.copy() for a in (trace, retrace)]
        for a in noise:
            a[cut + 1:] = 100 * rng.standard_normal(a[cut + 1:].shape)
        for tail in (decoy_after(trace, retrace, cut, seed=0), noise):
            got = extract(tail[0], tail[1], pitch)
            self.assertTrue(same(got[:cut + 1], reference[:cut + 1]),
                            f"features up to row {cut} changed with later rows")
            self.assertFalse(same(got[cut + 1:], reference[cut + 1:]))

    def test_future_tail_perturbation(self):
        for pitch, trace, retrace, full in self.scans:
            for cut in (40, 94, 95, 210):
                self.assert_future_has_no_effect(
                    lambda a, b, p: F.extract_scan(a, b, p)[0], trace, retrace, pitch, cut, full)

    def test_perturbation_check_catches_a_leak(self):
        """Negative control: whole-image normalisation must fail the check above."""
        pitch, trace, retrace, _ = self.scans[0]

        def leaky(a, b, p):
            scale = np.std(a)  # uses every row, including later ones
            return F.extract_scan(a[:120] / scale, b[:120] / scale, p)[0]

        with self.assertRaises(AssertionError):
            self.assert_future_has_no_effect(leaky, trace[:130], retrace[:130], pitch, 100)

    def test_no_dependence_on_row_position(self):
        """A stationary input gives stationary features once all windows are full."""
        for pitch, trace, retrace, _ in self.scans:
            a, b = np.tile(trace[150], (330, 1)), np.tile(retrace[150], (330, 1))
            x = F.extract_scan(a, b, pitch)[0]
            for t in range(231, len(x)):
                np.testing.assert_allclose(x[t], x[230], rtol=0, atol=1e-5, equal_nan=True)


class CacheTests(unittest.TestCase):
    def test_cache_is_complete_and_current(self):
        files = sorted(CACHE.glob("*.npz"))
        self.assertEqual([f.stem for f in files], sorted(INPUTS))
        for path in files:
            with np.load(path) as z:
                self.assertEqual(str(z["config_hash"]), F.config_hash())
                self.assertEqual(str(z["scan_id"]), path.stem)
                self.assertEqual(str(z["input_sha256"]), INPUTS[path.stem]["sha256"])
                self.assertEqual(z["features"].shape, (1024, len(F.FEATURE_NAMES)))
                self.assertEqual(z["base"].shape, (1024, len(F.BASE_NAMES)))
                self.assertFalse(np.isinf(z["features"]).any())

    def test_cached_equals_online(self):
        """Feed rows one at a time, in this process, and compare bit for bit."""
        for scan_id in sample_ids():
            entry = INPUTS[scan_id]
            extractor = F.CausalFeatureExtractor(entry["pixel_size_nm"])
            with np.load(CACHE / f"{scan_id}.npz") as z:
                cached = z["features"]
            for y, (trace, retrace) in enumerate(data.stream_rows(entry)):
                self.assertTrue(same(extractor.step(trace, retrace), cached[y]),
                                f"{scan_id} row {y}")

    def test_interleaved_extractors_share_no_state(self):
        ids = sample_ids()[:2]
        scans = [[pair for pair, _ in zip(data.stream_rows(INPUTS[s]), range(130))] for s in ids]
        alone = [F.extract_scan(*zip(*rows), INPUTS[s]["pixel_size_nm"])[0]
                 for s, rows in zip(ids, scans)]
        pair = [F.CausalFeatureExtractor(INPUTS[s]["pixel_size_nm"]) for s in ids]
        for y in range(130):
            for i in (0, 1):
                self.assertTrue(same(pair[i].step(*scans[i][y]), alone[i][y]))


class NumericalTests(unittest.TestCase):
    def run_rows(self, a, b, pitch):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                x = F.extract_scan(a, b, pitch)[0]
        self.assertFalse(np.isinf(x).any())
        self.assertTrue(np.isfinite(x[:, -2:]).all())  # indicators are never missing
        return x

    def test_degenerate_inputs(self):
        flat = np.zeros((130, 1024), np.float32)
        spike = flat.copy()
        spike[:, 500] = 1e3
        noise = noisy_pair(flat, noise=1.0)
        ramp = np.tile(np.linspace(0, 50, 1024, dtype=np.float32), (130, 1))
        cases = {"zero": (flat, flat), "offset": (flat + 1e5, flat + 1e5),
                 "spike": (spike, spike), "noise": noise, "ramp": (ramp, ramp),
                 "huge": noisy_pair(1e4 * rough_image(3, (130, 1024)))}
        for name, (a, b) in cases.items():
            for pitch in (1.0, 5.0):
                with self.subTest(case=name, pitch=pitch):
                    x = self.run_rows(a, b, pitch)
                    if name in ("zero", "offset"):
                        self.assertTrue(np.isnan(x[:, column("asym__lvl32")]).all())
                        self.assertTrue(np.isnan(x[:, column("app_log_radius__lvl32")]).all())
                        self.assertEqual(x[-1, column("radius_missing32")], 1.0)

    def test_missing_radius_rows_are_ignored_by_medians(self):
        image = rough_image(5, (130, 1024))
        a, b = noisy_pair(image)
        a[60:70], b[60:70] = 0, 0  # flat rows certify no radius
        x = self.run_rows(a, b, 1.0)
        self.assertTrue(np.isfinite(x[75, column("app_log_radius__lvl32")]))
        self.assertAlmostEqual(float(x[75, column("radius_missing32")]), 10 / 32)

    def test_invalid_rows_are_rejected(self):
        extractor = F.CausalFeatureExtractor(1.0)
        good = np.zeros(1024, np.float32)
        for bad in (np.full(1024, np.nan), np.r_[good[:-1], np.inf], np.zeros(1000)):
            with self.assertRaises(ValueError):
                extractor.step(bad, good)

    def test_row_offsets_do_not_matter(self):
        """Drift and line noise add a constant per row; features must ignore it."""
        a, b = noisy_pair(rough_image(7, (200, 1024)))
        offset = np.random.default_rng(0).uniform(-5, 5, (200, 1))
        x = F.extract_scan(a.astype(np.float64), b.astype(np.float64), 1.0)[0]
        moved = F.extract_scan(a + offset, b + offset, 1.0)[0]
        np.testing.assert_allclose(moved, x, rtol=0, atol=1e-3, equal_nan=True)


class DefinitionTests(unittest.TestCase):
    def test_band_energy_in_physical_units(self):
        for pitch in (1.0, 5.0):
            x = np.arange(1024) * pitch
            row = np.sin(2 * np.pi * x / 80).astype(np.float32)
            extractor = F.CausalFeatureExtractor(pitch)
            extractor.step(row, row)
            base = dict(zip(F.BASE_NAMES, extractor.base))
            self.assertAlmostEqual(base["band_mid"], np.log10(0.5), delta=0.05)
            self.assertLess(max(base["band_high"], base["band_low"]), base["band_mid"] - 2)
            self.assertEqual(np.isnan(base["band_fine"]), pitch == 5.0)

    def test_lag_sign_and_units(self):
        row = rough_image(11, (1, 1024), sigma=(0, 3))[0]
        for pitch in (1.0, 5.0):
            for shift in (-2, 0, 2):
                extractor = F.CausalFeatureExtractor(pitch)
                extractor.step(row, np.roll(row, shift))
                lag = extractor.base[F.BASE_NAMES.index("tr_lag")]
                self.assertAlmostEqual(lag, shift * pitch, delta=0.1 * pitch)

    def test_radius_is_the_official_implementation(self):
        a, b = noisy_pair(rough_image(13, (1, 1024)))
        for pitch in (1.0, 5.0):
            extractor = F.CausalFeatureExtractor(pitch)
            extractor.step(a[0], b[0])
            got = extractor.base[F.BASE_NAMES.index("app_log_radius")]
            self.assertTrue(same(got, apparent_log_radius(a[0].astype(float), b[0].astype(float), pitch)))

    def test_ghost_appearing_mid_scan_is_seen_at_its_offset(self):
        for pitch, (du, dv) in ((1.0, (18, 9)), (5.0, (-4, 2))):
            image = rough_image(17, (420, 1024), sigma=1.0)
            ghost = np.roll(image, (dv, du), axis=(0, 1)) - 0.2
            image[250:] = np.maximum(image, ghost)[250:]
            x = F.extract_scan(*noisy_pair(image), pitch)[0]
            excess = x[:, column("ghost_excess32")]
            self.assertGreater(np.median(excess[300:]), 3 * np.median(excess[120:250]))
            self.assertAlmostEqual(float(np.median(x[360:, column("ghost_lag96")])),
                                   pitch * np.hypot(du, dv), delta=pitch * 1.5)

    def test_names_and_shapes(self):
        self.assertEqual(len(set(F.FEATURE_NAMES)), len(F.FEATURE_NAMES))
        forbidden = ("onset", "class", "label", "scan_id", "row_index", "seed", "observable")
        self.assertFalse([n for n in F.FEATURE_NAMES if any(w in n for w in forbidden)])

    def test_trace_and_retrace_share_column_coordinates(self):
        for scan_id in sample_ids():
            a, b = data.load_scan(INPUTS[scan_id])
            a = a - a.mean(axis=1, keepdims=True)
            b = b - b.mean(axis=1, keepdims=True)
            corr = lambda u, v: float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
            self.assertGreater(corr(a, b), 0.9, scan_id)
            self.assertGreater(corr(a, b), corr(a, b[:, ::-1]), scan_id)


class SplitAndLabelTests(unittest.TestCase):
    def test_membership(self):
        parts = SPLITS["splits"]
        everyone = [s for v in parts.values() for s in v]
        self.assertEqual({k: len(v) for k, v in parts.items()}, {"fit": 100, "dev": 25, "cal": 25})
        self.assertEqual(sorted(everyone), sorted(LABELS))
        self.assertFalse([s for s in everyone if not s.startswith("scan_train_")])
        for name, per_class in (("fit", 20), ("dev", 5), ("cal", 5)):
            count = collections.Counter(LABELS[s]["degradation_class"] for s in parts[name])
            self.assertEqual(set(count.values()), {per_class})

    def test_reproducible_and_groups_kept_together(self):
        assigned = stage1_splits.make_split(LABELS, SPLITS["seed"])
        self.assertEqual({k: sorted(s for s in assigned if assigned[s] == k) for k in SPLITS["splits"]},
                         SPLITS["splits"])
        for seed in (0, 1, 2, SPLITS["seed"]):
            split = stage1_splits.make_split(LABELS, seed)
            groups = collections.defaultdict(set)
            for s, name in split.items():
                groups[stage1_splits.group_id(LABELS[s])].add(name)
            self.assertFalse([g for g, names in groups.items() if len(names) > 1])

    def test_labels_follow_the_official_onset(self):
        with np.load(ROOT / "cache/labels/train_labels.npz") as z:
            for i, scan_id in enumerate(z["scan_id"]):
                e = LABELS[str(scan_id)]
                c, onset = e["degradation_class"], e["onset_line"]
                label, changed = z["label_multiclass"][i], z["tip_changed"][i]
                if c == 0:
                    self.assertFalse(label.any() or changed.any())
                    continue
                self.assertFalse(label[:onset].any())
                self.assertTrue((label[onset:] == c).all())
                self.assertEqual(int(np.argmax(changed)), onset + (c == 1))


if __name__ == "__main__":
    unittest.main()
