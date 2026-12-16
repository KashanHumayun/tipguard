"""Stage 3 tests. Run with ml-env after the Stage 3 scripts.

No calibration or validation scan is read.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from spm import ROOT, data, features, stage2, supervised as S
from evaluation import harness, metrics
import stage1_splits
import stage3_common as C
import stage3_evaluate as V

CANDIDATES = ("standard", "regularised")
CONFIGS = {n: S.load_config(ROOT / f"configs/stage3_{n}.json") for n in CANDIDATES}
MODELS = {n: S.TreeModel.load(ROOT / c["model_file"]) for n, c in CONFIGS.items()}
SELECTED = S.load_config()
RESULTS = json.loads((ROOT / "reports/stage3_results.json").read_text())
INPUTS = data.input_entries()
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]


def sample_scans(split="dev"):
    """First scan id of every (class, pitch)."""
    out = {}
    for s in sorted(stage2.scan_table(split), key=lambda s: s["id"]):
        out.setdefault((s["class"], s["pitch"]), s)
    return [out[k] for k in sorted(out)]


def stream(detector, trace, retrace):
    out = [detector.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def stored(name, split, scan_id):
    with np.load(C.RUNS / name / split / f"{scan_id}.npz") as z:
        return z["p_deg"], z["class_probs"]


class CausalityTests(unittest.TestCase):
    def test_official_causality_audit(self):
        """Replays with decoy future rows must not change any earlier output."""
        for scan in (s for s in sample_scans() if s["class"] == 2):
            entry = INPUTS[scan["id"]]
            trace, retrace = data.load_scan(entry)
            trace, retrace = trace[:400], retrace[:400]
            info = harness.public_info(entry, trace.shape)
            reference = harness.run_scan(S.SupervisedDetector, trace, retrace, info)
            self.assertGreater(reference["p_deg"].max(), 0)
            harness.audit_causality(S.SupervisedDetector, trace, retrace, info, reference,
                                    cuts=(60, 95, 96, 150, 300))
            short = harness.run_scan(S.SupervisedDetector, trace, retrace, info, stop_after=222)
            np.testing.assert_array_equal(short["p_deg"], reference["p_deg"][:223])
            np.testing.assert_array_equal(short["class_probs"], reference["class_probs"][:223])

    def test_rows_must_arrive_in_order(self):
        detector = S.SupervisedDetector({"pixel_size_nm": 1.0, "n_columns": 1024})
        with self.assertRaises(ValueError):
            detector.step(3, np.zeros(1024), np.zeros(1024))

    def test_prohibited_metadata_is_ignored(self):
        scan = sample_scans()[5]
        entry = INPUTS[scan["id"]]
        trace, retrace = data.load_scan(entry)
        info = harness.public_info(entry, trace.shape)
        altered = dict(info, scan_id="other", sample_source="other", sample_category="other",
                       onset_line=5, degradation_class=3, seed=1, n_lines=10)
        a, b = (stream(S.SupervisedDetector(i), trace[:250], retrace[:250]) for i in (info, altered))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_model_inputs_are_the_stage1_features_only(self):
        self.assertEqual(len(features.FEATURE_NAMES), 111)
        banned = ("row_index", "scan_id", "onset", "source", "category", "observab", "seed", "radius_nm")
        self.assertFalse([f for f in features.FEATURE_NAMES if any(b in f for b in banned)])
        for model in MODELS.values():
            used = model.a["feature"][~model.a["leaf"] & (model.a["gain"] > 0)]
            self.assertTrue(used.size and used.min() >= 0 and used.max() < 111)


class ConsistencyTests(unittest.TestCase):
    def test_streaming_equals_cached(self):
        """Both candidates, and a persistence window to exercise that path."""
        chosen = sample_scans("fit")[::3] + sample_scans("dev")[1::3]
        for i, scan in enumerate(chosen):
            trace, retrace = data.load_scan(INPUTS[scan["id"]])
            matrix = stage2.cached(scan["id"])[1]
            name = CANDIDATES[i % 2]
            for persistence in (1, 8) if i < 2 else (1,):
                config = dict(CONFIGS[name], persistence_rows=persistence)
                p, probs = stream(S.SupervisedDetector(INPUTS[scan["id"]], config), trace, retrace)
                q, qprobs = S.run_cached(MODELS[name], matrix, persistence)
                np.testing.assert_array_equal(p, q, f"{name} {scan['id']}")
                np.testing.assert_array_equal(probs, qprobs)

    def test_official_runner_output_equals_cached(self):
        for split in stage2.ALLOWED:
            for scan_id in stage2.split_ids(split):
                with np.load(C.RUNS / f"official_{split}/{scan_id}.npz") as a:
                    p, probs = stored(SELECTED["name"], split, scan_id)
                    np.testing.assert_array_equal(a["p_deg"], p)
                    np.testing.assert_array_equal(a["class_probs"], probs)
        report = json.loads((ROOT / "reports/stage3_stream.json").read_text())
        self.assertFalse(report["scikit_learn_available"])
        for split in stage2.ALLOWED:
            self.assertTrue(report["splits"][split]["official_cli_matches"])

    def test_inference_does_not_import_sklearn(self):
        code = ("import sys, spm.supervised as S\n"
                "d = S.SupervisedDetector({'pixel_size_nm': 5.0, 'n_columns': 1024})\n"
                "import numpy as np\n"
                "x = np.random.default_rng(0).standard_normal(1024)\n"
                "[d.step(y, x, x) for y in range(100)]\n"
                "assert 'sklearn' not in sys.modules\n")
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True,
                       env=dict(os.environ, PYTHONPATH=str(ROOT)))

    def test_fresh_state_per_scan(self):
        a, b = sample_scans()[2:4]
        loaded = {s["id"]: data.load_scan(INPUTS[s["id"]]) for s in (a, b)}
        config = dict(SELECTED, persistence_rows=8)  # a detector that does keep state
        alone = {s["id"]: stream(S.SupervisedDetector(INPUTS[s["id"]], config),
                                 *(x[:200] for x in loaded[s["id"]]))[0] for s in (a, b)}
        detectors = {s["id"]: S.SupervisedDetector(INPUTS[s["id"]], config) for s in (a, b)}
        mixed = {s["id"]: [] for s in (a, b)}
        for y in range(200):
            for s in (b, a):
                trace, retrace = loaded[s["id"]]
                mixed[s["id"]].append(detectors[s["id"]].step(y, trace[y], retrace[y])[0])
        for s in (a, b):
            np.testing.assert_array_equal(mixed[s["id"]], alone[s["id"]])


class OutputAndMissingValueTests(unittest.TestCase):
    def valid(self, q):
        self.assertTrue(np.isfinite(q).all() and q.min() >= 0)
        self.assertAlmostEqual(float(q.sum()), 1.0, places=12)

    def test_extreme_inputs(self):
        for model in MODELS.values():
            for fill in (np.nan, 0.0, 1e30, -1e30):
                q = model.probabilities(np.full(111, fill, dtype=np.float32))
                self.valid(q)
                harness._checked_step(S.combine(q[None]), 0)

    def test_numpy_trees_match_sklearn_with_missing_values(self):
        rng = np.random.default_rng(1)
        scans = C.fit_scans()
        x, y, w = C.training_arrays(scans)
        probe = x[rng.choice(len(x), 1500, replace=False)].copy()
        probe[rng.random(probe.shape) < 0.3] = np.nan
        probe[:5] = np.nan
        for name in CANDIDATES:
            model = S.fit_model(x, y, w, CONFIGS[name]["params"])
            # retraining reproduces the saved weights exactly
            again = S.export_model(model)
            for key, value in MODELS[name].a.items():
                np.testing.assert_array_equal(again[key], value, f"{name} {key}")
            mine = np.stack([MODELS[name].probabilities(row) for row in probe])
            np.testing.assert_allclose(mine, model.predict_proba(probe), rtol=0, atol=1e-12)

    def test_hiding_the_radius(self):
        x = stage2.cached(sample_scans()[0]["id"])[1]
        hidden = S.hide_radius(x)
        columns = S.family_columns()["radius"]
        self.assertEqual(len(columns), 6)
        self.assertTrue(np.isnan(hidden[:, columns[:-1]]).all())
        self.assertTrue((hidden[:, columns[-1]] == 1).all())
        others = [i for i in range(111) if i not in columns]
        np.testing.assert_array_equal(hidden[:, others], x[:, others])
        self.assertEqual(sorted(sum(S.family_columns().values(), [])), list(range(111)))

    def test_saved_models_reproduce_stored_predictions(self):
        for name in CANDIDATES:
            for split in stage2.ALLOWED:
                for scan in sample_scans(split):
                    p, probs = S.run_cached(MODELS[name], stage2.cached(scan["id"])[1],
                                            CONFIGS[name]["persistence_rows"])
                    a, b = stored(name, split, scan["id"])
                    np.testing.assert_array_equal(p, a)
                    np.testing.assert_array_equal(probs, b)

    def test_all_stored_predictions_are_valid(self):
        for name in CANDIDATES:
            for split, ids in (("fit", "fit"), ("oof", "fit"), ("dev", "dev")):
                for scan_id in stage2.split_ids(ids):
                    p, probs = stored(name, split, scan_id)
                    self.assertTrue(np.all((p >= 0) & (p <= 1)) and np.all(probs >= 0))
                    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-9)
                    np.testing.assert_allclose(probs[:, 0], 1 - p, atol=1e-9)
                    self.assertFalse(p[:96].any())


class TrainingProtocolTests(unittest.TestCase):
    def test_only_fit_scans_can_train(self):
        with self.assertRaises(PermissionError):
            C.training_arrays(stage2.scan_table("dev"))
        with self.assertRaises(PermissionError):
            stage2.cached(CAL[0])
        written = {p.stem for p in C.RUNS.rglob("*.npz")}
        self.assertFalse(written & set(CAL))
        self.assertEqual(written, set(stage2.split_ids("fit")) | set(stage2.split_ids("dev")))

    def test_weights(self):
        scans = C.fit_scans()
        weights = S.row_weights([s["class"] for s in scans], [s["onset"] for s in scans])
        labels = [S.row_labels(s["class"], s["onset"])[96:] for s in scans]
        w, y = np.concatenate(weights), np.concatenate(labels)
        self.assertAlmostEqual(w.mean(), 1.0, places=10)
        for c, share in enumerate((0.5, 0.125, 0.125, 0.125, 0.125)):
            self.assertAlmostEqual(w[y == c].sum() / w.sum(), share, places=10)
        damaged = [v[l > 0].sum() for v, l in zip(weights, labels) if l.any()]
        for c in range(1, 5):  # every damaged scan of a class counts the same
            same = [v[l == c].sum() for v, l in zip(weights, labels) if (l == c).any()]
            np.testing.assert_allclose(same, same[0])
        self.assertEqual(len(damaged), 80)
        one = S.row_weights([1], [110])[0]  # rows after 110 + 256 count at most as 256 early rows
        self.assertAlmostEqual(one[110 - 96:110 - 96 + 256].sum(), one[110 - 96 + 256:].sum())

    def test_folds_keep_related_sources_together(self):
        scans = C.fit_scans()
        fold_of = C.folds(scans)
        entries = data.label_entries("train")
        groups = {}
        for s in scans:
            groups.setdefault(stage1_splits.group_id(entries[s["id"]]), set()).add(fold_of[s["id"]])
        self.assertTrue(all(len(v) == 1 for v in groups.values()))
        self.assertEqual(sorted(fold_of), sorted(stage2.split_ids("fit")))
        self.assertEqual(set(fold_of.values()), set(range(5)))

    def test_frozen_candidates_and_thresholds(self):
        spec = json.loads((ROOT / "configs/stage3_candidates.json").read_text())
        clean = [s["id"] for s in C.fit_scans() if s["class"] == 0]
        self.assertEqual(len(clean), 20)
        for name, config in CONFIGS.items():
            self.assertEqual(config["params"], spec["candidates"][name]["params"])
            for split, key in (("fit", "tau"), ("oof", "tau_oof")):
                peaks = [stored(name, split, s)[0].max() for s in clean]
                self.assertEqual(config[key], metrics.calibrate_threshold(peaks, 0.05))

    def test_selection_follows_the_declared_rule(self):
        inputs = {n: (RESULTS["results"][n]["dev"]["false_alarms"],
                      RESULTS["results"][n]["dev"]["latency_lines"]["mean"]) for n in CANDIDATES}
        self.assertEqual(V.select(inputs), SELECTED["name"])
        self.assertEqual(V.select({"a": (1, 300.0), "b": (2, 100.0)}), "a")
        self.assertEqual(V.select({"a": (0, 300.0), "b": (1, 200.0)}), "b")
        self.assertEqual(V.select({"a": (3, 100.0), "b": (2, 300.0)}), "b")

    def test_reported_metrics_match_the_official_scorer(self):
        for name in CANDIDATES:
            for split in stage2.ALLOWED:
                table = stage2.scan_table(split)
                report = metrics.score_scans(V.scorable(table, V.load(C.RUNS / name / split, table)),
                                             CONFIGS[name]["tau"])
                for key in ("latency_lines", "trigger_outcomes_degraded", "macro_f1",
                            "false_alarm_rate_clean", "confusion_true_by_predicted"):
                    self.assertEqual(report[key], RESULTS["results"][name][split][key])


if __name__ == "__main__":
    unittest.main()
