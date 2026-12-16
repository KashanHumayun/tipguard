"""Stage 5 tests. Run after the Stage 5 scripts, with the official environment
(the retraining test runs only where scikit-learn is importable).

No calibration or validation scan is read.
"""

import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from spm import ROOT, changeonly as A, data, detector as D, features, local as L, local_fit as LF, stage2
from spm import supervised as S
from evaluation import harness, metrics
import stage5_common as C
import stage5_select

SPEC = C.SPEC
CHANGE = json.loads((ROOT / "configs/stage5_changeonly.json").read_text())
LOCAL = L.load_params(ROOT / "configs/stage5_local.json")
OOF = json.loads((ROOT / "reports/stage5_oof.json").read_text())
RESULTS = json.loads((ROOT / "reports/stage5_results.json").read_text())
SELECTION = json.loads((ROOT / "reports/stage5_selection.json").read_text())
INPUTS = data.input_entries()
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]
DETECTORS = {"changeonly": A.ChangeOnlyDetector, "local": L.LocalDetector}


def sample_scans(split="dev"):
    out = {}
    for s in sorted(stage2.scan_table(split), key=lambda s: s["id"]):
        out.setdefault((s["class"], s["pitch"]), s)
    return [out[k] for k in sorted(out)]


def stored(name, split, scan_id):
    with np.load(C.RUNS / name / split / f"{scan_id}.npz") as z:
        return z["p_deg"], z["class_probs"]


def stream(detector, trace, retrace):
    out = [detector.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def cached(name, scan, params=None):
    base, matrix = stage2.cached(scan["id"])
    if name == "changeonly":
        return S.run_cached(S.TreeModel.load(ROOT / CHANGE["model_file"]), matrix)
    return L.run_cached(LOCAL if params is None else params, scan["pitch"], base)


def synthetic_base(rows=1024, seed=0, pitch=5.0):
    """Clean-like noise in the six local channels (other base values constant)."""
    rng = np.random.default_rng(seed)
    base = np.zeros((rows, len(features.BASE_NAMES)), dtype=np.float32)
    spread = D.load_params(ROOT / "configs/detector_cusum.json")["pitch"][D.pitch_key(pitch)]["spread"]
    for n in L.NAMES:
        base[:, features.BASE_NAMES.index(n)] = rng.normal(0, spread[n], rows)
    return base, spread


class ChangeOnlyFeatureTests(unittest.TestCase):
    def test_subset_is_documented_and_complete(self):
        names = [features.FEATURE_NAMES[i] for i in A.retained_columns()]
        self.assertEqual(len(names), 88)
        self.assertFalse([n for n in names if n.endswith("__lvl32")])
        self.assertNotIn("radius_missing32", names)
        self.assertNotIn("ghost_peak96", names)
        for b in features.BASE_NAMES:
            for s in ("d8", "d32", "d96", "persist96"):
                self.assertIn(f"{b}__{s}", names)
        for n in ("ghost_excess32", "ghost_excess96", "ghost_lag96", "pitch_is_5nm"):
            self.assertIn(n, names)
        self.assertEqual(CHANGE["retained_features"], names)
        self.assertEqual(sorted(CHANGE["removed_features"] + names), sorted(features.FEATURE_NAMES))

    def test_trees_read_only_retained_features(self):
        keep = set(A.retained_columns().tolist())
        for path in [ROOT / "models/stage5_changeonly.npz"] + [ROOT / f"models/stage5_changeonly_fold{k}.npz"
                                                               for k in range(C.N_FOLDS)]:
            with np.load(path) as z:
                self.assertLessEqual(set(z["feature"][~z["leaf"]].tolist()), keep)

    def test_removed_features_cannot_change_the_output(self):
        scan = sample_scans()[6]
        matrix = stage2.cached(scan["id"])[1]
        altered = np.array(matrix, copy=True)
        removed = [features.FEATURE_NAMES.index(n) for n in A.removed_names()]
        altered[:, removed] = np.random.default_rng(1).normal(0, 100, (len(altered), len(removed)))
        altered[::7, removed] = np.nan
        trees = S.TreeModel.load(ROOT / CHANGE["model_file"])
        for a, b in zip(S.run_cached(trees, matrix), S.run_cached(trees, altered)):
            np.testing.assert_array_equal(a, b)

    def test_configuration_is_gbdt_A_except_features(self):
        stage3 = json.loads((ROOT / "configs/stage3_standard.json").read_text())
        self.assertEqual(CHANGE["params"], stage3["params"])
        self.assertEqual(CHANGE["persistence_rows"], stage3["persistence_rows"])
        self.assertEqual(SPEC["candidates"]["changeonly"]["params"], stage3["params"])

    def test_fold_models_reproduce_oof_predictions(self):
        fold_of = C.fold_of()
        for scan in sample_scans("fit")[::2]:
            trees = S.TreeModel.load(ROOT / f"models/stage5_changeonly_fold{fold_of[scan['id']]}.npz")
            p, q = S.run_cached(trees, stage2.cached(scan["id"])[1])
            a, b = stored("changeonly", "oof", scan["id"])
            np.testing.assert_array_equal(p, a)
            np.testing.assert_array_equal(q, b)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "needs ml-env")
    def test_retraining_fold_reproduces_saved_trees(self):
        import stage5_changeonly as T
        fold_of = C.fold_of()
        ids = [s["id"] for s in C.fit_scans()]
        arrays = T.train(([i for i in ids if fold_of[i] != 0], [i for i in ids if fold_of[i] == 0][:1]))[0]
        with np.load(ROOT / "models/stage5_changeonly_fold0.npz") as z:
            for k in arrays:
                np.testing.assert_array_equal(arrays[k], z[k])


class LocalDetectorTests(unittest.TestCase):
    def test_frozen_constants_match_the_implementation(self):
        spec = SPEC["candidates"]["local"]
        self.assertEqual(list(L.WINDOWS), spec["windows_rows"])
        self.assertEqual([list(c) for c in L.CHANNELS],
                         [[n, f, r == "rise_only"] for n, f, r in spec["channels"]])
        self.assertEqual((L.PERSISTENCE_ROWS, L.TOP_FAMILIES, L.NORM_QUANTILE, L.MIN_FRACTION, L.WARMUP_ROWS),
                         (8, 2, 0.95, 0.25, 96))

    def test_window_contrast_by_hand(self):
        base, _ = synthetic_base(300, seed=2)
        raw = LF.raw_contrasts(base)
        x = base[:, L._AT].astype(np.float64)
        for t in (127, 200, 299):
            for i, w in enumerate(L.WINDOWS):
                expect = np.median(x[t - w + 1:t + 1], axis=0) - np.median(x[t - 2 * w + 1:t - w + 1], axis=0)
                np.testing.assert_allclose(raw[t, i], expect, rtol=0, atol=1e-15)
        self.assertTrue(np.isnan(raw[100, 1]).all())  # 64-row windows not yet full (needs 128 rows)
        self.assertTrue(np.isfinite(raw[100, 0]).all())

    def test_insufficient_values_make_a_contrast_missing(self):
        """At row 200 the recent 16-row window is rows 185-200; 4 finite values are needed."""
        j, c = features.BASE_NAMES.index("rough"), L.NAMES.index("rough")
        for finite, defined in ((3, False), (4, True)):
            base, _ = synthetic_base(300, seed=3)
            base[185 + finite:201, j] = np.nan
            raw = LF.raw_contrasts(base)
            self.assertEqual(bool(np.isfinite(raw[200, 0, c])), defined)
            self.assertTrue(np.isfinite(raw[200, 0, L.NAMES.index("acf_len")]))
            if defined:
                x = base[:, j].astype(np.float64)
                self.assertEqual(raw[200, 0, c], np.median(x[185:189]) - np.median(x[169:185]))

    def test_all_missing_gives_no_evidence(self):
        base = np.full((1024, len(features.BASE_NAMES)), np.nan, dtype=np.float32)
        p, q = L.run_cached(LOCAL, 1.0, base)
        np.testing.assert_array_equal(p, 0.0)
        np.testing.assert_array_equal(q, np.tile(L.CLEAN_OUTPUT, (1024, 1)))

    def test_warm_up_rows_are_clean(self):
        for scan in sample_scans()[:4]:
            p, q = cached("local", scan)
            np.testing.assert_array_equal(p[:96], 0.0)
            np.testing.assert_array_equal(q[:96], np.tile(L.CLEAN_OUTPUT, (96, 1)))

    def test_constant_offset_of_the_whole_scan_is_not_evidence(self):
        scan = sample_scans()[3]
        base = stage2.cached(scan["id"])[0]
        shifted = (base.astype(np.float64) + 3.0).astype(np.float32)
        a = L.run_cached(LOCAL, scan["pitch"], base)[0]
        b = L.run_cached(LOCAL, scan["pitch"], shifted)[0]
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)

    def test_memory_is_bounded(self):
        """Rows more than 2 x 64 + 8 rows back cannot change p_deg."""
        scan = sample_scans()[7]
        base = stage2.cached(scan["id"])[0]
        altered = np.array(base, copy=True)
        altered[96:300] += np.float32(5.0)
        a = L.run_cached(LOCAL, scan["pitch"], base)[0]
        b = L.run_cached(LOCAL, scan["pitch"], altered)[0]
        horizon = 300 + 2 * max(L.WINDOWS) + L.PERSISTENCE_ROWS - 1
        np.testing.assert_array_equal(a[horizon:], b[horizon:])
        self.assertFalse(np.array_equal(a[:horizon], b[:horizon]))

    def test_step_raises_evidence_after_the_change_and_is_then_forgotten(self):
        base, spread = synthetic_base(1024, seed=4)
        stepped = np.array(base, copy=True)
        stepped[500:, features.BASE_NAMES.index("app_log_radius")] += np.float32(30 * spread["app_log_radius"])
        stepped[500:, features.BASE_NAMES.index("rough")] += np.float32(30 * spread["rough"])
        a = L.run_cached(LOCAL, 5.0, base)[0]
        b = L.run_cached(LOCAL, 5.0, stepped)[0]
        np.testing.assert_array_equal(a[:500], b[:500])          # causal
        self.assertGreater(b[500:640].max(), a[500:640].max() + 0.1)
        horizon = 500 + 2 * max(L.WINDOWS) + L.PERSISTENCE_ROWS - 1
        np.testing.assert_allclose(a[horizon:], b[horizon:], rtol=0, atol=1e-5)  # no accumulation (float32 rounding only)

    def test_radius_evidence_is_one_sided(self):
        base, spread = synthetic_base(400, seed=5)
        j = features.BASE_NAMES.index("app_log_radius")
        up, down = np.array(base, copy=True), np.array(base, copy=True)
        up[300:, j] += np.float32(30 * spread["app_log_radius"])
        down[300:, j] -= np.float32(30 * spread["app_log_radius"])
        scores = {}
        for name, b in (("base", base), ("up", up), ("down", down)):
            core = L.LocalCore(LOCAL, 5.0)
            for row in b[:316]:  # row 315: recent 16 rows changed, preceding 16 not
                core.step(L.channel_values(row))
            scores[name] = core.window_x
        self.assertGreater(scores["up"][0], scores["base"][0])
        self.assertLessEqual(scores["down"][0], scores["base"][0] + 1e-12)

    def test_fold_statistics_come_from_the_other_folds_only(self):
        fold_of = C.fold_of()
        train = [s for s in C.fit_scans() if fold_of[s["id"]] != 0]
        raw = {s["id"]: LF.raw_contrasts(stage2.cached(s["id"])[0]) for s in train}
        saved = json.loads((ROOT / "models/stage5_local_fold0.json").read_text())
        again = LF.fit(train, raw)
        self.assertFalse(set(saved["fit_scans"]) & {i for i, f in fold_of.items() if f == 0})
        for key in ("1", "5"):
            for field in ("center", "scale", "norm", "templates"):
                np.testing.assert_array_equal(again["pitch"][key][field], saved["pitch"][key][field])

    def test_saved_parameters_reproduce_stored_predictions(self):
        fold_of = C.fold_of()
        folds = [json.loads((ROOT / f"models/stage5_local_fold{k}.json").read_text()) for k in range(C.N_FOLDS)]
        for scan in sample_scans("fit")[1::3]:
            p, q = cached("local", scan, folds[fold_of[scan["id"]]])
            a, b = stored("local", "oof", scan["id"])
            np.testing.assert_array_equal(p, a)
            np.testing.assert_array_equal(q, b)
        for scan in sample_scans("dev")[::3]:
            p, q = cached("local", scan)
            a, b = stored("local", "dev", scan["id"])
            np.testing.assert_array_equal(p, a)
            np.testing.assert_array_equal(q, b)

    def test_order_and_pitch_are_checked(self):
        with self.assertRaises(ValueError):
            L.LocalDetector({"pixel_size_nm": 1.0, "n_columns": 1024}).step(3, np.zeros(1024), np.zeros(1024))
        with self.assertRaises(ValueError):
            L.LocalDetector({"pixel_size_nm": 2.0, "n_columns": 1024})

    def test_fresh_state_per_scan(self):
        a, b = sample_scans()[2:4]
        loaded = {s["id"]: stage2.cached(s["id"])[0] for s in (a, b)}
        alone = {s["id"]: L.run_cached(LOCAL, s["pitch"], loaded[s["id"]])[0] for s in (a, b)}
        cores = {s["id"]: L.LocalCore(LOCAL, s["pitch"]) for s in (a, b)}
        mixed = {s["id"]: [] for s in (a, b)}
        for y in range(1024):
            for s in (b, a):
                score, _ = cores[s["id"]].step(L.channel_values(loaded[s["id"]][y]))
                mixed[s["id"]].append(cores[s["id"]].outputs(score)[0] if y >= 96 else 0.0)
        for s in (a, b):
            np.testing.assert_array_equal(mixed[s["id"]], alone[s["id"]])


class CusumOutOfFoldTests(unittest.TestCase):
    def test_fold_refit_reproduces_saved_statistics_and_predictions(self):
        import stage2_fit
        import stage5_cusum_oof as R
        fold_of = C.fold_of()
        train = [s for s in C.fit_scans() if fold_of[s["id"]] != 2]
        values = {s["id"]: stage2_fit.channel_matrix(s["id"]) for s in train}
        again = R.refit(train, values)
        saved = json.loads((ROOT / "models/stage5_cusum_fold2.json").read_text())
        self.assertEqual(json.dumps(again["pitch"], sort_keys=True), json.dumps(saved["pitch"], sort_keys=True))
        for scan in [s for s in C.fit_scans() if fold_of[s["id"]] == 2][:3]:
            p, q = D.run_cached(saved, scan["pitch"], *stage2.cached(scan["id"]))
            a, b = stored("cusum", "oof", scan["id"])
            np.testing.assert_array_equal(p, a)
            np.testing.assert_array_equal(q, b)


class CausalityAndConsistencyTests(unittest.TestCase):
    def test_official_causality_audit(self):
        for name, factory in DETECTORS.items():
            for scan in (s for s in sample_scans() if s["class"] == 2):
                entry = INPUTS[scan["id"]]
                trace, retrace = (x[:400] for x in data.load_scan(entry))
                info = harness.public_info(entry, trace.shape)
                reference = harness.run_scan(factory, trace, retrace, info)
                self.assertGreater(reference["p_deg"].max(), 0)
                harness.audit_causality(factory, trace, retrace, info, reference, cuts=(60, 95, 103, 150, 300))
                short = harness.run_scan(factory, trace, retrace, info, stop_after=222)
                np.testing.assert_array_equal(short["p_deg"], reference["p_deg"][:223])
                np.testing.assert_array_equal(short["class_probs"], reference["class_probs"][:223])

    def test_streaming_equals_cached(self):
        for name, factory in DETECTORS.items():
            for scan in sample_scans("fit")[::4] + sample_scans("dev")[1::4]:
                p, q = stream(factory(INPUTS[scan["id"]]), *data.load_scan(INPUTS[scan["id"]]))
                a, b = cached(name, scan)
                np.testing.assert_array_equal(p, a)
                np.testing.assert_array_equal(q, b)

    def test_official_runner_output_equals_cached(self):
        report = json.loads((ROOT / "reports/stage5_stream.json").read_text())
        for name in DETECTORS:
            for split, folder in (("fit", "fit"), ("dev", "dev")):
                for scan_id in stage2.split_ids(split):
                    with np.load(C.RUNS / f"official_{name}_{split}/{scan_id}.npz") as z:
                        p, q = stored(name, folder, scan_id)
                        np.testing.assert_array_equal(z["p_deg"], p)
                        np.testing.assert_array_equal(z["class_probs"], q)
                self.assertEqual(report["runs"][f"{name}_{split}"]["scans_differing_from_cached"], [])
            self.assertTrue(report["runs"][f"{name}_dev"]["official_cli_matches"])

    def test_prohibited_metadata_is_ignored(self):
        scan = sample_scans()[5]
        entry = INPUTS[scan["id"]]
        trace, retrace = data.load_scan(entry)
        info = harness.public_info(entry, trace.shape)
        altered = dict(info, scan_id="other", sample_source="other", sample_category="other",
                       onset_line=5, degradation_class=3, seed=1, n_lines=10)
        for factory in DETECTORS.values():
            a, b = (stream(factory(i), trace[:300], retrace[:300]) for i in (info, altered))
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])


class ProtocolTests(unittest.TestCase):
    def test_folds_are_those_of_stage3(self):
        import stage3_common
        self.assertEqual(C.fold_of(), stage3_common.folds(C.fit_scans()))

    def test_calibration_and_validation_are_excluded(self):
        with self.assertRaises(PermissionError):
            stage2.cached(CAL[0])
        with self.assertRaises(PermissionError):
            stage2.scan_table("cal")
        written = {p.stem for p in C.RUNS.rglob("*.npz")}
        self.assertTrue(written <= set(stage2.split_ids("fit")) | set(stage2.split_ids("dev")))
        self.assertFalse(written & set(CAL))
        for name in ("changeonly", "local", "cusum"):
            for k in range(C.N_FOLDS):
                path = ROOT / f"models/stage5_{name}_fold{k}{'.npz' if name == 'changeonly' else '.json'}"
                self.assertTrue(path.exists())

    def test_thresholds_follow_the_official_rule_on_oof_peaks(self):
        for name, config in (("changeonly", CHANGE), ("local", LOCAL)):
            peaks = [stored(name, "oof", s["id"])[0].max() for s in C.fit_scans() if not s["class"]]
            self.assertEqual(config["tau"], metrics.calibrate_threshold(peaks, 0.05))
            self.assertEqual(config["tau"], OOF["tau"][name])

    def test_selection_follows_the_frozen_rule(self):
        again = stage5_select.select(OOF["operating_points"], OOF["paired_latency_oof"])
        for key in ("best_existing", "proceeds", "streamed_candidate", "outcome", "verdict"):
            self.assertEqual(again[key], SELECTION[key])
        self.assertEqual(SELECTION["rule"], SPEC["selection"])

    def test_stored_predictions_are_valid_and_metrics_reproduce(self):
        for name in ("changeonly", "local", "cusum"):
            for split, ids in (("oof", "fit"), ("fit", "fit"), ("dev", "dev")):
                if not (C.RUNS / name / split).exists():
                    continue
                table = stage2.scan_table(ids)
                for s in table:
                    p, q = stored(name, split, s["id"])
                    self.assertTrue(np.all((p >= 0) & (p <= 1)) and np.all(q >= 0))
                    np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-12)
                    np.testing.assert_allclose(q[:, 0], 1 - p, atol=1e-12)
                key = {"cusum": "cusum_oof"}.get(name, name)
                report = metrics.score_scans(C.scorable(table, C.load(C.RUNS / name / split, table)), OOF["tau"][key])
                source = OOF["results"] if split == "oof" else RESULTS["results"]
                for field in ("latency_lines", "trigger_outcomes_degraded", "macro_f1"):
                    self.assertEqual(report[field], source[key][split][field])


if __name__ == "__main__":
    unittest.main()
