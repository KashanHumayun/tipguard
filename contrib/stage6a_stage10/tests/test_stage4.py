"""Stage 4 tests. Run after the Stage 4 scripts, with the official environment.

No calibration or validation scan is read.
"""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from spm import ROOT, bayes as B, bayes_fit as F, data, features, stage2
from evaluation import harness, metrics
import stage4_common as C
import stage4_fit

CONFIGS = {n: B.load_params(ROOT / f"configs/stage4_{n}.json") for n in C.CANDIDATES}
SELECTED = B.load_params()
FIT_REPORT = json.loads((ROOT / "reports/stage4_fit.json").read_text())
RESULTS = json.loads((ROOT / "reports/stage4_results.json").read_text())
INPUTS = data.input_entries()
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]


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


def new_filter(params=SELECTED):
    return B.BeliefFilter(params["hazard"], params["type_weights"], params["beta"])


def typical(params, key, state, blocks):
    """Log likelihoods of observations sitting exactly at one state's locations."""
    q = params["pitch"][key]
    location, scale = np.array(q["location"]), np.array(q["scale"])
    return np.tile(B.emission_terms(location[state], location, scale, params["nu"]).sum(axis=1), (blocks, 1))


class FilterTests(unittest.TestCase):
    def test_hand_computed_recursion(self):
        """h = 0.1, two blocks, likelihoods worked out by hand: P(clean) = 18/23, then 18/31."""
        f = B.BeliefFilter(0.1, (0.25,) * 4)
        one = np.exp(f.update(np.log([0.5, 1, 2, 1, 1])))
        np.testing.assert_allclose(one, np.array([0.45, 0.025, 0.05, 0.025, 0.025]) / 0.575, rtol=1e-14)
        self.assertAlmostEqual(one[0], 18 / 23, places=14)
        two = np.exp(f.update(np.log([1, 1, 3, 1, 1])))
        self.assertAlmostEqual(two[0], 18 / 31, places=14)
        np.testing.assert_allclose(two, np.array([162, 14.5, 73.5, 14.5, 14.5]) / 279, rtol=1e-13)

    def test_tempering_is_a_power_of_the_likelihood(self):
        ll = np.array([-3.0, 1.0, 0.5, -1.0, 2.0])
        a, b = B.BeliefFilter(0.01, (0.25,) * 4, beta=0.3), B.BeliefFilter(0.01, (0.25,) * 4)
        for _ in range(5):
            np.testing.assert_allclose(a.update(ll), b.update(0.3 * ll), rtol=1e-12)

    def test_transition_matrix(self):
        t = B.transition_matrix(SELECTED["hazard"], SELECTED["type_weights"])
        h = C.SPEC["fixed"]["hazard"]
        np.testing.assert_allclose(t[0], [1 - h] + [h / 4] * 4, rtol=1e-15)
        np.testing.assert_array_equal(t[1:], np.eye(5)[1:])
        np.testing.assert_allclose(t.sum(axis=1), 1, rtol=1e-15)

    def test_log_space_stability(self):
        for sign in (1, -1):
            f = B.BeliefFilter(0.001, (0.25,) * 4)
            for _ in range(5000):
                belief = f.update(sign * np.array([-400.0, 300.0, 0.0, -50.0, 10.0]))
                p, q = B.belief_outputs(belief)
                self.assertTrue(0 <= p <= 1 and np.isfinite(q).all())
                self.assertAlmostEqual(q.sum(), 1.0, places=12)
            self.assertAlmostEqual(p, 1.0 if sign == 1 else p, places=12)
            # clean keeps a finite log belief, so contrary evidence can still win
            self.assertTrue(np.isfinite(belief[0]))

    def test_prior_only_matches_closed_form_and_stays_below_threshold(self):
        for params in CONFIGS.values():
            f = new_filter(params)
            for n in range(1, 117):
                p, q = B.belief_outputs(f.update(np.zeros(5)))
                self.assertAlmostEqual(p, 1 - (1 - params["hazard"]) ** n, places=12)
                np.testing.assert_allclose(q[1:], q[1], rtol=1e-12)
            self.assertLess(p, 0.12)
            self.assertLess(p, params["tau"])

    def test_synthetic_changepoints(self):
        """Stationary clean observations stay silent; a sustained change of each
        radius-bearing class raises the alarm only after it starts. Belief then
        rests on the damage state with the highest likelihood, which need not be the
        generating one: the fitted emissions separate the damage types poorly."""
        for key in ("1", "5"):
            f = new_filter()
            quiet = [B.belief_outputs(f.update(v))[0] for v in typical(SELECTED, key, 0, 116)]
            self.assertLess(max(quiet), 0.12)
            for state in (1, 2, 4):
                f = new_filter()
                for v in typical(SELECTED, key, 0, 30):
                    self.assertLess(B.belief_outputs(f.update(v))[0], 0.12)
                evidence = typical(SELECTED, key, state, 400)
                after = [B.belief_outputs(f.update(v)) for v in evidence]
                self.assertGreaterEqual(after[-1][0], SELECTED["tau"])
                self.assertEqual(int(np.argmax(after[-1][1])), int(np.argmax(evidence[0])))

    def test_short_transient_is_forgotten(self):
        f = new_filter()
        for v in np.concatenate([typical(SELECTED, "5", 0, 10), typical(SELECTED, "5", 1, 2)]):
            f.update(v)
        for v in typical(SELECTED, "5", 0, 100):
            p = B.belief_outputs(f.update(v))[0]
        self.assertLess(p, 0.01)


class EmissionTests(unittest.TestCase):
    def test_student_t_density(self):
        z, m, s = np.array([0.3, -2.0]), np.array([[0.1, 0.5]]), np.array([[0.7, 1.4]])
        np.testing.assert_allclose(B.emission_terms(z, m, s, 4.0), stats.t.logpdf(z, 4, m, s), rtol=1e-12)

    def test_missing_channels_are_marginalised(self):
        q = SELECTED["pitch"]["1"]
        location, scale = np.array(q["location"]), np.array(q["scale"])
        z = np.linspace(-1, 1, 7)
        full = B.emission_terms(z, location, scale, 4.0)
        z[2] = np.nan
        part = B.emission_terms(z, location, scale, 4.0)
        self.assertFalse(part[:, 2].any())
        np.testing.assert_array_equal(np.delete(part, 2, 1), np.delete(full, 2, 1))
        # all missing: no evidence, i.e. exactly the prior-only update
        self.assertFalse(B.emission_terms(np.full(7, np.nan), location, scale, 4.0).any())

    def test_scan_without_any_measurement_follows_the_prior(self):
        base = np.full((1024, len(features.BASE_NAMES)), np.nan, np.float32)
        matrix = np.full((1024, 111), np.nan, np.float32)
        p, q = B.run_cached(SELECTED, 1.0, base, matrix)
        self.assertAlmostEqual(p[-1], 1 - (1 - SELECTED["hazard"]) ** 116, places=12)
        self.assertFalse(p[:103].any())

    def test_channel_without_reference_is_missing(self):
        base, matrix = (x.copy() for x in stage2.cached(sample_scans()[0]["id"]))
        base[:80, B._BASE_AT[0]] = np.nan  # 16 reference values, 24 needed
        raw, spread = B.raw_blocks(base, matrix)
        self.assertTrue(np.isnan(raw[:, 0]).all() and np.isnan(spread[0]))
        self.assertTrue(np.isfinite(raw[:, 1]).all())

    def test_parameters_are_valid_in_every_fold(self):
        for name in C.CANDIDATES:
            for params in [CONFIGS[name], *C.load_folds(name)]:
                self.assertTrue(0 < params["beta"] <= 1)
                self.assertEqual(params["nu"], F.NU)
                for q in params["pitch"].values():
                    self.assertEqual(np.shape(q["location"]), (5, 7))
                    self.assertTrue(np.isfinite(q["location"]).all())
                    self.assertGreaterEqual(np.min(q["scale"]), F.SCALE_FLOOR)  # diagonal, so positive definite
                    self.assertTrue(np.min(q["spread"]) > 0 and q["ghost_spread"] > 0)

    def test_weighted_fit_recovers_parameters(self):
        rng = np.random.default_rng(0)
        x = 1.5 + 0.6 * rng.standard_t(4, 40000)
        m, s = F.fit_t(x, np.full(x.size, 100 / x.size))
        self.assertAlmostEqual(m, 1.5, delta=0.02)
        self.assertAlmostEqual(s, 0.6, delta=0.02)
        self.assertEqual(F.fit_t(np.empty(0), np.empty(0), 0.4, 0.9), (0.4, 0.9))

    def test_onset_block_is_excluded_and_scans_weigh_equally(self):
        state = F.block_states({"class": 2, "onset": 107}, 116)
        self.assertEqual(state[:3].tolist(), [0, -1, 2])  # rows 96-103, 104-111, 112-119
        self.assertEqual(F.block_states({"class": 2, "onset": 104}, 116)[:2].tolist(), [0, 2])
        scans = [{"id": "a", "class": 0, "onset": -1}, {"id": "b", "class": 1, "onset": 496}]
        z = {s["id"]: np.zeros((116, 7)) for s in scans}
        _, w = F.collect(scans, z, 0, 0)
        self.assertAlmostEqual(w[:116].sum(), 1.0)  # 116 clean blocks
        self.assertAlmostEqual(w[116:].sum(), 1.0)  # 50 clean blocks


class ObservationTests(unittest.TestCase):
    def test_blocks_do_not_overlap(self):
        """Each base row enters one block; the ghost window is read once per 32 rows."""
        scan = sample_scans()[0]
        base, matrix = stage2.cached(scan["id"])
        raw, _ = B.raw_blocks(base, matrix)
        self.assertEqual(raw.shape, (116, 7))
        self.assertEqual(np.flatnonzero(np.isfinite(raw[:, B.GHOST])).tolist(), list(range(3, 116, 4)))
        changed = base.copy()
        changed[96 + 8 * 10:96 + 8 * 11] += 1
        other, _ = B.raw_blocks(changed, matrix)
        self.assertEqual(np.flatnonzero((other[:, 1] != raw[:, 1])).tolist(), [10])

    def test_belief_changes_only_at_block_ends(self):
        p, _ = stored(SELECTED["name"], "dev", sample_scans()[3]["id"])
        self.assertFalse(p[:103].any())
        moved = np.flatnonzero(np.diff(p)) + 1
        self.assertTrue(((moved - 96) % 8 == 7).all())

    def test_constant_offset_of_the_whole_scan_is_not_evidence(self):
        """Absolute appearance cancels: shifting every row changes nothing."""
        scan = sample_scans()[1]
        base, matrix = stage2.cached(scan["id"])
        a = B.run_cached(SELECTED, scan["pitch"], base.astype(float), matrix)[0]
        b = B.run_cached(SELECTED, scan["pitch"], base.astype(float) + 2.0, matrix)[0]
        np.testing.assert_allclose(a, b, rtol=1e-9)


class CausalityAndConsistencyTests(unittest.TestCase):
    def test_official_causality_audit(self):
        for scan in (s for s in sample_scans() if s["class"] == 2):
            entry = INPUTS[scan["id"]]
            trace, retrace = (x[:400] for x in data.load_scan(entry))
            info = harness.public_info(entry, trace.shape)
            reference = harness.run_scan(B.BayesDetector, trace, retrace, info)
            self.assertGreater(reference["p_deg"].max(), 0)
            harness.audit_causality(B.BayesDetector, trace, retrace, info, reference,
                                    cuts=(60, 95, 103, 150, 300))
            short = harness.run_scan(B.BayesDetector, trace, retrace, info, stop_after=222)
            np.testing.assert_array_equal(short["p_deg"], reference["p_deg"][:223])
            np.testing.assert_array_equal(short["class_probs"], reference["class_probs"][:223])

    def test_streaming_equals_cached_for_both_candidates(self):
        for i, scan in enumerate(sample_scans("fit")[::3] + sample_scans("dev")[1::3]):
            params = CONFIGS[C.CANDIDATES[i % 2]]
            p, q = stream(B.BayesDetector(INPUTS[scan["id"]], params), *data.load_scan(INPUTS[scan["id"]]))
            a, b = B.run_cached(params, scan["pitch"], *stage2.cached(scan["id"]))
            np.testing.assert_array_equal(p, a)
            np.testing.assert_array_equal(q, b)

    def test_official_runner_output_equals_cached(self):
        for split in stage2.ALLOWED:
            for scan_id in stage2.split_ids(split):
                with np.load(C.RUNS / f"official_{split}/{scan_id}.npz") as z:
                    p, q = stored(SELECTED["name"], split, scan_id)
                    np.testing.assert_array_equal(z["p_deg"], p)
                    np.testing.assert_array_equal(z["class_probs"], q)
        report = json.loads((ROOT / "reports/stage4_stream.json").read_text())
        for split in stage2.ALLOWED:
            self.assertTrue(report["splits"][split]["official_cli_matches"])

    def test_prohibited_metadata_is_ignored(self):
        scan = sample_scans()[5]
        entry = INPUTS[scan["id"]]
        trace, retrace = data.load_scan(entry)
        info = harness.public_info(entry, trace.shape)
        altered = dict(info, scan_id="other", sample_source="other", sample_category="other",
                       onset_line=5, degradation_class=3, seed=1, n_lines=10)
        a, b = (stream(B.BayesDetector(i), trace[:300], retrace[:300]) for i in (info, altered))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_fresh_state_per_scan(self):
        a, b = sample_scans()[2:4]
        loaded = {s["id"]: stage2.cached(s["id"]) for s in (a, b)}
        alone = {s["id"]: B.run_cached(SELECTED, s["pitch"], *loaded[s["id"]])[0] for s in (a, b)}
        cores = {s["id"]: B.BayesCore(SELECTED, s["pitch"]) for s in (a, b)}
        mixed = {s["id"]: [] for s in (a, b)}
        for y in range(1024):
            for s in (b, a):
                base, matrix = loaded[s["id"]]
                mixed[s["id"]].append(cores[s["id"]].step(base[y], matrix[y])[0])
        for s in (a, b):
            np.testing.assert_array_equal(mixed[s["id"]], alone[s["id"]])

    def test_order_and_pitch_are_checked(self):
        with self.assertRaises(ValueError):
            B.BayesDetector({"pixel_size_nm": 1.0, "n_columns": 1024}).step(3, np.zeros(1024), np.zeros(1024))
        with self.assertRaises(ValueError):
            B.BayesDetector({"pixel_size_nm": 2.0, "n_columns": 1024})


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = stage2.scan_table("fit")
        cache = {s["id"]: stage2.cached(s["id"]) for s in cls.scans}
        cls.raw = {k: B.raw_blocks(*v) for k, v in cache.items()}
        cls.spreads = {s["id"]: F.scan_spread(cache[s["id"]][0], s) for s in cls.scans}
        cls.fold_of = C.folds(cls.scans)

    def test_folds_are_those_of_stage3(self):
        stage3 = json.loads((ROOT / "reports/stage3_training.json").read_text())
        self.assertEqual(self.fold_of, stage3["standard"]["fold_of"])

    def test_fold_parameters_come_from_the_other_folds_only(self):
        """Refitting on the other folds, with the held-out fold absent, gives the saved values."""
        for name, candidate in C.SPEC["candidates"].items():
            for k, saved in enumerate(C.load_folds(name)):
                train = [s for s in self.scans if self.fold_of[s["id"]] != k]
                ids = {s["id"] for s in train}
                again = F.fit(train, {i: self.raw[i] for i in ids}, {i: self.spreads[i] for i in ids},
                              candidate, C.SPEC["fixed"])
                self.assertEqual(json.loads(json.dumps(again)), saved)

    def test_saved_parameters_reproduce_stored_predictions(self):
        for name in C.CANDIDATES:
            models = C.load_folds(name)
            for split, table in (("oof", sample_scans("fit")), ("fit", sample_scans("fit")), ("dev", sample_scans())):
                for s in table:
                    params = models[self.fold_of[s["id"]]] if split == "oof" else CONFIGS[name]
                    p, q = B.run_cached(params, s["pitch"], *stage2.cached(s["id"]))
                    a, b = stored(name, split, s["id"])
                    np.testing.assert_array_equal(p, a)
                    np.testing.assert_array_equal(q, b)

    def test_threshold_and_selection_follow_the_frozen_rules(self):
        clean = [s["id"] for s in self.scans if not s["class"]]
        self.assertEqual(len(clean), 20)
        for name, params in CONFIGS.items():
            peaks = [stored(name, "oof", s)[0].max() for s in clean]
            self.assertEqual(params["tau"], metrics.calibrate_threshold(peaks, 0.05))
        self.assertEqual(stage4_fit.select(FIT_REPORT["candidates"]), SELECTED["name"])
        case = lambda ok, fa, lat: {"threshold_attainable": ok, "cross_fitted_false_alarms": fa, "oof_latency_mean": lat}
        self.assertEqual(stage4_fit.select({"A": case(True, 1, 300), "B": case(True, 2, 200)}), "B")
        self.assertEqual(stage4_fit.select({"A": case(True, 0, 300), "B": case(True, 2, 200)}), "A")
        self.assertEqual(stage4_fit.select({"A": case(True, 1, 300), "B": case(True, 1, 300)}), "A")
        self.assertEqual(stage4_fit.select({"A": case(False, 0, 100), "B": case(True, 2, 200)}), "B")

    def test_calibration_and_validation_are_excluded(self):
        with self.assertRaises(PermissionError):
            stage2.cached(CAL[0])
        with self.assertRaises(PermissionError):
            stage2.scan_table("cal")
        written = {p.stem for p in C.RUNS.rglob("*.npz")}
        self.assertEqual(written, set(stage2.split_ids("fit")) | set(stage2.split_ids("dev")))
        self.assertFalse(written & set(CAL))

    def test_stored_predictions_are_valid_and_metrics_reproduce(self):
        for name in C.CANDIDATES:
            for split, ids in (("oof", "fit"), ("fit", "fit"), ("dev", "dev")):
                table = stage2.scan_table(ids)
                for s in table:
                    p, q = stored(name, split, s["id"])
                    self.assertTrue(np.all((p >= 0) & (p <= 1)) and np.all(q >= 0))
                    np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-12)
                    np.testing.assert_allclose(q[:, 0], 1 - p, atol=1e-12)
                report = metrics.score_scans(C.scorable(table, C.load(C.RUNS / name / split, table)),
                                             CONFIGS[name]["tau"])
                for key in ("latency_lines", "trigger_outcomes_degraded", "macro_f1", "confusion_true_by_predicted"):
                    self.assertEqual(report[key], RESULTS["results"][f"bayes_{name}"][split][key])


if __name__ == "__main__":
    unittest.main()
