"""Stage 2 tests. Run after stage2_fit.py, stage2_evaluate.py and stage2_stream.py.

No calibration or validation scan is read.
"""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spm import ROOT, data, detector as D, features, stage2
from evaluation import harness, metrics
from simulator.surfaces import generate_surface
from simulator.tips import tip_schedule
from simulator.twin import Confounders, simulate_scan
import stage2_fit

PARAMS = D.load_params()
RESULTS = json.loads((ROOT / "reports/stage2_results.json").read_text())
INPUTS = data.input_entries()
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]
ALL_PARAMS = {m: D.load_params(ROOT / f"configs/detector_{m}.json") for m in D.CONFIGS}


def sample_scans(split="dev"):
    """First scan id of every (class, pitch)."""
    out = {}
    for s in sorted(stage2.scan_table(split), key=lambda s: s["id"]):
        out.setdefault((s["class"], s["pitch"]), s)
    return [out[k] for k in sorted(out)]


def score_rows(core, rows):
    scores = np.array([core.step(v)[0] for v in rows])
    return scores, scores / (1 + scores)


def synthetic(params, pitch, shifts=None, onset=200, n=1024, noise=1.0, seed=0):
    """Channel rows: Gaussian noise of the fitted clean spread; from `onset`,
    a shift of shifts[name] spreads."""
    stats = params["pitch"][D.pitch_key(pitch)]
    rng = np.random.default_rng(seed)
    spread = np.array([stats["spread"][name] for name in D.NAMES])
    ghost = D.NAMES.index("ghost_excess96")
    spread[ghost] = stats["ghost_spread"]
    rows = noise * spread * rng.standard_normal((n, len(D.NAMES)))
    rows[:, ghost] += stats["ghost_center"]
    for name, size in (shifts or {}).items():
        rows[onset:, D.NAMES.index(name)] += size * spread[D.NAMES.index(name)]
    return rows


class CausalityTests(unittest.TestCase):
    def test_official_causality_audit(self):
        """Replays with decoy future rows must not change any earlier output."""
        for scan in (s for s in sample_scans() if s["class"] == 2):
            entry = INPUTS[scan["id"]]
            trace, retrace = data.load_scan(entry)
            trace, retrace = trace[:400], retrace[:400]
            info = harness.public_info(entry, trace.shape)
            reference = harness.run_scan(D.StatisticalDetector, trace, retrace, info)
            self.assertGreater(reference["p_deg"].max(), 0)
            harness.audit_causality(D.StatisticalDetector, trace, retrace, info, reference,
                                    cuts=(60, 95, 150, 300))
            short = harness.run_scan(D.StatisticalDetector, trace, retrace, info, stop_after=222)
            np.testing.assert_array_equal(short["p_deg"], reference["p_deg"][:223])
            np.testing.assert_array_equal(short["class_probs"], reference["class_probs"][:223])

    def test_rows_must_arrive_in_order(self):
        detector = D.StatisticalDetector({"pixel_size_nm": 1.0, "n_columns": 1024})
        with self.assertRaises(ValueError):
            detector.step(5, np.zeros(1024), np.zeros(1024))

    def test_scan_identity_and_source_are_ignored(self):
        scan = sample_scans()[3]
        entry = INPUTS[scan["id"]]
        trace, retrace = data.load_scan(entry)
        info = harness.public_info(entry, trace.shape)
        altered = dict(info, scan_id="other", sample_source="other", sample_category="other")
        a, b = (harness.run_scan(D.StatisticalDetector, trace[:250], retrace[:250], i)
                for i in (info, altered))
        np.testing.assert_array_equal(a["p_deg"], b["p_deg"])


class ConsistencyTests(unittest.TestCase):
    def test_streaming_equals_cached_for_both_configurations(self):
        chosen = sample_scans("fit")[::3] + sample_scans("dev")[1::3]
        for scan in chosen:
            trace, retrace = data.load_scan(INPUTS[scan["id"]])
            for name, params in ALL_PARAMS.items():
                detector = D.StatisticalDetector(INPUTS[scan["id"]], params)
                out = [detector.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))]
                p, probs = D.run_cached(params, scan["pitch"], *stage2.cached(scan["id"]))
                np.testing.assert_array_equal(np.array([o[0] for o in out]), p, f"{name} {scan['id']}")
                np.testing.assert_array_equal(np.array([o[1] for o in out]), probs)

    def test_official_runner_output_equals_cached(self):
        selected = RESULTS["selected"]
        for split in stage2.ALLOWED:
            for scan_id in stage2.split_ids(split):
                with np.load(stage2.RUNS / f"official_{split}/{scan_id}.npz") as a, \
                        np.load(stage2.RUNS / selected / split / f"{scan_id}.npz") as b:
                    np.testing.assert_array_equal(a["p_deg"], b["p_deg"])
                    np.testing.assert_array_equal(a["class_probs"], b["class_probs"])

    def test_fresh_state_per_scan(self):
        a, b = sample_scans()[2:4]
        rows = {s["id"]: stage2.cached(s["id"]) for s in (a, b)}
        alone = {s["id"]: D.run_cached(PARAMS, s["pitch"], *rows[s["id"]])[0] for s in (a, b)}
        cores = {s["id"]: D.StatisticalCore(PARAMS, s["pitch"]) for s in (a, b)}
        mixed = {s["id"]: [] for s in (a, b)}
        for t in range(1024):  # two scans interleaved row by row
            for s in (b, a):
                base, matrix = rows[s["id"]]
                core = cores[s["id"]]
                mixed[s["id"]].append(core.outputs(*core.step(D.channel_values(base[t], matrix[t])))[0])
        for s in (a, b):
            np.testing.assert_array_equal(mixed[s["id"]], alone[s["id"]])


class MissingAndOutputTests(unittest.TestCase):
    def check_outputs(self, core, rows):
        for y, values in enumerate(rows):
            harness._checked_step(core.outputs(*core.step(values)), y)

    def test_everything_missing(self):
        for params in ALL_PARAMS.values():
            core = D.StatisticalCore(params, 1.0)
            rows = np.full((300, len(D.NAMES)), np.nan)
            self.check_outputs(core, rows)
            score, signed = core.step(rows[0])
            self.assertEqual(score, 0.0)
            self.assertFalse(signed.any())

    def test_missing_values_hold_the_state(self):
        for params in ALL_PARAMS.values():
            core = D.StatisticalCore(params, 5.0)
            rows = synthetic(params, 5.0, {"rough": 20, "app_log_radius": 20}, n=400)
            score_rows(core, rows)
            before = core.step(rows[-1])[0]
            held = [core.step(np.full(len(D.NAMES), np.nan))[0] for _ in range(100)]
            self.assertGreater(before, 0)
            np.testing.assert_array_equal(held, before)

    def test_channel_without_reference_stays_inactive(self):
        radius = D.NAMES.index("app_log_radius")
        for params in ALL_PARAMS.values():
            rows = synthetic(params, 1.0, n=400)
            rows[:80, radius] = np.nan  # only 16 reference values, 24 are needed
            rows[200:, radius] = 50.0
            core = D.StatisticalCore(params, 1.0)
            self.check_outputs(core, rows)
            self.assertFalse(core.seen[radius])
            self.assertTrue(np.isnan(core.evidence[radius]))

    def test_all_stored_predictions_are_valid(self):
        for split in stage2.ALLOWED:
            for name in D.CONFIGS:
                for scan_id in stage2.split_ids(split):
                    with np.load(stage2.RUNS / name / split / f"{scan_id}.npz") as z:
                        p, probs = z["p_deg"], z["class_probs"]
                    self.assertTrue(np.all((p >= 0) & (p <= 1)))
                    self.assertTrue(np.all(probs >= 0))
                    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-9)
                    np.testing.assert_allclose(probs[:, 0], 1 - p, atol=1e-12)
                    self.assertFalse(p[:96].any())

    def test_unknown_pitch_is_refused(self):
        with self.assertRaises(ValueError):
            D.StatisticalCore(PARAMS, 2.0)


class ChangepointTests(unittest.TestCase):
    def first_alarm(self, params, rows, pitch):
        _, p = score_rows(D.StatisticalCore(params, pitch), rows)
        hits = np.flatnonzero(p >= params["tau"])
        return int(hits[0]) if hits.size else None

    def test_stationary_noise_gives_no_alarm(self):
        for params in ALL_PARAMS.values():
            for pitch in (1.0, 5.0):
                for seed in range(5):
                    self.assertIsNone(self.first_alarm(params, synthetic(params, pitch, seed=seed), pitch))

    def test_shifts_in_either_direction_alarm_only_after_onset(self):
        """The selected (CUSUM) configuration, at 1 and 5 nm/px."""
        for pitch in (1.0, 5.0):
            for sign in (1, -1):
                rows = synthetic(PARAMS, pitch, {"rough": 40 * sign, "band_high": 40 * sign,
                                                 "curv10_peak": 40 * sign}, onset=200)
                alarm = self.first_alarm(PARAMS, rows, pitch)
                self.assertIsNotNone(alarm, f"{pitch} {sign}")
                self.assertGreaterEqual(alarm, 200)

    def test_radius_is_one_sided(self):
        for params in ALL_PARAMS.values():
            down = synthetic(params, 5.0, {"app_log_radius": -30}, noise=0.0)
            up = synthetic(params, 5.0, {"app_log_radius": 30}, noise=0.0)
            self.assertEqual(score_rows(D.StatisticalCore(params, 5.0), down)[0].max(), 0.0)
            self.assertIsNotNone(self.first_alarm(params, up, 5.0))

    def test_simulated_fracture_on_official_twin(self):
        """End to end: images from the digital twin, abrupt fracture at row 300."""
        surface = generate_surface("beads", seed=12, shape=(600, 1024), pixel_size_nm=5.0)
        out = {}
        for name, schedule in (("clean", tip_schedule("clean", n_lines=600)),
                               ("fracture", tip_schedule("abrupt_fracture", 300, n_lines=600,
                                                         radius_nm=30.0))):
            scan = simulate_scan(surface, schedule, 5.0, seed=3, confounders=Confounders())
            out[name] = harness.run_scan(D.StatisticalDetector, scan["height_trace"],
                                         scan["height_retrace"],
                                         {"pixel_size_nm": 5.0, "scan_id": name})["p_deg"]
        np.testing.assert_array_equal(out["clean"][:300], out["fracture"][:300])
        self.assertLess(out["clean"].max(), PARAMS["tau"])
        hits = np.flatnonzero(out["fracture"] >= PARAMS["tau"])
        self.assertTrue(hits.size and 300 <= hits[0] < 500, hits[:1])


class ProtocolTests(unittest.TestCase):
    def test_calibration_split_is_refused_and_absent(self):
        with self.assertRaises(PermissionError):
            stage2.split_ids("cal")
        with self.assertRaises(PermissionError):
            stage2.cached(CAL[0])
        written = {p.stem for p in stage2.RUNS.rglob("*.npz")}
        self.assertFalse(written & set(CAL))
        self.assertEqual(written, set(stage2.split_ids("fit")) | set(stage2.split_ids("dev")))

    def test_statistics_reproduce_from_fit_scans(self):
        scans = stage2.scan_table("fit")
        values = {s["id"]: stage2_fit.channel_matrix(s["id"]) for s in scans}
        statistics = stage2_fit.null_statistics(scans, values)
        for params in ALL_PARAMS.values():
            for key, stats in statistics.items():
                self.assertEqual(stats["spread"], params["pitch"][key]["spread"])
                self.assertEqual(stats["ghost_center"], params["pitch"][key]["ghost_center"])
            fresh = stage2_fit.channel_norms(json.loads(json.dumps(params)), scans, values)
            self.assertEqual(fresh, {k: v["norm"] for k, v in params["pitch"].items()})

    def test_threshold_is_the_official_rule_on_fit_clean(self):
        clean = [s for s in stage2.scan_table("fit") if s["class"] == 0]
        self.assertEqual(len(clean), 20)
        for params in ALL_PARAMS.values():
            peaks = [D.run_cached(params, s["pitch"], *stage2.cached(s["id"]))[0].max() for s in clean]
            self.assertEqual(params["tau"], metrics.calibrate_threshold(peaks, 0.05))

    def test_reported_metrics_match_the_official_scorer(self):
        for split in stage2.ALLOWED:
            for name, params in ALL_PARAMS.items():
                records = []
                for s in stage2.scan_table(split):
                    with np.load(stage2.RUNS / name / split / f"{s['id']}.npz") as z:
                        records.append({"scan_id": s["id"], "degradation_class": s["class"],
                                        "onset_line": s["onset"], "n_lines": 1024,
                                        "p_deg": z["p_deg"], "final_class_probs": z["class_probs"][-1]})
                report = metrics.score_scans(records, params["tau"])
                stored = RESULTS["results"][name][split]
                for key in ("latency_lines", "trigger_outcomes_degraded", "macro_f1",
                            "false_alarm_rate_clean"):
                    self.assertEqual(report[key], stored[key])
        stream = json.loads((ROOT / "reports/stage2_stream.json").read_text())
        for split in stage2.ALLOWED:
            self.assertTrue(stream["splits"][split]["official_cli_matches"])
            self.assertFalse(stream["splits"][split]["scans_differing_from_cached"])

    def test_selection_follows_the_declared_rule(self):
        dev = {m: RESULTS["results"][m]["dev"] for m in D.CONFIGS}
        best = min(dev, key=lambda m: dev[m]["latency_lines"]["mean"])
        other = next(m for m in dev if m != best)
        want = other if dev[best]["false_alarms"] > dev[other]["false_alarms"] + 1 else best
        self.assertEqual(RESULTS["selected"], want)
        self.assertEqual(PARAMS["name"], want)
        self.assertEqual(PARAMS["feature_config_hash"], features.config_hash())


if __name__ == "__main__":
    unittest.main()
