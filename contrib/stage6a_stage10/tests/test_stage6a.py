"""Stage 6A tests (official environment). Fit and dev scans only."""

import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from spm import ROOT, data, fusion as F, geometric as GEO, stage2
from evaluation import harness, metrics
from simulator import tips, twin
import stage5_common as C

SPEC = json.loads((ROOT / "configs/stage6a_spec.json").read_text())
CONFIG = json.loads((ROOT / "configs/stage6a_geometric.json").read_text())
RESULTS = json.loads((ROOT / "reports/stage6a_results.json").read_text())
STREAM = json.loads((ROOT / "reports/stage6a_stream.json").read_text())
SUMMARY = json.loads((ROOT / "reports/stage6a_g_summary.json").read_text())
INPUTS = data.input_entries()
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]


def stream(detector, trace, retrace):
    out = [detector.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def fired_scan(split):
    return sorted(k for k, v in SUMMARY.items() if v["split"] == split and v["class"] and v["G_at_onset"] > 2)[0]


def cached(split, scan_id):
    folder = "oof" if split == "fit" else "dev"
    with np.load(ROOT / f"runs/stage6a/extension/{folder}/{scan_id}.npz") as z:
        return z["p_deg"], z["class_probs"]


class RuleTests(unittest.TestCase):
    def test_constants_match_the_specification(self):
        self.assertEqual((GEO.MARGIN_NM, GEO.ALARM_SCORE, GEO.HALF_ANGLE_DEG),
                         (SPEC["rule"]["margin_nm"], SPEC["rule"]["alarm_score"], SPEC["statistic"]["half_angle_deg"]))
        self.assertEqual((CONFIG["margin_nm"], CONFIG["alarm_score"], CONFIG["half_angle_deg"]), (2.0, 0.999, 15.0))
        self.assertAlmostEqual(GEO.slope_bound(1.0), 1 / math.tan(math.radians(15)), places=14)
        self.assertAlmostEqual(GEO.slope_bound(5.0), 5 * 3.7320508075688772, places=12)

    def test_g_by_hand(self):
        b = GEO.slope_bound(1.0)
        prev = np.zeros(8, np.float32)
        tr, rt = prev.copy(), prev.copy()
        tr[3], rt[3] = 10, 9          # both channels rise at x = 3: min = 9
        tr[5] = 50                    # one channel only: ignored by the min
        self.assertAlmostEqual(GEO.g_value(tr, rt, prev, prev, b), 9 - b, places=6)
        rt[3] = -1
        self.assertAlmostEqual(GEO.g_value(tr, rt, prev, prev, b), 0 - b, places=6)
        nan = np.full(8, np.nan, np.float32)
        self.assertEqual(GEO.g_value(nan, nan, prev, prev, b), -math.inf)
        tr2 = tr.copy(); tr2[0] = np.nan
        self.assertAlmostEqual(GEO.g_value(tr2, rt, prev, prev, b), 0 - b, places=6)

    def test_apply_rule_and_class_probabilities(self):
        q = np.array([0.7, 0.1, 0.1, 0.05, 0.05])
        p, qq = GEO.apply(0.3, q, 1.99)
        self.assertEqual(p, 0.3)
        self.assertIs(qq, q)
        p, qq = GEO.apply(0.3, q, 2.01)
        self.assertEqual(p, 0.999)
        np.testing.assert_allclose(qq, [0.001, 0.999 * 1 / 3, 0.999 / 3, 0.999 / 6, 0.999 / 6], atol=1e-12)
        p, qq = GEO.apply(0.9995, q, 5)
        self.assertEqual(p, 0.9995)
        p, qq = GEO.apply(0.0, F.CLEAN_OUTPUT, 5)      # no damage mass: uniform conditional
        np.testing.assert_allclose(qq, [0.001] + [0.999 / 4] * 4)
        self.assertFalse(GEO.apply(0.1, q, float("nan"))[0] == 0.999)
        self.assertLess(1 / (1 + math.exp(-F.CLIP)), GEO.ALARM_SCORE)  # BO output ceiling

    def test_cached_extension_equals_row_rule(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 0.98, 300)
        q = np.c_[1 - p, p[:, None] * rng.dirichlet(np.ones(4), 300)]
        g = rng.normal(0, 3, 300)
        a, b = GEO.run_cached(p, q, g)
        for t in range(300):
            pt, qt = GEO.apply(p[t], q[t], g[t])
            self.assertEqual(a[t], pt)
            np.testing.assert_array_equal(b[t], qt)


class PhysicsTests(unittest.TestCase):
    """The assumptions, checked against the official simulator code (verification only)."""

    def test_nominal_kernel_slope_equals_the_bound(self):
        for pitch in (1.0, 5.0):
            k = tips.tip_kernel(tips.TipState(), pitch, int(100 / pitch)).astype(np.float64)
            step = np.max(np.abs(np.diff(k, axis=0)))
            self.assertLessEqual(step, GEO.slope_bound(pitch) * (1 + 1e-5))
            self.assertGreater(step, GEO.slope_bound(pitch) * (1 - 1e-3))  # the bound is attained

    def test_noise_free_nominal_image_obeys_the_bound_and_a_tip_change_breaks_it(self):
        rng = np.random.default_rng(1)
        s = rng.normal(0, 1, (60, 60)).cumsum(0).cumsum(1)
        s = (s - s.min()) / np.ptp(s) * 30
        s[rng.integers(0, 60, 10), rng.integers(0, 60, 10)] += 25
        for pitch in (1.0, 5.0):
            img = twin.dilate_rows(s, [tips.TipState()] * 60, pitch).astype(np.float64)
            par = twin._parachute(img, 5.0, False)
            g = GEO.g_series(img.astype(np.float32), par.astype(np.float32), pitch)
            self.assertLess(np.max(g[1:]), 1e-3)
        sched = [tips.TipState()] * 30 + [tips.TipState(plateau_radius_nm=15.0)] * 30
        img = twin.dilate_rows(s, sched, 1.0)
        g = GEO.g_series(img, img, 1.0)
        self.assertGreater(g[30], GEO.MARGIN_NM)
        self.assertLess(np.max(np.delete(g[1:], 29)), 1e-3)

    def test_physics_report(self):
        rep = json.loads((ROOT / "reports/stage6a_physics.json").read_text())
        self.assertEqual(rep["manifest_fit_dev"]["nominal_alpha_deg"], [15.0])
        self.assertEqual(rep["manifest_fit_dev"]["scan_angle_deg"], [0])
        self.assertLess(rep["kernel"]["nominal_1nm"]["ratio"], 1 + 1e-5)
        self.assertGreater(rep["alignment"]["corr_same_position"], rep["alignment"]["corr_mirrored"])


class CausalityAndConsistencyTests(unittest.TestCase):
    def test_monitor_is_causal(self):
        scan = fired_scan("dev")
        tr, rt = data.load_scan(INPUTS[scan])
        full = GEO.g_series(tr, rt, INPUTS[scan]["pixel_size_nm"])
        self.assertEqual(full[0], -math.inf)
        cut = SUMMARY[scan]["onset"] + 1
        np.testing.assert_array_equal(GEO.g_series(tr[:cut], rt[:cut], INPUTS[scan]["pixel_size_nm"]), full[:cut])
        mon = GEO.GeometricMonitor(INPUTS[scan]["pixel_size_nm"])
        np.testing.assert_array_equal([mon.step(a, b) for a, b in zip(tr, rt)], full)

    def test_stored_g_reproduces_from_raw_rows(self):
        for split in ("fit", "dev"):
            scan = fired_scan(split)
            tr, rt = data.load_scan(INPUTS[scan])
            with np.load(ROOT / f"runs/stage6a/g/{split}/{scan}.npz") as z:
                np.testing.assert_array_equal(z["G"], GEO.g_series(tr, rt, INPUTS[scan]["pixel_size_nm"]))

    def test_official_causality_audit(self):
        scan = sorted((v["onset"], k) for k, v in SUMMARY.items()
                      if v["split"] == "dev" and v["class"] and v["G_at_onset"] > 2)[0][1]
        onset = SUMMARY[scan]["onset"]
        entry = INPUTS[scan]
        trace, retrace = (x[:onset + 60] for x in data.load_scan(entry))
        info = harness.public_info(entry, trace.shape)
        ref = harness.run_scan(GEO.GeometricFusionDetector, trace, retrace, info)
        self.assertEqual(ref["p_deg"][onset], 0.999)
        harness.audit_causality(GEO.GeometricFusionDetector, trace, retrace, info, ref,
                                cuts=(1, 95, 96, onset - 1, onset, onset + 1))

    def test_streaming_equals_cached(self):
        for split in ("fit", "dev"):
            scan = fired_scan(split)
            if split == "fit":
                continue  # fit cached outputs are OOF; the runner comparison below covers in-sample fit
            p, q = stream(GEO.GeometricFusionDetector(INPUTS[scan]), *data.load_scan(INPUTS[scan]))
            a, b = cached(split, scan)
            np.testing.assert_array_equal(p, a)
            np.testing.assert_array_equal(q, b)

    def test_official_runner_output_equals_cached(self):
        for split in ("dev", "fit"):
            self.assertEqual(STREAM["runs"][split]["scans_differing_from_cached"], [])
            self.assertEqual(STREAM["runs"][split]["n_scans"], len(stage2.split_ids(split)))
        self.assertTrue(STREAM["runs"]["dev"]["official_cli_matches"])
        for scan in stage2.split_ids("dev"):
            with np.load(ROOT / f"runs/stage6a/official_dev/{scan}.npz") as z:
                a, b = cached("dev", scan)
                np.testing.assert_array_equal(z["p_deg"], a)
                np.testing.assert_array_equal(z["class_probs"], b)

    def test_fresh_state_per_scan(self):
        s1, s2 = fired_scan("dev"), stage2.split_ids("dev")[0]
        t1, r1 = (x[:200] for x in data.load_scan(INPUTS[s1]))
        t2, r2 = (x[:200] for x in data.load_scan(INPUTS[s2]))
        alone = stream(GEO.GeometricFusionDetector(INPUTS[s2]), t2, r2)
        d1, d2 = GEO.GeometricFusionDetector(INPUTS[s1]), GEO.GeometricFusionDetector(INPUTS[s2])
        both = []
        for y in range(200):
            d1.step(y, t1[y], r1[y])
            both.append(d2.step(y, t2[y], r2[y]))
        np.testing.assert_array_equal(alone[0], [o[0] for o in both])

    def test_prohibited_metadata_is_ignored(self):
        scan = fired_scan("dev")
        entry = INPUTS[scan]
        tr, rt = (x[:SUMMARY[scan]["onset"] + 3] for x in data.load_scan(entry))
        info = harness.public_info(entry, tr.shape)
        altered = dict(info, scan_id="x", onset_line=5, degradation_class=0, n_lines=10)
        a, b = (stream(GEO.GeometricFusionDetector(i), tr, rt) for i in (info, altered))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


class ProtocolTests(unittest.TestCase):
    def test_base_detector_unchanged(self):
        pol = ROOT / CONFIG["base_policy_config"]
        self.assertEqual(hashlib.sha256(pol.read_bytes()).hexdigest(), CONFIG["base_policy_sha256"])
        self.assertEqual(json.loads(pol.read_text())["tau"], CONFIG["tau_unchanged_stage5b"])
        import stage6_common
        stage6_common.verify_frozen()

    def test_extension_predictions_and_metrics(self):
        for split, ids in (("oof", "fit"), ("dev", "dev")):
            table = stage2.scan_table(ids)
            for s in table:
                with np.load(ROOT / f"runs/stage6a/extension/{split}/{s['id']}.npz") as z, \
                        np.load(ROOT / f"runs/stage5b/policy/{split}/{s['id']}.npz") as b:
                    p, q, p0 = z["p_deg"], z["class_probs"], b["p_deg"]
                self.assertTrue(np.all(p >= p0) and np.all(p <= 1))
                np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-12)
                np.testing.assert_allclose(q[:, 0], 1 - p, atol=1e-12)
            rep = metrics.score_scans(C.scorable(table, C.load(ROOT / f"runs/stage6a/extension/{split}", table)),
                                      CONFIG["tau_unchanged_stage5b"])
            mine = RESULTS[split]["methods"]["stage6a"]["unchanged_stage5b"]
            self.assertEqual(rep["latency_lines"]["mean"], mine["latency_mean"])
            self.assertEqual(rep["macro_f1"], mine["macro_f1"])

    def test_alarm_score_effective_and_clean_peaks_unchanged(self):
        te = RESULTS["threshold_effectiveness"]
        self.assertTrue(all(te.values()) or te["recalibrated_thresholds_equal"])
        self.assertTrue(te["alarm_score_above_all_thresholds"] and te["bo_ceiling_below_alarm_score"])
        for v in SUMMARY.values():
            if v["class"] == 0:
                self.assertEqual(v["n_fired"], 0)
            else:
                self.assertTrue(all(r >= v["onset"] for r in v["fired_rows"]))

    def test_calibration_and_validation_are_excluded(self):
        written = {p.stem for p in (ROOT / "runs/stage6a").rglob("*.npz")}
        self.assertTrue(written <= set(stage2.split_ids("fit")) | set(stage2.split_ids("dev")))
        self.assertFalse(written & set(CAL))


if __name__ == "__main__":
    unittest.main()
