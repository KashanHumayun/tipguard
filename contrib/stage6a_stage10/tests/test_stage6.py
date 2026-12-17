"""Stage 6 tests (official environment). Reads the five clean calibration scans and
dev scans; never a degraded calibration scan or a validation scan."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from spm import ROOT, data, frozen as FZ, fusion as F
from evaluation import metrics
import stage6_common as K
import stage6_validate as V

THRESHOLDS = json.loads(K.THRESHOLDS.read_text())
CAL = json.loads((ROOT / "reports/stage6_calibration.json").read_text())
LABELS = data.label_entries("train")
SPLITS = json.loads((ROOT / "configs/splits.json").read_text())["splits"]
INPUTS = data.input_entries()


def stream(detector, trace, retrace):
    out = [detector.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


class FreezeTests(unittest.TestCase):
    def test_frozen_hashes_hold(self):
        frozen = K.verify_frozen()
        for name, d in K.DETECTORS.items():
            for f in d[3]:
                self.assertIn(f, frozen["sha256"])
        for f in ("spm/fusion.py", "spm/supervised.py", "spm/features.py", "spm/detector.py", "spm/bayes.py",
                  "spm/frozen.py", "upstream/code/evaluation/baseline.py"):
            self.assertIn(f, frozen["sha256"])

    def test_provisional_thresholds_are_the_stage5_values(self):
        oof = json.loads((ROOT / "reports/stage5_oof.json").read_text())["tau"]
        p = K.verify_frozen()["provisional_thresholds"]
        for name, key in (("cusum", "cusum_oof"), ("gbdt_A", "gbdt_A"), ("gbdt_B", "gbdt_B"),
                          ("changeonly", "changeonly"), ("bayes_B", "bayes_B"), ("baseline", "baseline")):
            self.assertEqual(p[name], oof[key])
        self.assertEqual(p["policy"], F.load_config()["tau"])

    def test_gbdt_A_entry_point_equals_cached_predictions(self):
        scan = next(s for s in SPLITS["dev"] if LABELS[s]["degradation_class"] == 2)
        p, q = stream(FZ.StandardGBDTDetector(INPUTS[scan]), *data.load_scan(INPUTS[scan]))
        with np.load(ROOT / f"runs/stage3/standard/dev/{scan}.npz") as z:
            np.testing.assert_array_equal(p, z["p_deg"])
            np.testing.assert_array_equal(q, z["class_probs"])


class CalibrationTests(unittest.TestCase):
    def test_only_the_five_clean_calibration_scans_were_streamed(self):
        clean = [s for s in SPLITS["cal"] if LABELS[s]["degradation_class"] == 0]
        self.assertEqual(len(clean), 5)
        self.assertEqual(THRESHOLDS["calibration_scans"], clean)
        written = {p.stem for p in K.RUNS.rglob("*.npz")}
        self.assertEqual(written, set(clean))
        self.assertFalse((ROOT / "runs/validation").exists())

    def test_thresholds_follow_the_official_rule(self):
        for name in K.DETECTORS:
            peaks = []
            for s in THRESHOLDS["calibration_scans"]:
                with np.load(K.RUNS / "cal_clean" / name / f"{s}.npz") as z:
                    self.assertEqual(z["p_deg"].size, 1024)
                    peaks.append(float(z["p_deg"].max()))
            tau = THRESHOLDS["tau"][name]
            self.assertEqual(tau, metrics.calibrate_threshold(peaks, 0.05))
            self.assertEqual(tau, float(np.nextafter(max(peaks), np.inf)))
            self.assertEqual(metrics.false_alarm_rate(peaks, tau), 0.0)
            self.assertEqual(CAL["detectors"][name]["tau"], tau)
            self.assertEqual(THRESHOLDS["spec"][name], K.DETECTORS[name][1])

    def test_runner_output_equals_direct_streaming(self):
        scan = THRESHOLDS["calibration_scans"][1]
        p, q = stream(F.FusionDetector(INPUTS[scan]), *data.load_scan(INPUTS[scan]))
        with np.load(K.RUNS / "cal_clean/policy" / f"{scan}.npz") as z:
            np.testing.assert_array_equal(p, z["p_deg"])
            np.testing.assert_array_equal(q, z["class_probs"])


class ValidationScriptTests(unittest.TestCase):
    def test_dry_run_checks_pass_and_nothing_was_run(self):
        V.check()
        self.assertFalse(V.OUT.exists())
        self.assertFalse((ROOT / "reports/validation_results.json").exists())

    def test_script_refuses_without_a_mode(self):
        done = subprocess.run([sys.executable, str(ROOT / "scripts/stage6_validate.py")], capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse(V.OUT.exists())

    def test_selection_rule(self):
        r = lambda far, ok, lat: {"false_alarm_rate_clean": far, "meets_far_target": ok, "latency_lines": {"mean": lat}}
        res = {"null": r(0, True, 500), "a": r(0, True, 300), "b": r(0.1, False, 200), "policy": r(0, True, 250)}
        self.assertEqual(V.select(res)["selected"], "policy")
        res = {"null": r(0, True, 500), "a": r(0.2, False, 300), "b": r(0.1, False, 320), "c": r(0.1, False, 250)}
        out = V.select(res)
        self.assertIsNone(out["selected"])
        self.assertEqual(out["tradeoff_pareto_front"], ["c"])  # c dominates b and a


if __name__ == "__main__":
    unittest.main()
