"""Stage 5B tests. Run after the Stage 5B scripts, with the official environment
(the BO reproducibility test runs only where scikit-learn is importable).

No calibration or validation scan is read.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from spm import ROOT, data, fusion as F, stage2
from evaluation import harness, metrics
import stage5_common as C
import stage5b_common as B

CONFIG = F.load_config()
SPEC = B.SPEC
BO = json.loads((ROOT / "reports/stage5b_bo.json").read_text())
RESULTS = json.loads((ROOT / "reports/stage5b_results.json").read_text())
STREAM = json.loads((ROOT / "reports/stage5b_stream.json").read_text())
STAGE5_OOF = json.loads((ROOT / "reports/stage5_oof.json").read_text())
INPUTS = data.input_entries()
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def sample_scans(split="dev"):
    out = {}
    for s in sorted(stage2.scan_table(split), key=lambda s: s["id"]):
        out.setdefault((s["class"], s["pitch"]), s)
    return [out[k] for k in sorted(out)]


def stored(split, scan_id):
    with np.load(B.RUNS / "policy" / split / f"{scan_id}.npz") as z:
        return z["p_deg"], z["class_probs"]


def stream(detector, trace, retrace):
    out = [detector.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def toy_policy(w=(0.2, 0.5, 0.3), h=4.0):
    return {"weights": dict(zip(F.BASES, w)), "half_life": h,
            "centers": {"gbdt_A": 0.9, "changeonly": 0.8, "cusum": 0.7}}


class TransformTests(unittest.TestCase):
    def test_frozen_constants_match_the_implementation(self):
        self.assertEqual(F.CLIP, 4.0)
        self.assertEqual(F.EPS, 1e-12)
        self.assertEqual(F.WARMUP_ROWS, 96)
        self.assertIn("clip(logit(clip(p_m(t), 1e-12, 1 - 1e-12)) - logit(tau_m), -4, +4)", SPEC["score_alignment"]["transform"])
        self.assertEqual(B.BUDGET, 32)
        self.assertEqual(SPEC["bayesian_optimisation"]["iterations"] + B.N_SOBOL + 3, B.BUDGET)
        self.assertEqual(CONFIG["clip"], F.CLIP)
        self.assertEqual(CONFIG["centers"], B.centers())

    def test_centres_are_the_base_detectors_oof_thresholds(self):
        for b, key in B.OOF_TAU_KEY.items():
            self.assertEqual(CONFIG["centers"][b], STAGE5_OOF["tau"][key])

    def test_centered_logit(self):
        lt = F.logit(0.8)
        self.assertAlmostEqual(F.centered(0.8, lt), 0.0, places=12)
        self.assertEqual(F.centered(0.0, lt), -F.CLIP)       # zero CUSUM statistic: bounded, not -inf
        self.assertEqual(F.centered(1.0, lt), F.CLIP)
        self.assertAlmostEqual(F.centered(0.9, lt), math.log(9) - math.log(4), places=12)
        values = np.linspace(0.01, 0.99, 500)
        u = [F.centered(v, lt) for v in values]
        self.assertTrue(np.all(np.diff(u) >= 0))
        # CUSUM: p = s / (1 + s) so u = log(s / s_tau)
        s, s_tau = 2.5, 0.7 / 0.3
        self.assertAlmostEqual(F.centered(s / (1 + s), F.logit(0.7)), math.log(s / s_tau), places=12)

    def test_smoothing_half_life(self):
        self.assertEqual(F.smoothing(0), 1.0)
        for h in (0.5, 4.0, 31.9):
            self.assertAlmostEqual((1 - F.smoothing(h)) ** h, 0.5, places=12)
        with self.assertRaises(ValueError):
            F.smoothing(33)
        with self.assertRaises(ValueError):
            F.smoothing(-1)

    def test_invalid_policies_are_refused(self):
        for bad in (toy_policy((0.5, 0.6, -0.1)), toy_policy((0.5, 0.2, 0.2)), toy_policy(h=40.0)):
            with self.assertRaises(ValueError):
                F.FusionCore(bad)

    def test_conditional_class_distribution(self):
        np.testing.assert_allclose(F.conditional([0.5, 0.1, 0.2, 0.1, 0.1]), [0.2, 0.4, 0.2, 0.2])
        np.testing.assert_array_equal(F.conditional([1.0, 0, 0, 0, 0]), np.full(4, 0.25))


class FusionTests(unittest.TestCase):
    def test_fusion_by_hand(self):
        pol = toy_policy()
        core = F.FusionCore(pol)
        rng = np.random.default_rng(0)
        state, a = None, F.smoothing(pol["half_life"])
        for t in range(200):
            ps = rng.uniform(0, 1, 3)
            qs = [np.r_[1 - p, p * rng.dirichlet(np.ones(4))] for p in ps]
            p, q = core.step(ps, qs)
            if t < 96:
                self.assertEqual(p, 0.0)
                np.testing.assert_array_equal(q, F.CLEAN_OUTPUT)
                continue
            u = [min(max(math.log(v / (1 - v)) - math.log(c / (1 - c)), -4), 4)
                 for v, c in zip(ps, (0.9, 0.8, 0.7))]
            x = 0.2 * u[0] + 0.5 * u[1] + 0.3 * u[2]
            state = x if state is None else a * x + (1 - a) * state
            self.assertAlmostEqual(p, 1 / (1 + math.exp(-state)), places=12)
            mix = sum(w * qq[1:] / qq[1:].sum() for w, qq in zip((0.2, 0.5, 0.3), qs))
            np.testing.assert_allclose(q, np.r_[1 - p, p * mix], atol=1e-12)
            self.assertAlmostEqual(q.sum(), 1.0, places=12)

    def test_warm_up_is_clean_whatever_the_inputs(self):
        core = F.FusionCore(toy_policy())
        for _ in range(96):
            p, q = core.step([1.0, 1.0, 1.0], [np.r_[0, 1, 0, 0, 0]] * 3)
            self.assertEqual(p, 0.0)
            np.testing.assert_array_equal(q, F.CLEAN_OUTPUT)

    def test_fast_path_equals_row_by_row_core(self):
        bank = B.Bank("oof", C.fit_scans()[::9])
        for w_a, w_c, h in ((1, 0, 0), (0.2, 0.5, 7.3), (0.0, 0.3, 31.0), (CONFIG["weights"]["gbdt_A"],
                                                                        CONFIG["weights"]["changeonly"], CONFIG["half_life"])):
            pol = B.policy(w_a, w_c, h)
            for (p, q), (pf, final) in zip(bank.reference(pol), bank.outputs(pol)):
                np.testing.assert_array_equal(p, pf)
                np.testing.assert_array_equal(q[-1], final)

    def test_anchors_reproduce_the_base_detectors(self):
        bank = B.Bank("oof")
        for name, (w_a, w_c) in (("gbdt_A", (1, 0)), ("changeonly", (0, 1)), ("cusum_oof", (0, 0))):
            pol = B.policy(w_a, w_c, 0.0)
            fused = bank.outputs(pol)
            base = C.load(ROOT / {"gbdt_A": "runs/stage3/standard/oof", "changeonly": "runs/stage5/changeonly/oof",
                                  "cusum_oof": "runs/stage5/cusum/oof"}[name], bank.scans)
            for k in (0, 1, 2):
                pts = B.operating_points(bank.scans, fused, (k,))[str(k)]
                tau_f = pts["tau"]
                tau_b = STAGE5_OOF["operating_points"][name][str(k)]["tau"]
                for (pf, ff), (pb, fb) in zip(fused, base):
                    self.assertEqual(metrics.predicted_onset(pf, tau_f), metrics.predicted_onset(pb, tau_b))
                    self.assertEqual(int(np.argmax(ff[1:])), int(np.argmax(fb[1:])))
                for f in ("latency_mean", "valid", "premature", "missed", "macro_f1"):
                    self.assertEqual(pts[f], STAGE5_OOF["operating_points"][name][str(k)][f])

    def test_stored_predictions_are_valid(self):
        for split, ids in (("oof", "fit"), ("fit", "fit"), ("dev", "dev")):
            for s in stage2.scan_table(ids):
                p, q = stored(split, s["id"])
                self.assertTrue(np.all((p >= 0) & (p < 1)))
                self.assertTrue(np.all(q >= 0))
                np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-12)
                np.testing.assert_allclose(q[:, 0], 1 - p, atol=1e-12)
                np.testing.assert_array_equal(p[:96], 0)


class CausalityAndConsistencyTests(unittest.TestCase):
    def test_official_causality_audit(self):
        for scan in (s for s in sample_scans() if s["class"] in (2, 4)):
            entry = INPUTS[scan["id"]]
            trace, retrace = (x[:400] for x in data.load_scan(entry))
            info = harness.public_info(entry, trace.shape)
            reference = harness.run_scan(F.FusionDetector, trace, retrace, info)
            self.assertGreater(reference["p_deg"].max(), 0)
            harness.audit_causality(F.FusionDetector, trace, retrace, info, reference, cuts=(60, 95, 96, 103, 150, 300))
            short = harness.run_scan(F.FusionDetector, trace, retrace, info, stop_after=222)
            np.testing.assert_array_equal(short["p_deg"], reference["p_deg"][:223])
            np.testing.assert_array_equal(short["class_probs"], reference["class_probs"][:223])

    def test_streaming_equals_cached(self):
        for split, scan in [("fit", s) for s in sample_scans("fit")[::5]] + [("dev", s) for s in sample_scans("dev")[1::4]]:
            p, q = stream(F.FusionDetector(INPUTS[scan["id"]]), *data.load_scan(INPUTS[scan["id"]]))
            a, b = stored(split, scan["id"])
            np.testing.assert_array_equal(p, a)
            np.testing.assert_array_equal(q, b)

    def test_fresh_state_per_scan(self):
        first, second = sample_scans()[3], sample_scans()[6]
        ta, ra = (x[:250] for x in data.load_scan(INPUTS[first["id"]]))
        tb, rb = (x[:250] for x in data.load_scan(INPUTS[second["id"]]))
        alone = stream(F.FusionDetector(INPUTS[second["id"]]), tb, rb)
        da, db = F.FusionDetector(INPUTS[first["id"]]), F.FusionDetector(INPUTS[second["id"]])
        out = []
        for y in range(250):  # interleaved: no state shared between instances
            da.step(y, ta[y], ra[y])
            out.append(db.step(y, tb[y], rb[y]))
        np.testing.assert_array_equal(alone[0], [o[0] for o in out])
        np.testing.assert_array_equal(alone[1], [o[1] for o in out])

    def test_order_and_pitch_are_checked(self):
        entry = INPUTS[sample_scans()[0]["id"]]
        detector = F.FusionDetector(entry)
        trace, retrace = data.load_scan(entry)
        with self.assertRaises(ValueError):
            detector.step(1, trace[1], retrace[1])
        with self.assertRaises(ValueError):
            F.FusionDetector(dict(entry, pixel_size_nm=2.0))

    def test_prohibited_metadata_is_ignored(self):
        scan = sample_scans()[5]
        entry = INPUTS[scan["id"]]
        trace, retrace = data.load_scan(entry)
        info = harness.public_info(entry, trace.shape)
        altered = dict(info, scan_id="other", sample_source="other", sample_category="other",
                       onset_line=5, degradation_class=3, seed=1, n_lines=10)
        a, b = (stream(F.FusionDetector(i), trace[:300], retrace[:300]) for i in (info, altered))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_official_runner_output_equals_cached(self):
        for split in ("dev", "fit"):
            for scan_id in stage2.split_ids(split):
                with np.load(B.RUNS / f"official_policy_{split}/{scan_id}.npz") as z:
                    p, q = stored(split, scan_id)
                    np.testing.assert_array_equal(z["p_deg"], p)
                    np.testing.assert_array_equal(z["class_probs"], q)
            self.assertEqual(STREAM["runs"][split]["scans_differing_from_cached"], [])
        self.assertTrue(STREAM["runs"]["dev"]["official_cli_matches"])


class ProtocolTests(unittest.TestCase):
    def test_threshold_follows_the_official_rule_on_oof_fused_peaks(self):
        peaks = [stored("oof", s["id"])[0].max() for s in C.fit_scans() if not s["class"]]
        self.assertEqual(len(peaks), 20)
        self.assertEqual(CONFIG["tau"], metrics.calibrate_threshold(peaks, 0.05))
        self.assertEqual(RESULTS["tau"]["policy"], CONFIG["tau"])

    def test_bo_history_follows_the_protocol(self):
        h = BO["history"]
        self.assertEqual(len(h), B.BUDGET)
        self.assertEqual([e["source"] for e in h[:3]], ["anchor:gbdt_A", "anchor:changeonly", "anchor:cusum"])
        self.assertEqual([e["source"] for e in h[3:11]], ["sobol"] * 8)
        self.assertEqual([e["source"] for e in h[11:]], ["ei"] * 21)
        for e in h[:11]:
            self.assertIsNone(e["gp"])
        for e in h[11:]:
            for key in ("mean", "sd_latent", "ei", "kernel"):
                self.assertIn(key, e["gp"])
        for e in h:
            self.assertGreaterEqual(min(e["w_A"], e["w_C"], e["w_U"]), 0)
            self.assertAlmostEqual(e["w_A"] + e["w_C"] + e["w_U"], 1, places=12)
            self.assertTrue(0 <= e["half_life"] <= 32)
            self.assertEqual(e["objective"], e["points"]["1"]["latency_mean"])
        # frozen rule: lowest k = 1 latency; ties: lower k = 0 latency, fewer premature, earlier
        rule = min(range(len(h)), key=lambda i: (h[i]["points"]["1"]["latency_mean"], h[i]["points"]["0"]["latency_mean"],
                                                 h[i]["points"]["1"]["premature"], i))
        self.assertEqual(rule, BO["selected_index"])
        for i, e in enumerate(h):
            self.assertEqual(e["incumbent_index"], min(range(i + 1), key=lambda j: (
                h[j]["points"]["1"]["latency_mean"], h[j]["points"]["0"]["latency_mean"], h[j]["points"]["1"]["premature"], j)))
        best = h[BO["selected_index"]]
        self.assertEqual((CONFIG["weights"]["gbdt_A"], CONFIG["weights"]["changeonly"], CONFIG["half_life"]),
                         (best["w_A"], best["w_C"], best["half_life"]))
        self.assertTrue(all(e["objective"] >= best["objective"] for e in h))

    def test_adoption_follows_the_frozen_rule(self):
        anchors = {n: BO["history"][i]["points"] for i, n in enumerate(("gbdt_A", "changeonly", "cusum"))}
        strongest = min(anchors, key=lambda n: anchors[n]["1"]["latency_mean"])
        self.assertEqual(strongest, BO["strongest_individual"])
        c, s = BO["history"][BO["selected_index"]]["points"], anchors[strongest]
        checks = {"k1_at_least_20_rows_lower": c["1"]["latency_mean"] <= s["1"]["latency_mean"] - 20,
                  "k0_not_higher": c["0"]["latency_mean"] <= s["0"]["latency_mean"],
                  "premature_at_most_5_more": c["1"]["premature"] <= s["1"]["premature"] + 5}
        self.assertEqual(checks, BO["adoption_checks"])
        self.assertEqual(all(checks.values()), BO["adopted"])

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn (ml-env) needed to rerun the BO")
    def test_bo_is_reproducible(self):
        import stage5b_bo
        again = stage5b_bo.run(B.Bank("oof"))
        for a, b in zip(again, BO["history"]):
            for key in ("source", "w_A", "w_C", "w_U", "half_life", "objective", "incumbent_index"):
                self.assertEqual(a[key], b[key])
            if b["gp"]:
                self.assertEqual(a["gp"]["ei"], b["gp"]["ei"])

    def test_metrics_reproduce_from_stored_predictions(self):
        for split, ids in (("oof", "fit"), ("dev", "dev")):
            table = stage2.scan_table(ids)
            report = metrics.score_scans(C.scorable(table, C.load(B.RUNS / "policy" / split, table)), CONFIG["tau"])
            for field in ("latency_lines", "trigger_outcomes_degraded", "macro_f1", "false_alarm_rate_clean"):
                self.assertEqual(report[field], RESULTS["results"]["policy"][split][field])

    def test_calibration_and_validation_are_excluded(self):
        with self.assertRaises(PermissionError):
            stage2.cached(CAL[0])
        written = {p.stem for p in B.RUNS.rglob("*.npz")}
        self.assertTrue(written <= set(stage2.split_ids("fit")) | set(stage2.split_ids("dev")))
        self.assertFalse(written & set(CAL))

    def test_base_detectors_were_not_retrained(self):
        before = {}
        for line in (ROOT / "logs/stage5b_prior_artifacts_sha256_before.txt").read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            before[path] = digest
        for path in ("models/stage3_standard.npz", "models/stage5_changeonly.npz", "configs/detector_cusum.json",
                     "configs/stage3_standard.json", "configs/stage5_changeonly.json", "reports/stage5_oof.json",
                     "reports/stage5_selection.json"):
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), before[path])
        for b in F.BASES:
            for split in ("oof", "dev"):
                for s in stage2.scan_table("fit" if split == "oof" else "dev")[::7]:
                    rel = f"{SPEC['base_detectors'][b][split]}/{s['id']}.npz"
                    self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), before[rel])


if __name__ == "__main__":
    unittest.main()
