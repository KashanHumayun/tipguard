"""Stage 6C tests (official environment). Fit/dev scans and fresh simulations only."""

import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))
import stage3_common as T
import stage5_common as C
import stage6b_common as K
import stage6c_common as P
from stage6c_simulate import simulate_pair
from spm import ROOT, augmented as AG, changeonly as A, data, features, stage2, supervised as S
from evaluation import harness, metrics

SPEC = json.loads((ROOT / "configs/stage6c_spec.json").read_text())
PAIRS = json.loads((ROOT / "reports/stage6c_pairs.json").read_text())
VERIFY = json.loads((ROOT / "reports/stage6c_sim_verification.json").read_text())
TRAIN = json.loads((ROOT / "reports/stage6c_training.json").read_text())
FROZEN = json.loads(P.FROZEN.read_text())
RESULTS = json.loads((ROOT / "reports/stage6c_results.json").read_text())
STREAM = json.loads((ROOT / "reports/stage6c_stream.json").read_text())
BANK = {b: json.loads((ROOT / f"reports/stage6c_bank_{b}.json").read_text()) for b in P.BANKS}
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]


class PairTests(unittest.TestCase):
    def test_design(self):
        d = P.pair_design()
        self.assertEqual(d, PAIRS["design"])
        self.assertEqual(len(d), 48)
        self.assertEqual({c: sum(p["class"] == c for p in d) for c in range(1, 5)}, {1: 12, 2: 12, 3: 12, 4: 12})
        self.assertEqual(sum(p["pixel_size_nm"] == 1.0 for p in d), 32)
        self.assertEqual(sum(p["pixel_size_nm"] == 1.0 and p["family"] in ("linear_fibers", "bacteria") for p in d), 24)
        self.assertEqual({p["family"] for p in d}, set(K.FAMILIES))
        self.assertEqual({(p["class"], p["pixel_size_nm"]) for p in d}, {(c, q) for c in range(1, 5) for q in (1.0, 5.0)})
        for p in d:
            for k, (lo, hi) in K.CONFOUNDER_RANGES.items():
                self.assertTrue(lo <= p["confounders"][k] <= hi)

    def test_matching_and_independence(self):
        self.assertTrue(PAIRS["all_pre_onset_rows_identical"])
        self.assertTrue(PAIRS["all_pre_onset_features_identical"])
        self.assertTrue(PAIRS["seeds_distinct"])
        self.assertEqual(PAIRS["seed_collisions"], 0)
        self.assertTrue(PAIRS["unique_surfaces"])
        self.assertEqual(PAIRS["surfaces_equal_to_fit_dev"], 0)
        self.assertEqual(PAIRS["surfaces_shared_with_stage6b_banks"], 0)

    def test_simulator_verification(self):
        self.assertEqual(VERIFY["classes_covered"], [1, 2, 3, 4])
        self.assertTrue(VERIFY["all_within_1e-9_nm"])
        self.assertGreaterEqual(VERIFY["n_bit_identical"], 80)
        self.assertTrue(all(VERIFY["extract_scan_equals_cache"][k] for k in ("features", "base")))

    def test_pair_regenerates_and_features_match(self):
        p = next(q for q in P.pair_design() if q["pixel_size_nm"] == 5.0)
        surface, clean, degraded, meta = simulate_pair(p)
        res = next(r for r in PAIRS["results"] if r["pair_id"] == p["pair_id"])
        sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        self.assertEqual(sha(surface), res["surface_sha256"])
        self.assertEqual(sha(clean["height_trace"]), res["clean_trace_sha256"])
        self.assertEqual(sha(degraded["height_trace"]), res["degraded_trace_sha256"])
        fd, _ = features.extract_scan(degraded["height_trace"], degraded["height_retrace"], p["pixel_size_nm"])
        with np.load(P.RUNS / "pairs" / f"{p['pair_id']}.npz") as z:
            np.testing.assert_array_equal(z["degraded"], fd)
            self.assertEqual(int(z["onset"]), meta["onset_line"])


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = C.fit_scans()
        cls.pairs = P.load_pairs()
        cls.arrays = P.augmented_arrays(cls.scans, cls.pairs)

    def test_class_weight_split_75_25(self):
        x, y, w, origin = self.arrays
        for c in range(5):
            o, s = w[(y == c) & (origin == 0)].sum(), w[(y == c) & (origin == 1)].sum()
            self.assertAlmostEqual(s / (o + s), 0.25, places=12)
        for job in TRAIN["jobs"].values():
            for v in job["weights"].values():
                self.assertAlmostEqual(v["synthetic"] / (v["original"] + v["synthetic"]), 0.25, places=12)

    def test_original_part_unchanged(self):
        x, y, w, origin = self.arrays
        x0, y0, w0 = T.training_arrays(self.scans)
        np.testing.assert_array_equal(x[origin == 0], x0)
        np.testing.assert_array_equal(y[origin == 0], y0)
        np.testing.assert_array_equal(w[origin == 0], w0)

    def test_no_duplicated_pair_rows(self):
        x, y, w, origin = self.arrays
        n_clean = 1024 - S.WARMUP_ROWS
        synthetic_degraded = x[origin == 1][len(self.pairs) * n_clean:]
        self.assertEqual(int(np.sum(y[origin == 1][len(self.pairs) * n_clean:] == 0)), 0)  # no pre-onset rows
        start = 0
        for p, clean, degraded in self.pairs:
            keep = (np.arange(S.WARMUP_ROWS, 1024) >= p["onset"]) & ~P.duplicate_rows(clean, degraded)[S.WARMUP_ROWS:]
            block = synthetic_degraded[start:start + keep.sum()]
            partner = clean[S.WARMUP_ROWS:][keep]
            same = ((block == partner) | (np.isnan(block) & np.isnan(partner))).all(axis=1)
            self.assertFalse(same.any(), p["pair_id"])
            start += keep.sum()
        self.assertEqual(start, len(synthetic_degraded))

    def test_folds_valid_and_features_restricted(self):
        fold_of = C.fold_of()
        for k in range(5):
            job = TRAIN["jobs"][f"fold{k}"]
            self.assertFalse(any(fold_of[i] == k for i in job["train_ids"]))
            self.assertEqual(sorted(job["applied_to"]), sorted(i for i in fold_of if fold_of[i] == k))
        retained = set(A.retained_columns().tolist())
        for name in [""] + [f"_fold{k}" for k in range(5)]:
            with np.load(ROOT / f"models/stage6c_changeonly_aug{name}.npz") as z:
                self.assertTrue(set(z["feature"][~z["leaf"]].tolist()) <= retained)
        self.assertEqual(TRAIN["params"], json.loads((ROOT / "configs/stage5_changeonly.json").read_text())["params"])

    def test_oof_prediction_reproduces(self):
        fold_of = C.fold_of()
        sid = sorted(i for i in fold_of if fold_of[i] == 2)[0]
        model = S.TreeModel.load(ROOT / "models/stage6c_changeonly_aug_fold2.npz")
        p, q = S.run_cached(model, stage2.cached(sid)[1], 1)
        with np.load(P.RUNS / "changeonly_aug/oof" / f"{sid}.npz") as z:
            np.testing.assert_array_equal(z["p_deg"], p)


class FreezeAndResultTests(unittest.TestCase):
    def test_frozen_thresholds_and_configs(self):
        s5 = json.loads((ROOT / "configs/stage5b_policy.json").read_text())
        cfg = json.loads(P.POLICY.read_text())
        self.assertEqual(cfg["weights"], s5["weights"])
        self.assertEqual(cfg["half_life"], s5["half_life"])
        self.assertEqual(cfg["base_detectors"]["gbdt_A"], s5["base_detectors"]["gbdt_A"])
        self.assertEqual(cfg["base_detectors"]["cusum"], s5["base_detectors"]["cusum"])
        self.assertEqual(cfg["base_detectors"]["changeonly"]["model_file"], "models/stage6c_changeonly_aug.npz")
        self.assertEqual({k: cfg["centers"][k] for k in ("gbdt_A", "cusum")}, {k: s5["centers"][k] for k in ("gbdt_A", "cusum")})
        self.assertEqual(cfg["tau"], FROZEN["stage6c"]["tau_1"])
        self.assertEqual(FROZEN["stage6a"]["tau_1"], s5["tau"])
        peaks = FROZEN["stage6c"]["oof_clean_peaks_sorted"]
        self.assertEqual(FROZEN["stage6c"]["tau_1"], metrics.calibrate_threshold(peaks, 0.05))
        for path, digest in FROZEN["files"].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)

    def test_results_match_official_metrics(self):
        scans = stage2.scan_table("dev")
        rows = []
        for s in scans:
            with np.load(P.RUNS / "fused/stage6c/dev" / f"{s['id']}.npz") as z:
                rows.append((z["p_deg"], z["final_class_probs"]))
        rep = metrics.score_scans(C.scorable(scans, rows), FROZEN["stage6c"]["tau_1"])
        self.assertEqual(rep["latency_lines"]["mean"], RESULTS["methods"]["stage6c"]["dev"]["tau_1"]["latency_mean"])
        s6a = json.loads((ROOT / "reports/stage6a_results.json").read_text())["oof"]["methods"]["stage6a"]["unchanged_stage5b"]
        self.assertEqual(RESULTS["methods"]["stage6a"]["oof"]["tau_1"]["latency_mean"], s6a["latency_mean"])  # Stage 6A reproduced
        for n in ("stage6a", "stage6c"):
            self.assertEqual(RESULTS["methods"][n]["oof"]["tau_0"]["false_alarms"], 0)
            self.assertEqual(RESULTS["methods"][n]["oof"]["tau_1"]["false_alarms"], 1)

    def test_adoption_follows_the_rule(self):
        a = RESULTS["adoption"]
        self.assertEqual(a["adopt"], all(v for k, v in a.items() if k not in ("adopt", "decision")))

    def test_banks(self):
        self.assertTrue(BANK["optimisation"]["regenerated_bit_exact"])
        self.assertTrue(BANK["optimisation"]["stage6b_base_outputs_identical"])
        self.assertTrue(BANK["audit2"]["unique_surfaces"])
        self.assertEqual(BANK["audit2"]["surfaces_equal_to_fit_dev"], 0)
        self.assertEqual(BANK["audit2"]["surfaces_shared_with_earlier_banks_or_pairs"], 0)
        strip = lambda d: [{k: v for k, v in s.items() if k != "bank"} for s in d]  # label only
        self.assertEqual(strip(P.bank_design(0, "opt")), strip(K.design("optimisation")))


class StreamingTests(unittest.TestCase):
    def test_official_runner_and_cli(self):
        self.assertEqual(STREAM["dev_differing_from_cached"], [])
        self.assertTrue(STREAM["official_cli_matches"])
        self.assertTrue(all(s["peak_identical"] for s in STREAM["simulation_streaming"]))

    def test_causality_audit(self):
        entry = data.input_entries()[stage2.split_ids("dev")[0]]
        trace, retrace = (x[:200] for x in data.load_scan(entry))
        info = harness.public_info(entry, trace.shape)
        ref = harness.run_scan(AG.AugmentedGeometricDetector, trace, retrace, info)
        harness.audit_causality(AG.AugmentedGeometricDetector, trace, retrace, info, ref, cuts=(1, 95, 96, 150))

    def test_no_calibration_or_validation_data(self):
        written = {p.stem for p in P.RUNS.rglob("*.npz")}
        allowed = set(stage2.split_ids("fit")) | set(stage2.split_ids("dev"))
        sims = {s["scan_id"] for b in P.BANKS for s in P.BANKS[b]()} | {p["pair_id"] for p in P.pair_design()}
        self.assertTrue(written <= allowed | sims)
        self.assertFalse(written & set(CAL))
        self.assertFalse((ROOT / "runs/validation").exists())


if __name__ == "__main__":
    unittest.main()
