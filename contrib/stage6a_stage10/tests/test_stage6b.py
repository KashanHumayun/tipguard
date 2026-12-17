"""Stage 6B tests (official environment). Fit/dev scans and fresh simulations only."""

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
import stage5b_common as B
import stage6b_common as K
from stage6b_simulate import simulate, record
from spm import ROOT, data, fusion as F, geometric as GEO, stage2
from evaluation import harness, metrics

SPEC = json.loads((ROOT / "configs/stage6b_spec.json").read_text())
FROZEN = json.loads(K.FROZEN.read_text())
BO = json.loads((ROOT / "reports/stage6b_bo.json").read_text())
RESULTS = json.loads((ROOT / "reports/stage6b_results.json").read_text())
NESTED = json.loads((ROOT / "reports/stage6b_nested.json").read_text())
VERIFY = json.loads((ROOT / "reports/stage6b_sim_verification.json").read_text())
PROV = {b: json.loads((ROOT / f"reports/stage6b_sim_{b}.json").read_text()) for b in ("optimisation", "audit")}
CAL = json.loads((ROOT / "configs/splits.json").read_text())["splits"]["cal"]


class ObjectiveTests(unittest.TestCase):
    def test_risk_formula(self):
        self.assertEqual(K.risk(100, 200), 0.25 * 300 + 0.5 * 200)
        self.assertEqual(K.risk(200, 100), K.risk(100, 200))
        self.assertEqual(K.risk(150, 150), 150)

    def test_history_entries_follow_the_definitions(self):
        for search in ("risk_aware_bo", "sobol"):
            h = BO[search]
            self.assertEqual(len(h), B.BUDGET)
            for e in h:
                self.assertAlmostEqual(e["R"], K.risk(e["J0"], e["J1"]), places=9)
                self.assertAlmostEqual(e["F"], e["R"] + 1024 * max(0.0, e["r"] - 0.05), places=9)
                self.assertEqual(e["feasible"], e["r"] <= 0.05 + 1e-12)
                self.assertEqual(e["J0"], e["points"]["0"]["latency_mean"])
                self.assertEqual(e["points"]["0"]["false_alarms"], 0)
                self.assertEqual(e["points"]["1"]["false_alarms"], 1)
                self.assertAlmostEqual(e["r"] * 120, round(e["r"] * 120), places=9)

    def test_incumbent_rule(self):
        for search in ("risk_aware_bo", "sobol"):
            h = BO[search]
            best = BO["incumbents"][search]
            feasible = [e for e in h if e["feasible"]]
            if best is None:
                self.assertEqual(feasible, [])
                continue
            self.assertTrue(h[best]["feasible"])
            self.assertEqual(h[best]["R"], min(e["R"] for e in feasible))
            self.assertEqual(K.incumbent(h), best)
        synthetic = [{"feasible": False, "R": 1.0, "J0": 1, "J1": 1, "points": {"1": {"premature": 0}}},
                     {"feasible": True, "R": 5.0, "J0": 5, "J1": 5, "points": {"1": {"premature": 0}}}]
        self.assertEqual(K.incumbent(synthetic), 1)
        self.assertIsNone(K.incumbent(synthetic[:1]))

    def test_bo_design_matches_stage5b(self):
        h = BO["risk_aware_bo"]
        self.assertEqual([e["source"] for e in h[:3]], ["anchor:gbdt_A", "anchor:changeonly", "anchor:cusum"])
        self.assertEqual([e["source"] for e in h[3:11]], ["sobol"] * 8)
        self.assertEqual([e["source"] for e in h[11:]], ["ei"] * 21)
        for a, b in zip(h[3:11], BO["sobol"][:8]):  # Sobol search shares its first 8 points
            self.assertEqual((a["w_A"], a["w_C"], a["half_life"]), (b["w_A"], b["w_C"], b["half_life"]))

    def test_evaluation_reproduces_a_history_entry(self):
        oof = B.Bank("oof")
        sc, bases, gs = K.load_sim("optimisation")
        prob = K.Problem(oof, K.load_g("oof", oof.scans), K.ArrayBank(sc, bases), gs)
        e = BO["risk_aware_bo"][BO["incumbents"]["risk_aware_bo"] or 0]
        _, res = prob.evaluate(e["w_A"], e["w_C"], e["half_life"])
        for k in ("J0", "J1", "R", "r", "F"):
            self.assertEqual(res[k], e[k])

    def test_geometric_extension_semantics(self):
        p = np.array([0.0, 0.2, 0.5, 0.3])
        final = np.array([0.7, 0.1, 0.1, 0.05, 0.05])
        (p2, f2), = K.extend([(p.copy(), final)], [np.array([-np.inf, 3.0, 1.0, 2.5])])
        np.testing.assert_array_equal(p2, [0.0, 0.999, 0.5, 0.999])
        np.testing.assert_allclose(f2, GEO.apply(0.3, final, 2.5)[1])
        self.assertEqual(GEO.MARGIN_NM, 2.0)


class SimulationTests(unittest.TestCase):
    def test_simulator_reproduces_official_scans(self):
        self.assertTrue(VERIFY["all_regenerated_bit_exact"])
        self.assertGreaterEqual(len(VERIFY["regeneration"]), 20)
        self.assertTrue(all(r["identical"] for r in VERIFY["recorder_vs_stored_dev_base_predictions"]))

    def test_design_balanced_and_within_official_ranges(self):
        for bank in ("optimisation", "audit"):
            d = K.design(bank)
            self.assertEqual(d, PROV[bank]["design"])
            self.assertEqual(len(d), 120)
            cells = {}
            for s in d:
                cells[(s["family"], s["pixel_size_nm"])] = cells.get((s["family"], s["pixel_size_nm"]), 0) + 1
                for k, (lo, hi) in K.CONFOUNDER_RANGES.items():
                    self.assertTrue(lo <= s["confounders"][k] <= hi)
                self.assertTrue(s["line_rate_hz"] == 1.0 if s["pixel_size_nm"] == 5 else 1.5 <= s["line_rate_hz"] <= 2.5)
            self.assertEqual(set(cells.values()), {10})
            self.assertEqual(len(cells), 12)

    def test_seeds_and_surfaces_independent(self):
        self.assertTrue(VERIFY["seeds"]["all_distinct"])
        self.assertEqual(VERIFY["seeds"]["collisions_with_fit_dev_manifest_seeds"], 0)
        for bank in ("optimisation", "audit"):
            self.assertTrue(PROV[bank]["unique_surfaces"])
            self.assertEqual(PROV[bank]["surfaces_equal_to_fit_dev"], 0)
        self.assertEqual(PROV["audit"]["surfaces_shared_with_optimisation_bank"], 0)

    def test_simulation_regenerates_and_records_exactly(self):
        spec = K.design("optimisation")[10]  # a 5 nm scan
        surface, scan = simulate(spec)
        res = next(r for r in PROV["optimisation"]["results"] if r["scan_id"] == spec["scan_id"])
        sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        self.assertEqual(sha(scan["height_trace"]), res["trace_sha256"])
        self.assertEqual(sha(surface), res["surface_sha256"])
        p, q, g = record(scan["height_trace"], scan["height_retrace"], K.sim_info(spec))
        with np.load(K.RUNS / "sim/optimisation" / f"{spec['scan_id']}.npz") as z:
            np.testing.assert_array_equal(z["p"], p)
            np.testing.assert_array_equal(z["G"], g)

    def test_sim_info_is_public_only(self):
        info = K.sim_info(K.design("optimisation")[0])
        self.assertLessEqual(set(info) - {"n_lines", "n_columns"}, set(harness.PUBLIC_FIELDS))


class ProtocolTests(unittest.TestCase):
    def test_frozen_comparators_and_policy_config(self):
        comps = FROZEN["comparators"]
        self.assertEqual(set(comps), {"stage6a", "fixed_60_40", "risk_aware_bo", "sobol"})
        f = comps["fixed_60_40"]
        self.assertEqual((f["w_A"], f["w_C"], f["half_life"]), (0.0, 0.6, K.HALF_LIFE_5B))
        self.assertAlmostEqual(f["w_U"], 0.4, places=12)
        s5 = json.loads((ROOT / "configs/stage5b_policy.json").read_text())
        self.assertEqual(comps["stage6a"]["w_A"], s5["weights"]["gbdt_A"])
        self.assertEqual(comps["stage6a"]["tau_1"], s5["tau"])  # geometric never fires on fitting-clean
        # risk-aware search failed: nothing frozen, no policy config written, Stage 6A retained
        self.assertIsNone(comps["risk_aware_bo"])
        self.assertIsNone(comps["sobol"])
        self.assertFalse((ROOT / "configs/stage6b_policy.json").exists())
        self.assertTrue(FROZEN["status"]["risk_aware_bo"].startswith("failed"))

    def test_results_consistent_with_frozen_and_metrics(self):
        for n, m in RESULTS["methods"].items():
            c = FROZEN["comparators"][n]
            self.assertEqual(m["optimisation"]["tau_1"]["far"], c["r"])
            self.assertEqual(m["oof"]["tau_1"]["false_alarms"], 1)
            self.assertEqual(m["oof"]["tau_0"]["false_alarms"], 0)
            self.assertAlmostEqual(m["oof"]["R"], c["R"], places=9)
        scans = stage2.scan_table("dev")
        import stage5_common as C
        rows = []
        for s in scans:
            with np.load(K.RUNS / "policies/stage6a/dev" / f"{s['id']}.npz") as z:
                rows.append((z["p_deg"], z["final_class_probs"]))
        rep = metrics.score_scans(C.scorable(scans, rows), FROZEN["comparators"]["stage6a"]["tau_1"])
        self.assertEqual(rep["latency_lines"]["mean"], RESULTS["methods"]["stage6a"]["dev"]["tau_1"]["latency_mean"])
        s6a = json.loads((ROOT / "reports/stage6a_results.json").read_text())["dev"]["methods"]["stage6a"]["unchanged_stage5b"]
        self.assertEqual(rep["latency_lines"]["mean"], s6a["latency_mean"])  # Stage 6A reproduced

    def test_nested_folds_disjoint_and_complete(self):
        self.assertEqual(sum(f["n_test"] for f in NESTED["folds"]), 100)
        self.assertEqual(len(NESTED["folds"]), 5)
        for n, v in NESTED["pooled"].items():
            self.assertAlmostEqual(v["R"], K.risk(v["J0"], v["J1"]), places=9)

    def test_adoption_follows_the_rule(self):
        a = RESULTS["adoption"]
        checks = [v for k, v in a.items() if k not in ("adopt", "decision")]
        self.assertEqual(a["adopt"], all(checks))

    def test_failure_is_not_silently_relaxed(self):
        for search in ("risk_aware_bo", "sobol"):
            self.assertFalse(any(e["feasible"] for e in BO[search]))
            self.assertIsNone(BO["incumbents"][search])
        for f in NESTED["folds"]:  # nested procedure falls back to Stage 6A
            for search in ("risk_aware_bo", "sobol"):
                self.assertFalse(f[search]["feasible_found"])
                self.assertEqual(f[search]["params"], f["stage6a"]["params"])
        self.assertFalse(RESULTS["adoption"]["adopt"])
        self.assertIn("retain Stage 6A", RESULTS["adoption"]["decision"])

    def test_audit_bank_scored_once_for_frozen_comparators(self):
        self.assertEqual(set(RESULTS["methods"]), {"stage6a", "fixed_60_40"})
        for m in RESULTS["methods"].values():
            self.assertEqual(m["audit"]["tau_1"]["n"], 120)
            lo, hi = m["audit"]["tau_1"]["wilson_95"]
            self.assertTrue(lo <= m["audit"]["tau_1"]["far"] <= hi)

    def test_no_calibration_or_validation_data(self):
        written = {p.stem for p in K.RUNS.rglob("*.npz")}
        allowed = set(stage2.split_ids("fit")) | set(stage2.split_ids("dev"))
        sims = {s["scan_id"] for b in ("optimisation", "audit") for s in K.design(b)}
        self.assertTrue(written <= allowed | sims)
        self.assertFalse(written & set(CAL))
        self.assertFalse((ROOT / "runs/validation").exists())


if __name__ == "__main__":
    unittest.main()
