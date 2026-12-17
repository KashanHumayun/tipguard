import hashlib, json, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.loads((ROOT / p).read_text())
D7 = ROOT / "runs/stage7/validation"; D8 = ROOT / "runs/stage8/val"
def val(n):
    d = D7 / n if n in ("baseline", "policy", "geometric_6A") else D8 / n
    return {e["scan_id"]: np.load(d / f"{e['scan_id']}.npz")["p_deg"] for e in J("upstream/data/release/val/manifest_val.json")}

class Stage8(unittest.TestCase):
    def test_frozen_hashes(self):
        for rel, d in J("configs/stage8_frozen.json")["sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), d, rel)
    def test_thresholds(self):
        t = J("configs/stage8_thresholds.json"); s6 = J("configs/stage6_thresholds.json")["tau"]
        self.assertEqual(t["tau_B_pooled_40scans"]["baseline"], 0.5000257179162494)   # README value
        for n, k in (("baseline", "baseline"), ("policy", "policy"), ("geometric_6A", "policy")):
            self.assertEqual(t["tau_A_stage6_5scans"][n], s6[k])
        self.assertEqual(t["tau_A_stage6_5scans"]["baseline_G"], t["tau_A_stage6_5scans"]["baseline"])
    def test_calibration_uses_40_clean(self):
        c = J("reports/stage8_calibration.json")
        for n, r in c.items():
            self.assertEqual(len(r["peaks"]), 40, n); self.assertEqual(r["tau_B"], r["official_cli_tau_B"])
            self.assertEqual(r["n_clean_at_or_above_tauB"], 2 if n != "geometric_alone" else 0, n)
        self.assertTrue(all(p == 0.0 for p in c["geometric_alone"]["peaks"].values()))
    def test_fixed_6040_config(self):
        w = J("configs/stage8_fixed6040.json")["weights"]
        self.assertEqual(w, {"gbdt_A": 0.0, "changeonly": 0.6, "cusum": 0.4})
        self.assertEqual(J("configs/stage8_fixed6040.json")["half_life"], J("configs/stage5b_policy.json")["half_life"])
    def test_geometric_rule_consistency(self):
        P5, P6, Pg, Pf, PfG = val("policy"), val("geometric_6A"), val("geometric_alone"), val("fixed6040"), val("fixed6040_G")
        for s in P5:
            fire = P6[s] == 0.999
            self.assertTrue(np.array_equal(fire, Pg[s] == 0.999), s)
            self.assertTrue(np.array_equal(P6[s][~fire], P5[s][~fire]), s)
            self.assertTrue(np.array_equal(PfG[s][~fire], Pf[s][~fire]), s)
            self.assertTrue(np.all(np.isin(Pg[s], [0.0, 0.999])), s)
    def test_stage7_results_untouched_and_reproduced(self):
        R7 = J("reports/stage7_results.json"); R8 = J("reports/stage8_results.json")["results"]["A"]
        for n in ("baseline", "policy", "geometric_6A"):
            for k in ("mean", "median", "valid", "premature", "missed", "exact", "macro_f1"):
                self.assertAlmostEqual(R7[n][k], R8[n][k], places=9)
    def test_contributions_add_up(self):
        for pr, c in J("reports/stage8_results.json")["contributions"].items():
            tot = sum(c[k]["mean"] for k in ("geometric_rule", "fusion_of_frozen_components_fixed_6040", "bayesian_optimised_weights_vs_fixed_6040"))
            self.assertAlmostEqual(tot, c["total_baseline_minus_6A"]["mean"], places=9)
    def test_no_hidden_data(self):
        self.assertFalse(any("test" in p.name for p in (ROOT / "upstream/data").iterdir() if p.is_dir() and p.name not in ("gated", "release")))
if __name__ == "__main__": unittest.main()
