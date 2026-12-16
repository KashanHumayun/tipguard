import json, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.loads((ROOT / p).read_text())

class Stage7(unittest.TestCase):
    def test_thresholds_are_stage6_and_6A_uses_policy_tau(self):
        f, t = J("configs/stage7_frozen.json"), J("configs/stage6_thresholds.json")["tau"]
        for k, v in t.items(): self.assertEqual(f["tau"][k], v)
        self.assertEqual(f["tau"]["geometric_6A"], t["policy"])
    def test_geometric_check(self):
        c = J("reports/stage7_geometric_check.json")
        self.assertTrue(c["PASS"]); self.assertEqual(len(c["scans"]), 5)
        self.assertLess(c["max_G_overall_nm"], 2.0)
        self.assertTrue(all(s["peaks_equal"] and s["rows_above_margin"] == 0 for s in c["scans"].values()))
    def test_frozen_hashes_unchanged(self):
        import hashlib
        for rel, d in J("configs/stage7_frozen.json")["sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), d, rel)
    def test_validation_complete_and_consistent(self):
        R = J("reports/stage7_results.json")
        for n, r in R.items():
            if n.startswith("_"): continue
            self.assertEqual(r["valid"] + r["premature"] + r["missed"], 40, n)
            self.assertEqual(r["far_n"], 10)
            self.assertEqual(len(list((ROOT / f"runs/stage7/validation/{n}").glob("scan_val_*.npz"))), 50, n)
        self.assertEqual(R["policy"]["exact"], 0)
    def test_no_validation_leak_into_frozen(self):
        self.assertFalse((ROOT / "runs/validation").exists())
if __name__ == "__main__": unittest.main()
