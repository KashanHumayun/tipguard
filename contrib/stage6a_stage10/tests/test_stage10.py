"""Stage 10: change point, descriptors, wrapper pass-through, separation of the synthetic splits, freeze."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage10_common as K  # noqa: E402
from spm import classify as C  # noqa: E402


class Stage10(unittest.TestCase):
    def test_change_point_on_a_step(self):
        p = np.zeros(1024)
        p[96:600] = 0.02
        p[600:] = 0.9
        G = np.full(1024, -1.0)
        for m in C.CANDIDATES:
            self.assertEqual(C.change_point(p, G, 0.25, m), 600, m)
        G[590] = 5.0
        self.assertEqual(C.change_point(p, G, 0.25, "geo_shift_free"), 590)
        self.assertEqual(C.change_point(np.zeros(1024), G, 0.25, "geo_shift_free"), -1)

    def test_shift_can_differ_from_first_alarm(self):
        p = np.full(1024, 0.02)
        p[200] = 0.9                       # isolated early alarm
        p[700:] = 0.9
        G = np.full(1024, -1.0)
        self.assertEqual(C.change_point(p, G, 0.25, "first_alarm"), 200)
        self.assertEqual(C.change_point(p, G, 0.25, "shift_free"), 700)
        self.assertLessEqual(C.change_point(p, G, 0.25, "shift_bounded"), 200)

    def test_descriptors_are_finite_and_complete(self):
        rng = np.random.default_rng(0)
        ev = C.RowEvidence(1.0)
        for _ in range(1024):
            a = rng.normal(0, 0.1, 1024)
            ev.step(a, a + rng.normal(0, 0.05, 1024))
        for k in (0, 500, 1023):
            x = C.descriptors(ev, k)
            self.assertEqual(x.shape, (len(C.DESCRIPTORS),))
            self.assertTrue(np.isfinite(x).all())

    def test_splits_are_disjoint(self):
        seen = {}
        for split in K.SPLITS:
            for s in K.design(split):
                for v in [s["surface_seed"]] + [x for c in s["scans"] for x in (c["seed"], c["tip_seed"])]:
                    self.assertNotIn(v, seen, (split, seen.get(v)))
                    seen[v] = split
        hashes = [{r["surface_sha256"] for r in json.loads((ROOT / f"reports/stage10_{s}.json").read_text())["scans"]} for s in K.SPLITS]
        self.assertFalse(hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2])

    def test_frozen_files_unchanged(self):
        for rel, digest in json.loads(K.FROZEN.read_text())["sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), digest, rel)

    def test_pdeg_identical_everywhere(self):
        v = json.loads((ROOT / "reports/stage10_verify.json").read_text())
        a = v["audit"]
        for k, n in a.items():
            self.assertEqual(n, a["n"], k)
        for split, o in v["official"].items():
            self.assertEqual(o["p_deg_bit_identical"], o["n"], split)
            self.assertEqual(o["earlier_rows_identical"], o["n"], split)


if __name__ == "__main__":
    unittest.main()
