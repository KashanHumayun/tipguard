"""Self-contained checks of the standalone method. Needs the official package (see README, Setup)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import stage10_common as K                     # noqa: E402
from spm import classify as C, geometric as G  # noqa: E402

CASES = json.loads((ROOT / "tests/golden/cases.json").read_text())


def stream(cls, case):
    s = case["surface"]
    trace, retrace, _ = K.simulate(s, case["scan"], K.make_surface(s))
    det = cls(K.info(s["pitch"], case["scan_id"]))
    out = [det.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))]
    return np.array([p for p, _ in out]), np.array([q for _, q in out])


class Contribution(unittest.TestCase):
    def test_reference_outputs_and_identity(self):
        with np.load(ROOT / "tests/golden/outputs.npz") as z:
            for case in CASES:
                p, q = stream(C.RetrospectiveClassifierDetector, case)
                p6, q6 = stream(G.GeometricFusionDetector, case)
                sid = case["scan_id"]
                self.assertEqual(p.tobytes(), p6.tobytes(), sid)              # typing never touches p_deg
                np.testing.assert_array_equal(q[:-1], q6[:-1])
                np.testing.assert_allclose(p, z[f"{sid}_p"], rtol=0, atol=1e-9, err_msg=sid)
                np.testing.assert_allclose(q[-1], z[f"{sid}_q"], rtol=0, atol=1e-9, err_msg=sid)
                self.assertEqual(C.first_alarm(p, K.TAU), case["alarm"], sid)

    def test_geometric_rule_is_causal(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 0.05, (20, 64)).astype(np.float32)
        a[12:] += 30.0
        g = G.g_series(a, a, 1.0)
        self.assertEqual(list(np.flatnonzero(g > G.MARGIN_NM)), [12])
        np.testing.assert_array_equal(G.g_series(a[:10], a[:10], 1.0), g[:10])

    def test_frozen_files_unchanged(self):
        import hashlib
        for rel, digest in json.loads((ROOT / "configs/stage10_frozen.json").read_text())["sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), digest, rel)

    def test_readme_tables_match_reports(self):
        subprocess.run([sys.executable, str(ROOT / "tools/build_tables.py"), "--check"], check=True)


if __name__ == "__main__":
    unittest.main()
