"""Mechanics of the PROPOSED combination, with a stand-in for the bagD members.

Shows nothing about accuracy. Needs the TipGuard repository (two levels up, or TIPGUARD_ROOT)
and the official package.
"""
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TIPGUARD = Path(os.environ.get("TIPGUARD_ROOT", ROOT.parents[1]))
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(TIPGUARD)]
import stage10_common as K                                   # noqa: E402
from integration.combined import CombinedDetector            # noqa: E402
from src.models.tipguard import TipGuardDetector             # noqa: E402
from spm import classify as C, geometric as G                # noqa: E402
from evaluation import harness                               # noqa: E402

CASES = {c["scan_id"]: c for c in json.loads((ROOT / "tests/golden/cases.json").read_text())}


class StandInMember:
    """Deterministic function of the TipGuard input row. NOT the trained model."""

    def predict_proba(self, x):
        p = 1.0 / (1.0 + np.exp(-(np.abs(x[:, :17]).mean(axis=1) - 2.0)))
        return np.stack([1 - p, p], axis=1)


BUNDLE = {"members": [(StandInMember(), 0.5)], "k": 1.0, "clip": 5.0, "s0": 10.0}


class Integration(unittest.TestCase):
    def test_combination_and_identity(self):
        case = CASES["aud_011_c4"]
        s = case["surface"]
        trace, retrace, _ = K.simulate(s, case["scan"], K.make_surface(s))
        info = K.info(s["pitch"], case["scan_id"])
        typing = json.loads((ROOT / "models/stage10_portable.json").read_text())
        base, plain, typed = (TipGuardDetector(info, BUNDLE), CombinedDetector(info, BUNDLE),
                              CombinedDetector(info, BUNDLE, typing, 0.5))
        out = [[d.step(y, a, b) for y, (a, b) in enumerate(zip(trace, retrace))] for d in (base, plain, typed)]
        pb, pp, pt = (np.array([o[0] for o in run]) for run in out)
        fired = G.g_series(trace, retrace, s["pitch"]) > G.MARGIN_NM
        self.assertTrue(fired.any())
        np.testing.assert_array_equal(pp[~fired], pb[~fired])
        np.testing.assert_array_equal(pp[fired], np.maximum(pb[fired], 0.999))
        self.assertEqual(pp.tobytes(), pt.tobytes())
        np.testing.assert_array_equal(np.array([o[1] for o in out[1][:-1]]), np.array([o[1] for o in out[2][:-1]]))
        self.assertGreaterEqual(C.first_alarm(pt, 0.5), 0)
        # the stand-in's CUSUM is back at zero on the last row: the typed class must still survive
        self.assertEqual(pt[-1], 0.0)
        ev = C.RowEvidence(s["pitch"])
        for a, b in zip(trace, retrace):
            ev.step(a, b)
        k = C.change_point(pt, ev.G, 0.5, typing["change_point"])
        probs = C.TypeModel(typing["model"]).predict(C.descriptors(ev, k))
        final = out[2][-1][1][1:]
        np.testing.assert_allclose(final / final.sum(), probs)
        self.assertAlmostEqual(float(out[2][-1][1].sum()), 1.0)

        factory = lambda i: CombinedDetector(i, BUNDLE, typing, 0.5)
        result = harness.run_scan(factory, trace, retrace, info)
        harness.audit_causality(factory, trace, retrace, info, result, (95, 300, case["alarm"], 1022))


if __name__ == "__main__":
    unittest.main()
