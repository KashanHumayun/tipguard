"""Stage 9 checks: the max-type constraint on small simulated scenes, the helpers, and the data rule."""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage9_common as C  # noqa: E402
from simulator import surfaces as SF, tips as TP, twin as TW  # noqa: E402

N = 192


def small_scene(seed, pitch, kind="beads"):
    S = SF.generate_surface(kind, seed=seed, shape=(N, N), pixel_size_nm=pitch)
    rng = np.random.default_rng(seed)
    rad = rng.uniform(5, 40)
    th = rng.uniform(0, 2 * math.pi)
    du, dv = pitch * round(rad * math.cos(th) / pitch), pitch * round(rad * math.sin(th) / pitch)
    if du == dv == 0:
        du = pitch
    params = {"offset_nm": [du, dv, float(rng.uniform(0, 3))], "radius_nm": float(rng.uniform(2, 6))}
    onset = 60
    sched = TP.tip_schedule("double_tip", onset, n_lines=N, **params)
    J = TW.dilate_rows(S, sched, pitch).astype(np.float64)
    I0 = TW.dilate_rows(S, TP.hold_tip_state(TP.TipState(), N), pitch).astype(np.float64)
    return S, J, I0, onset, C.lag_px(params, pitch)


class Stage9(unittest.TestCase):
    def test_max_decomposition(self):
        for seed, pitch in ((1, 1.0), (2, 1.0), (3, 5.0), (4, 5.0)):
            S, J, I0, onset, (du, dv, dz, rsec) = small_scene(seed, pitch)
            pad = max(abs(du), abs(dv))
            Isec = C.dilate(S, C.cone_kernel(rsec, pitch, float(np.ptp(S))), pad=pad)
            ghost = Isec[pad - dv:pad - dv + N, pad - du:pad - du + N] - dz
            self.assertLess(np.abs(np.maximum(I0, ghost)[onset:] - J[onset:]).max(), 2e-4)
            self.assertLess(np.abs(I0[:onset] - J[:onset]).max(), 2e-4)

    def test_sound_residual_is_zero_after_onset(self):
        leaks = 0
        for seed, pitch, kind in ((1, 1.0, "beads"), (2, 1.0, "pores"), (3, 5.0, "beads"), (4, 5.0, "bacteria"),
                                  (5, 1.0, "linear_fibers"), (6, 5.0, "grating")):
            S, J, I0, onset, (du, dv, dz, rsec) = small_scene(seed, pitch, kind)
            D6 = C.source_bound(J, C.R_SEC_MAX_NM, pitch)
            ny = J.shape[0]
            for D, sound in ((D6, True), (J, False)):
                A, B = C.lag_terms(J, D, du, dv)
                rho = C.residual(A, B, dz)
                lo = onset + max(0, -dv) - abs(dv)
                post = rho[max(lo, 0):]
                if sound:
                    self.assertLess(post.max() if post.size else 0.0, 2e-4, (seed, kind))
                else:
                    leaks += bool(post.size and post.max() > 2e-4)
        self.assertGreater(leaks, 0)          # the all-pixel form of the review does leak

    def test_double_tip_image_is_a_healthy_image_of_a_duplicated_surface(self):
        # Non-identifiability: with equal apex radii, J = (S (+) K) (+) T_R0 with K = {0: 0, d: -dz}.
        # The nominal tip on the surface max(S, S(. - d) - dz) gives the same rows as the double tip on S.
        onset = 60
        for seed, pitch, kind, (du, dv, dz) in ((7, 1.0, "beads", (9, -6, 1.2)), (8, 5.0, "pores", (3, 2, 0.7)),
                                                (9, 5.0, "bacteria", (-4, 1, 0.0))):
            S = SF.generate_surface(kind, seed=seed, shape=(N, N), pixel_size_nm=pitch)
            params = {"offset_nm": [du * pitch, dv * pitch, dz], "radius_nm": float(C.R0_NM)}
            J = TW.dilate_rows(S, TP.tip_schedule("double_tip", onset, n_lines=N, **params), pitch).astype(np.float64)
            p = max(abs(du), abs(dv))
            Sp = np.full((N + 2 * p, N + 2 * p), -np.inf)
            Sp[p:p + N, p:p + N] = S
            dup = np.maximum(Sp, np.roll(Sp, (dv, du), axis=(0, 1)) - dz)     # the roll wraps only the empty margin
            kernel = C.cone_kernel(float(C.R0_NM), pitch, float(np.ptp(S)) + dz)
            img = C.dilate(dup, kernel)[p:p + N, p:p + N]
            self.assertLess(np.abs(img[onset:] - J[onset:]).max(), 2e-4, (seed, kind))

    def test_control_lags_exclude_true_axis(self):
        for du, dv in ((25, 27), (-6, 1), (0, 1), (-2, -24)):
            ctrl = C.control_lags(du, dv, 1.0)
            self.assertTrue(ctrl)
            th0 = math.atan2(dv, du)
            for cu, cv in ctrl:
                sep = abs((math.degrees(math.atan2(cv, cu) - th0) + 90) % 180 - 90)
                self.assertNotIn((cu, cv), ((du, dv), (-du, -dv)))
                if math.hypot(du, dv) > 4:
                    self.assertGreater(sep, 20)

    def test_levelling_recovers_offsets(self):
        rng = np.random.default_rng(0)
        S = SF.generate_surface("beads", seed=11, shape=(256, 256), pixel_size_nm=1.0).astype(np.float64)
        x = np.linspace(-1, 1, 256)
        g = np.cumsum(rng.normal(0, 0.05, 256))
        img = S + 1.5 * x + 2.0 * x ** 2 + g[:, None] + rng.normal(0, 0.05, S.shape)
        lev, _ = C.level(img, 0.05)
        err = np.median(lev - S, axis=1)
        self.assertLess(np.abs(err - np.median(err)).max(), 0.1)

    def test_windows(self):
        (plo, phi), (qlo, qhi) = C.windows(500, -7)
        self.assertEqual((plo, phi, qlo, qhi), (7, 493, 507, C.N - 7))
        self.assertEqual(C.windows(500, 7)[1][0], 500)
        self.assertEqual(C.windows(500, 0, maxima=True)[1][0], 501)

    def test_only_train_data(self):
        for p in sorted((ROOT / "scripts").glob("stage9_*.py")):
            src = p.read_text()
            for bad in ("manifest_val", "gated/val", "release/val", "label_entries(\"val\")", "data/gated/test", "blind_submit"):
                self.assertNotIn(bad, src, f"{p.name}: {bad}")
        self.assertEqual(len(C.train_double_tips()), 30)

    def test_frozen_detectors_untouched(self):
        import hashlib
        frozen = json.loads((ROOT / "configs/stage8_frozen.json").read_text())["sha256"]
        for rel, digest in frozen.items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), digest, rel)


if __name__ == "__main__":
    unittest.main()
