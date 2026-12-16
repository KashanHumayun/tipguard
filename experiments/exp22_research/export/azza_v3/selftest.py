"""No-data self-test: SHA-256 of every shipped file, imports without torch, and a causal run of both detectors on a synthetic
surface (smooth terrain, then a +6 nm step in both channels from row 600). Needs $TIPGUARD_OFFICIAL_ROOT (official package)
because the detector reuses the official baseline's apparent_log_radius. Prints PASS/FAIL lines.
This is a CODE-PATH smoke test only. The artificial sine surface is far outside the training distribution, so the detectors alarm
before the step (around row 286). That says nothing about detection timing: use reproduce_train_cv.py on the official train scans."""
import hashlib, importlib.abc, pickle, sys
from pathlib import Path
import numpy as np


class _NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, n, p=None, t=None):
        if n == "torch" or n.startswith("torch."):
            raise ImportError("torch is not needed and is blocked in this self-test")


sys.meta_path.insert(0, _NoTorch())
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
bad = []
for line in (ROOT / "SHA256SUMS").read_text().splitlines():
    h, f = line.split(None, 1); f = f.lstrip("*")
    if f in ("SHA256SUMS",) or not (ROOT / f).exists():
        continue
    if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h:
        bad.append(f)
print("PASS sha256" if not bad else f"FAIL sha256 {bad}")
from src.models.tipguard_ps40_dt1 import PS40DT1Detector  # noqa: E402
from src.models.tipguard_ps40_dt1_geom import PS40DT1GeomDetector  # noqa: E402
from src.models.tipguard_c_n1 import CN1Detector  # noqa: E402
b = pickle.loads((ROOT / "weights" / "tipguard_ps40_dt1_sohgb_full.pkl").read_bytes())
rng = np.random.default_rng(1)
x = np.linspace(0, 40 * np.pi, 1024)
base = (3 * np.sin(x)[None, :] * np.cos(np.linspace(0, 6 * np.pi, 1024))[:, None]).astype(np.float32)
tr = base + rng.normal(0, 0.1, base.shape).astype(np.float32); re = base + rng.normal(0, 0.1, base.shape).astype(np.float32)
tr[600:] += 6.0; re[600:] += 6.0
info = {"pixel_size_nm": 1.0, "n_lines": 1024, "n_columns": 1024}
for name, cls in (("C_N1", CN1Detector), ("C_geom", PS40DT1GeomDetector), ("A_fallback", PS40DT1Detector)):
    d = cls(dict(info), b); P = []
    for y in range(1024):
        p, q = d.step(y, tr[y], re[y]); P.append(p)
        assert q.shape == (5,) and abs(q.sum() - 1) < 1e-9
    P = np.array(P); f = d.finalize()
    print(f"PASS {name}: max p_deg {P.max():.3f}, first p>=tau_internal at row {int(np.argmax(P >= b['tau_internal'])) if (P >= b['tau_internal']).any() else -1}, "
          f"final class probs {np.round(q, 3).tolist()}, radius shape {f['tip_radius_per_line'].shape}, surface shape {f['surface'].shape}")
print("(alarm rows on this artificial surface are not meaningful; see the docstring)")
print("torch modules loaded:", [m for m in sys.modules if m.split(".")[0] == "torch"])
