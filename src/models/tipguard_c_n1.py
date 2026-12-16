"""TipGuard A19 arm C+N1: PS40 + DT1 + Azza's geometric rule + N1 (GPT TipGuard_N1_E1.zip, SHA-256 fcfb6223...).
N1 = DT2 v1 (dt2_companion.py, byte-identical to the frozen DT2, SHA-256 4949fd81...) with a clean-prefix-corrected accumulator
(n1_companion.py = the package's novel/n1.py with only its import line changed). Active at 5 nm/px only. p_deg = max(p_C, 0.90) on
rows where an N1 flag fires; N1 can only remove DT2 flags, never add one. It never feeds back and never backdates.
Uses the audited bundle (836d) unchanged. Safeguard: if N1 rejects the scan or a row, it is disabled for that scan (`n1_disabled`)."""
import hashlib
from pathlib import Path

from src.models.n1_companion import N1
from src.models.tipguard_ps40_dt1_geom import PS40DT1GeomDetector

DT2_SHA256 = "4949fd8102b5db12c49596a1aaf8b22cf6c5e5074647f1f2ecac625e47e91539"
assert hashlib.sha256((Path(__file__).parent / "dt2_companion.py").read_bytes()).hexdigest() == DT2_SHA256
N1_SHA256 = hashlib.sha256((Path(__file__).parent / "n1_companion.py").read_bytes()).hexdigest()


class CN1Detector(PS40DT1GeomDetector):
    def __init__(self, scan_info, bundle):
        super().__init__(scan_info, bundle)
        self.n1_disabled = False
        try:
            self.n1 = N1(float(scan_info["pixel_size_nm"]))
        except (ValueError, KeyError, TypeError):
            self.n1, self.n1_disabled = None, True

    def _guard(self, y, t, r, p0):
        p = super()._guard(y, t, r, p0)        # Seam40, DT1, geometric
        if self.n1_disabled:
            return p
        try:
            return float(self.n1.step(y, t, r, p))
        except ValueError:
            self.n1_disabled = True
            return p


_BUNDLE = None


def make_detector(scan_info):
    """Official-CLI factory: bundle from $TIPGUARD_BUNDLE or data/processed/final/tipguard_ps40_dt1_sohgb_full.pkl."""
    global _BUNDLE
    if _BUNDLE is None:
        import os
        import pickle
        from src import paths
        p = os.environ.get("TIPGUARD_BUNDLE", paths.DATA_PROCESSED / "final" / "tipguard_ps40_dt1_sohgb_full.pkl")
        _BUNDLE = pickle.loads(Path(p).read_bytes())
    return CN1Detector(scan_info, _BUNDLE)
