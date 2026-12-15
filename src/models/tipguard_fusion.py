"""TipGuard-Fusion candidate (A10/A11 frozen rule), online and causal, numpy only (no torch at inference).

Per line y >= 103 the evidence fed to the (unchanged) bagD CUSUM is
    x_y = (1 - w) * x_bagD(y) + w * x_GRU(y),   w = 0.5 (FUSION_FREEZE.json),
x_bagD = mean bagD member LLR (TipGuardDetector.evidence), x_GRU = mean over the 3 frozen R13 "standard" GRU nets of
llr_from_proba(sigmoid(z_y), prior 0.396). Each GRU is unidirectional and reads the exp09 41-feature rows 0..y only
(standardised with the frozen fusion_prep mu/sd, clip +-10, NaN -> 0 plus 41 NaN indicators, plus log pixel size).
Rows 0..102 are assembled once at y = 102 (all available at that line; identical to the offline rows) and the GRU
state is warmed over them; afterwards one GRU step per line. Everything is float64.

The GRU weights are exported from the frozen .pt files into the bundle key "gru" (see
experiments/exp22_research/fusion_engineering_audit.py); the source files' SHA-256 are recorded in the bundle.
Classification and finalize() are inherited unchanged from TipGuardDetector (finalize does not depend on p_deg).
"""
import numpy as np

from src.models.learned_detector import REF_END, assemble, llr_from_proba
from src.models.tipguard import TipGuardDetector


def _gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyGRU:
    """Linear(83,64) - GELU(erf) - GRU(64) - Linear(64,1), torch.nn.GRU gate order (r, z, n)."""

    def __init__(self, sd):
        self.Wi, self.bi = sd["inp.weight"], sd["inp.bias"]
        self.Wih, self.Whh = sd["gru.weight_ih_l0"], sd["gru.weight_hh_l0"]
        self.bih, self.bhh = sd["gru.bias_ih_l0"], sd["gru.bias_hh_l0"]
        self.Wo, self.bo = sd["out.weight"], sd["out.bias"]
        self.H = self.Whh.shape[1]

    def init(self, batch=None):
        return np.zeros(self.H if batch is None else (batch, self.H))

    def step(self, h, u):
        """u: (..., 83) input row(s); returns (h_new, logit)."""
        a = _gelu(u @ self.Wi.T + self.bi)
        gi = a @ self.Wih.T + self.bih
        gh = h @ self.Whh.T + self.bhh
        H = self.H
        r = _sig(gi[..., :H] + gh[..., :H])
        z = _sig(gi[..., H:2 * H] + gh[..., H:2 * H])
        n = np.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
        h = (1.0 - z) * n + z * h
        return h, (h @ self.Wo.T + self.bo)[..., 0]

    def run(self, U):
        """Offline: U (B, T, 83) -> logits (B, T)."""
        h = self.init(U.shape[0])
        out = np.empty(U.shape[:2])
        for t in range(U.shape[1]):
            h, out[:, t] = self.step(h, U[:, t])
        return out


def gru_inputs(X, mu, sd, pitch):
    """X (..., 41) exp09 rows -> (..., 83) GRU inputs (R13 Prep, float64)."""
    Z = (np.asarray(X, np.float64) - mu) / sd
    nanm = ~np.isfinite(Z)
    Z = np.where(nanm, 0.0, np.clip(Z, -10, 10))
    lp = np.full(Z.shape[:-1] + (1,), np.log(float(pitch)))
    return np.concatenate([Z, nanm.astype(np.float64), lp], axis=-1)


def gru_evidence_offline(X, pitch, gru):
    """Offline reference: X (T, 41) whole-scan exp09 rows -> x_GRU (T,)."""
    U = gru_inputs(X, gru["mu"], gru["sd"], pitch)[None]
    nets = [NumpyGRU(s) for s in gru["nets"]]
    return np.mean([llr_from_proba(_sig(n.run(U)[0]), gru["prior"]) for n in nets], axis=0)


class FusionDetector(TipGuardDetector):
    def __init__(self, scan_info, bundle):
        super().__init__(scan_info, bundle)
        g = bundle["gru"]
        self.w = float(bundle["fusion_w"])
        self.mu, self.sd, self.prior = g["mu"], g["sd"], float(g["prior"])
        self.nets = [NumpyGRU(s) for s in g["nets"]]
        self.h = [n.init() for n in self.nets]

    @classmethod
    def factory(cls, bundle):
        return lambda info: cls(info, bundle)

    def _gru_step(self, x):
        u = gru_inputs(x, self.mu, self.sd, self.pitch)
        llr = []
        for j, n in enumerate(self.nets):
            self.h[j], z = n.step(self.h[j], u)
            llr.append(llr_from_proba(np.array([_sig(z)]), self.prior)[0])
        return float(np.mean(llr))

    def _init_reference(self):
        super()._init_reference()
        X0 = assemble(np.asarray(self.F, np.float64), np.asarray(self.cert), np.asarray(self.flk), self.pitch)
        assert X0.shape[0] == REF_END
        for x in X0:  # warm the GRU state over rows 0..102 (outputs before REF_END are not used)
            self._gru_step(x)

    def evidence(self, x):
        xb = super().evidence(x)
        xg = self._gru_step(x)
        self.last_parts = (xb, xg)
        return (1.0 - self.w) * xb + self.w * xg


_FUSION = None


def make_detector(scan_info):
    """Official-CLI factory: bundle from $TIPGUARD_FUSION_BUNDLE or data/processed/final/tipguard_fusion_full.pkl."""
    global _FUSION
    if _FUSION is None:
        import os
        import pickle
        from pathlib import Path
        from src import paths
        p = os.environ.get("TIPGUARD_FUSION_BUNDLE", paths.DATA_PROCESSED / "final" / "tipguard_fusion_full.pkl")
        _FUSION = pickle.loads(Path(p).read_bytes())
    return FusionDetector(scan_info, _FUSION)
