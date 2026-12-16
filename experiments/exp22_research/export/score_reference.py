"""Standalone reference scoring for the TipGuard dev export (numpy only; our own re-implementation of the rules
described in the challenge spec, verified against the official functions when the export was built).

  frozen Fusion evidence   x = 0.5 * bagD + 0.5 * gru            (per line, pre-CUSUM)
  CUSUM                    S_y = max(0, S_{y-1} + clip(x_y, -5, 5) - 1) for y >= 103, S = 0 before; p = S / (S + 10)
  calibration (5 %)        n clean peaks sorted descending, k = floor(0.05 n), tau = nextafter(peaks[k], +inf)
  strict                   tau = nextafter(max clean peak, +inf)
  trigger                  first line with p >= tau, else -1
  latency                  missed (-1) or premature (< onset): N - onset;  valid: trigger - onset;  N = 1024
  official-train CV        5 folds (fold ids in meta); fold f scored with tau from the clean scans of the other folds
"""
import numpy as np

N, REF_END, K, CLIP, H = 1024, 103, 1.0, 5.0, 10.0


def cusum_p(x, k=K, clip=CLIP, h=H):
    x = np.atleast_2d(np.asarray(x, np.float64)); S = np.zeros_like(x); s = np.zeros(x.shape[0])
    xc = np.clip(x, -clip, clip)
    for y in range(REF_END, x.shape[1]):
        s = np.maximum(0.0, s + xc[:, y] - k); S[:, y] = s
    return S / (S + h)


def calibrate(peaks, far=0.05):
    p = np.sort(np.asarray(peaks, np.float64))[::-1]
    return float(np.nextafter(p[int(np.floor(far * p.size + 1e-12))], np.inf))


def strict_tau(peaks):
    return float(np.nextafter(np.max(peaks), np.inf))


def trigger(p, tau):
    h = np.flatnonzero(np.asarray(p) >= tau)
    return int(h[0]) if h.size else -1


def latency(trig, onset, n=N):
    if trig < 0:
        return n - onset, "missed"
    if trig < onset:
        return n - onset, "premature"
    return trig - onset, "valid"


def score_set(P, cls, onset, far=0.05):
    """P (n, N) p_deg; cls, onset arrays. tau from this set's clean scans. Returns mean latency and outcome counts."""
    peaks = P[cls == 0].max(1)
    tau = strict_tau(peaks) if far == 0 else calibrate(peaks, far)
    out = [latency(trigger(P[i], tau), onset[i]) for i in np.flatnonzero(cls > 0)]
    lat = np.array([o[0] for o in out])
    return dict(tau=tau, mean=float(lat.mean()), valid=sum(o[1] == "valid" for o in out),
                premature=sum(o[1] == "premature" for o in out), missed=sum(o[1] == "missed" for o in out))


def score_cv(P, cls, onset, fold, far=0.05):
    lats, fa, oc = [], 0, {"valid": 0, "premature": 0, "missed": 0}
    for f in np.unique(fold):
        peaks = P[(cls == 0) & (fold != f)].max(1)
        tau = strict_tau(peaks) if far == 0 else calibrate(peaks, far)
        for i in np.flatnonzero(fold == f):
            t = trigger(P[i], tau)
            if cls[i] == 0:
                fa += t >= 0
            else:
                l, o = latency(t, onset[i]); lats.append(l); oc[o] += 1
    return dict(mean=float(np.mean(lats)), false_alarms=int(fa), **oc)
