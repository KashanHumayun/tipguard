"""A12 shared helpers (development data only): cached evidence, vectorised CUSUM, official 5 % / strict scoring."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, line_labels  # noqa: E402
paths.use_official_code()
from evaluation import metrics  # noqa: E402
N, K, CLIP, H = 1024, 1.0, 5.0, 10.0
DEVSETS = ("synthB", "synthD", "synthE", "obsDev", "obsE", "obsTrain", "train")


def load(name):
    assert name in DEVSETS, name
    with np.load(paths.DATA_PROCESSED / "exp22" / f"a12_dev_{name}.npz") as a:
        Lb, Lg, ids = a["Lb"], a["Lg"], list(a["ids"])
    ents = {e["scan_id"]: e for e in json.loads((paths.DATA_PROCESSED / "exp09" / "feats" / name / "_entries.json").read_text())}
    return [ents[s] for s in ids], Lb, Lg


def cusum_P(X, k=K, clip=CLIP):
    """X (B, N) evidence -> p (B, N); S = 0 before REF_END."""
    S = np.zeros_like(X, dtype=np.float64); s = np.zeros(X.shape[0])
    Xc = np.clip(X, -clip, clip)
    for y in range(REF_END, X.shape[1]):
        s = np.maximum(0.0, s + Xc[:, y] - k); S[:, y] = s
    return S / (S + H)


def tau_of(es, P, far=0.05):
    peaks = sorted((float(P[i].max()) for i, e in enumerate(es) if e["degradation_class"] == 0), reverse=True)
    return float(np.nextafter(peaks[0], np.inf)) if far == 0 else metrics.calibrate_threshold(peaks, far)


def latencies(es, P, tau):
    """dict index -> (latency, outcome) over degraded scans."""
    out = {}
    hit = P >= tau
    first = np.where(hit.any(1), hit.argmax(1), -1)
    for i, e in enumerate(es):
        if e["degradation_class"] > 0:
            out[i] = metrics.latency(int(first[i]), e["onset_line"], N)
    return out


def score(es, P, far=0.05):
    lat = latencies(es, P, tau_of(es, P, far))
    return float(np.mean([v[0] for v in lat.values()])), lat


def boot(d, n=2000, seed=20261215):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(n)]
    return round(float(d.mean()), 2), [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]
