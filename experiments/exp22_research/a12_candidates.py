"""A12 workstreams 3-4 (development data only): (a) causal per-scan recentring of the evidence on the guaranteed-clean
reference block, (b) two-chart OR schemes suggested by the oracle analysis. No training.
Estimation of recentring constants: clean scans of synthB + synthD; evaluation on synthB, synthD, synthE (synthE is
out-of-sample for the constants) + obs healthy alarms (obsDev, obsE, obsTrain; S1-S3) at each variant's synthE tau."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
from a12_common import REF_END  # noqa: E402
SYN, OBS = ("synthB", "synthD", "synthE"), ("obsDev", "obsE", "obsTrain")
D = {n: C.load(n) for n in SYN + OBS}
R0 = 40


def refmean(L):
    return np.clip(L[:, R0:REF_END], -5, 5).mean(1)


def fit_beta(L_key):
    ref, post = [], []
    for n in ("synthB", "synthD"):
        es, Lb, Lg = D[n]; L = {"b": Lb, "g": Lg, "f": 0.5 * (Lb + Lg)}[L_key]
        cl = np.array([e["degradation_class"] == 0 for e in es])
        ref.append(refmean(L[cl])); post.append(np.clip(L[cl][:, REF_END:], -5, 5).mean(1))
    ref, post = np.concatenate(ref), np.concatenate(post)
    b = np.polyfit(ref, post, 1)[0]
    return float(b), float(ref.mean())


FIT = {k: fit_beta(k) for k in "bgf"}
print("fitted (beta, mean ref):", FIT, flush=True)


def recentre(L, key, beta):
    return L - beta * (refmean(L) - FIT[key][1])[:, None]


def variants(Lb, Lg):
    v = {"Fusion": 0.5 * (Lb + Lg)}
    for beta in (0.5, 0.8, 1.0, "fit"):
        bb = FIT["b"][0] if beta == "fit" else beta; bg = FIT["g"][0] if beta == "fit" else beta; bf = FIT["f"][0] if beta == "fit" else beta
        v[f"rcB{beta}"] = 0.5 * (recentre(Lb, "b", bb) + Lg)
        v[f"rcBG{beta}"] = 0.5 * (recentre(Lb, "b", bb) + recentre(Lg, "g", bg))
        v[f"rcF{beta}"] = recentre(0.5 * (Lb + Lg), "f", bf)
    v["bagD_rcfit"] = recentre(Lb, "b", FIT["b"][0])
    return v


def or_score(es, Pa, Pb, far):
    """Two charts, equal marginal allocation; largest alpha' with union clean FA <= far (in-set calibration)."""
    cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0]
    pa = sorted((Pa[i].max() for i in cl), reverse=True); pb = sorted((Pb[i].max() for i in cl), reverse=True)
    best = None
    for j in range(len(cl)):  # allow j alarms per chart
        ta = float(np.nextafter(pa[j], np.inf)); tb = float(np.nextafter(pb[j], np.inf))
        fa = sum((Pa[i].max() >= ta) or (Pb[i].max() >= tb) for i in cl) / len(cl)
        if fa <= far + 1e-12:
            best = (ta, tb)
        else:
            break
    ta, tb = best
    P = np.maximum((Pa >= ta).astype(float), (Pb >= tb).astype(float))
    lat = C.latencies(es, P, 0.5)
    return float(np.mean([x[0] for x in lat.values()])), (ta, tb)


res = {"fit": FIT, "synth": {}, "obs_healthy": {}, "or": {}}
taus = {}
for n in SYN:
    es, Lb, Lg = D[n]
    for k, X in variants(Lb, Lg).items():
        P = C.cusum_P(X)
        m5, s0 = C.score(es, P)[0], C.score(es, P, 0)[0]
        res["synth"].setdefault(k, {})[n] = (round(m5, 1), round(s0, 1))
        if n == "synthE":
            taus[k] = C.tau_of(es, P)
    # OR schemes
    Pb_, Pf_, Pg_ = C.cusum_P(Lb), C.cusum_P(0.5 * (Lb + Lg)), C.cusum_P(Lg)
    for nm, (A, B) in {"OR_bagD_Fusion": (Pb_, Pf_), "OR_bagD_GRU": (Pb_, Pg_)}.items():
        res["or"].setdefault(nm, {})[n] = (round(or_score(es, A, B, 0.05)[0], 1), round(or_score(es, A, B, 0.0)[0], 1))
for k, v in res["synth"].items():
    v["pooled"] = (round(np.mean([v[n][0] for n in SYN]), 1), round(np.mean([v[n][1] for n in SYN]), 1))
for k, v in res["or"].items():
    v["pooled"] = (round(np.mean([v[n][0] for n in SYN]), 1), round(np.mean([v[n][1] for n in SYN]), 1))
for n in OBS:
    es, Lb, Lg = D[n]
    for k, X in variants(Lb, Lg).items():
        P = C.cusum_P(X)
        res["obs_healthy"].setdefault(k, {})[n] = int(sum(P[i].max() >= taus[k] for i, e in enumerate(es)
                                                          if e["degradation_class"] == 0 and e.get("scenario") != "S0"))
for k, v in res["obs_healthy"].items():
    v["total"] = sum(v[n] for n in OBS)
for k in res["synth"]:
    print(f"{k:14s} 5%/strict B {res['synth'][k]['synthB']} D {res['synth'][k]['synthD']} E {res['synth'][k]['synthE']} pooled {res['synth'][k]['pooled']}  obs healthy {res['obs_healthy'][k]}", flush=True)
for k in res["or"]:
    print(k, res["or"][k], flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_candidates.json").write_text(json.dumps(res, indent=1))
