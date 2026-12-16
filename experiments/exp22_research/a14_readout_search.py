"""A14 (preregistered in docs/research/preregistration.md): broad causal readout search on cached B, G evidence.
Pick on synthB + synthD only; held-out check (synthE, official-train CV, obs healthy) for the pick vs Prime05 / Fusion.
No synthC, synthF/obsF or official validation.

  OMP_NUM_THREADS=1 PYTHONPATH=. nice -n 10 .venv/bin/python experiments/exp22_research/a14_readout_search.py
"""
import itertools, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "experiments" / "exp18_observability"))
import a12_common as C  # noqa: E402
from a12_common import REF_END  # noqa: E402
SEARCH = ("synthB", "synthD")
W, CC, AA, TT, PP, FF, KK = (0.4, 0.5, 0.6), (3, 5, 8), (0.25, 0.5, 1.0), (1, 2, 3), (1.5, 2, 3), (0.0, 0.25, 0.5), (0.75, 1.0, 1.25)
PRIME = dict(w=0.5, c=5, a=0.5, t=2, p=2, f=0.25, k=1.0, form="cusum", on="x")
_D = {}


def floor_A(B):
    A = np.zeros_like(B); s = np.zeros(B.shape[0]); Bc = np.clip(B, -5, 5)
    for y in range(REF_END, B.shape[1]):
        s = np.maximum(0.0, s + Bc[:, y] - 1.0); A[:, y] = s
    return A


def stat(B, G, A, cfgs):
    """cfgs: list of dicts sharing w, form, on, a, t, p. Returns (m, n, L) statistic (monotone in p), -inf/0 before REF_END."""
    c0 = cfgs[0]; w, form, on, a, t, p = (c0[k] for k in ("w", "form", "on", "a", "t", "p"))
    x = (1 - w) * B + w * G
    if a == 0:
        bon = 0.0
    elif on == "x":
        bon = a * np.maximum(0.0, x - t) ** p
    else:
        bon = a * 0.5 * (np.maximum(0.0, B - t) ** p + np.maximum(0.0, G - t) ** p)
    c = np.array([q["c"] for q in cfgs])[:, None]; f = np.array([q["f"] for q in cfgs])[:, None]; k = np.array([q["k"] for q in cfgs])[:, None]
    m, n, L = len(cfgs), B.shape[0], B.shape[1]
    out = np.full((m, n, L), -np.inf if form == "sr" else 0.0)
    s = np.full((m, n), -np.inf if form == "sr" else 0.0)
    with np.errstate(divide="ignore"):
        for y in range(REF_END, L):
            inc = np.clip(x[:, y], -c, c) + (bon[:, y] if a else 0.0) - k
            fl = f * A[:, y]
            if form == "cusum":
                s = np.maximum(fl, s + inc)
            else:
                s = np.maximum(np.log(fl), np.logaddexp(0.0, s) + inc)
            out[:, :, y] = s
    return out


def lat_of(es_on, deg, S, thr):
    """vectorised official latency (metrics.latency) for degraded rows deg with onset es_on."""
    hit = S[deg] >= thr
    first = np.where(hit.any(1), hit.argmax(1), -1)
    bad = (first < 0) | (first < es_on)
    return np.where(bad, C.N - es_on, first - es_on), first


def score_set(name, S):
    es = _D[name][0]
    cl = np.array([i for i, e in enumerate(es) if e["degradation_class"] == 0]); dg = np.array([i for i, e in enumerate(es) if e["degradation_class"] > 0])
    on = np.array([es[i]["onset_line"] for i in dg])
    pk = np.sort(S[cl].max(1))[::-1]
    t5 = np.nextafter(pk[int(np.floor(0.05 * pk.size + 1e-12))], np.inf); ts = np.nextafter(pk[0], np.inf)
    l5, _ = lat_of(on, dg, S, t5); ls, _ = lat_of(on, dg, S, ts)
    return float(l5.mean()), float(ls.mean())


def init():
    for n in SEARCH:
        es, B, G = C.load(n)
        _D[n] = (es, B, G, floor_A(B))


def job(cfgs):
    res = []
    for n in SEARCH:
        _, B, G, A = _D[n]
        S = stat(B, G, A, cfgs)
        for j, q in enumerate(cfgs):
            m5, ms = score_set(n, S[j])
            res.append((j, n, m5, ms))
    out = [dict(q) for q in cfgs]
    for j, n, m5, ms in res:
        out[j][f"{n}_m5"], out[j][f"{n}_strict"] = m5, ms
    return out


def groups():
    g = []
    for w, form in itertools.product(W, ("cusum", "sr")):
        g.append([dict(w=w, c=c, a=0.0, t=0, p=0, f=f, k=k, form=form, on="none") for c, f, k in itertools.product(CC, FF, KK)])
        for on, a, t, p in itertools.product(("x", "ch"), AA, TT, PP):
            g.append([dict(w=w, c=c, a=a, t=t, p=p, f=f, k=k, form=form, on=on) for c, f, k in itertools.product(CC, FF, KK)])
    return g


def main():
    t0 = time.time(); G_ = groups(); rows = []
    with ProcessPoolExecutor(4, initializer=init) as pool:
        for i, r in enumerate(pool.map(job, G_)):
            rows.extend(r)
            if i % 40 == 0:
                print(f"{i}/{len(G_)} groups [{time.time() - t0:.0f}s]", flush=True)
    for r in rows:
        r["obj"] = 0.5 * (r["synthB_m5"] + r["synthD_m5"]); r["obj_strict"] = 0.5 * (r["synthB_strict"] + r["synthD_strict"])
    key = lambda r: tuple(r[k] for k in ("w", "c", "a", "t", "p", "f", "k", "form", "on"))  # noqa: E731
    pr = [r for r in rows if key(r) == key(PRIME)]
    assert len(pr) == 1, len(pr)
    pr = pr[0]
    elig = [r for r in rows if r["obj_strict"] <= pr["obj_strict"] + 10]
    elig.sort(key=lambda r: r["obj"])
    out = dict(n_rules=len(rows), n_eligible=len(elig), prime05_search=pr, pick=elig[0], top10_search=elig[:10],
               best_plain_cusum=min((r for r in rows if r["a"] == 0 and r["form"] == "cusum"), key=lambda r: r["obj"]))
    print(json.dumps({k: out[k] for k in ("n_rules", "n_eligible", "prime05_search", "pick")}, indent=1), flush=True)
    (C.paths.RESULTS / "metrics" / "exp22_a14_search.json").write_text(json.dumps(out, indent=1))
    import pickle; (C.paths.DATA_PROCESSED / "exp22" / "a14_search_rows.pkl").write_bytes(pickle.dumps(rows))


if __name__ == "__main__":
    main()
