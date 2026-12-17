"""A20 (prereg 50eaf03): stream fresh synthG / obsG through the UNCHANGED frozen CN1Detector (bundle 836d) and, on every row,
feed the detector's own internals to GPT's causal Probe (a20pkg/stream_probe.py = TipGuard_CN1_replay stream.py, verbatim)
for both research models (one.json, two.json). Nothing in src/ or the bundle is modified; the Prime05 readout's return value
is captured by wrapping the instance method (pure observation).

  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/a20_stream.py synthG obsG
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python experiments/exp22_research/a20_stream.py --causality synthG
"""
import hashlib, json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402

DP = paths.DATA_PROCESSED
BUNDLE = DP / "final" / "tipguard_ps40_dt1_sohgb_full.pkl"
PKG = HERE / "a20pkg"
SHAS = {"stream_probe.py": "513c9f0298b4e676eb1bc10378f383cc6f5c603e9d734833c0607b57f7fd9625",
        "one.json": "6c84d9e3d11ba9cf8d0945691e30a349ab794b8d6fee19825d8a667c925bc1a6",
        "two.json": "ceaf1024db8b1965f0564e5bfef452a5e3ea5f01553a03951378a2b0bcffcd4e"}
for f, h in SHAS.items():
    assert hashlib.sha256((PKG / f).read_bytes()).hexdigest() == h, f
assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == "836d3422985a8b89f6c29f321d5b149e7d0603166d0f87df73cf2b50c1ed09d9"
KEYS = ("p", "B", "G", "prime", "physical", "R", "g", "dt1", "n1", "V1", "V1s", "V2", "V2s", "ms_det", "ms_probe")


def run_scan(tr, re, pitch, bundle):
    sys.path.insert(0, str(PKG))
    from stream_probe import Probe, load_model
    from src.models.tipguard_c_n1 import CN1Detector
    from src.models.learned_detector import REF_END
    models = [load_model(PKG / "one.json"), load_model(PKG / "two.json")]
    d = CN1Detector({"pixel_size_nm": pitch, "n_lines": tr.shape[0], "n_columns": tr.shape[1]}, bundle)
    cap = {}
    orig = d.readout.step

    def spy(y, B, G):
        v = orig(y, B, G); cap["prime"] = float(v); return v
    d.readout.step = spy
    probes = [Probe(int(pitch), m) for m in models]
    n = tr.shape[0]; o = {k: np.zeros(n) for k in KEYS}; q = None
    for y in range(n):
        cap.clear()
        t0 = time.perf_counter(); p, q = d.step(y, tr[y], re[y]); t1 = time.perf_counter()
        R, g = d.last_support, d.last_g
        f1 = (not d.dt1_disabled) and any(d.dt1.flags); fn = (not d.n1_disabled) and any(d.n1.flags)
        if y < REF_END:
            prime, phys, b, gg = 0.0, (0.999 if g > 2.0 else 0.0), 0.0, 0.0
        else:
            prime = cap["prime"]; b, gg = d.last_parts
            phys = max(R / (R + 10) if R >= 40 else 0.0, 0.9 if f1 else 0.0, 0.999 if g > 2.0 else 0.0, 0.9 if fn else 0.0)
        t2 = time.perf_counter()
        (v1, v1s), (v2, v2s) = (pr.step(y, float(b), float(gg), prime, phys) for pr in probes)
        t3 = time.perf_counter()
        for k, v in zip(KEYS, (p, b, gg, prime, phys, R, g, f1, fn, v1, v1s, v2, v2s, (t1 - t0) * 1e3, (t3 - t2) * 1e3)):
            o[k][y] = v
    sf = bool(d.guard_disabled or d.dt1_disabled or d.geom_disabled or d.n1_disabled)
    return o, np.asarray(q, float), sf


def job(args):
    name, sid, pitch = args
    with np.load(DP / "synth" / name / f"{sid}.npz") as a:
        tr, re = np.array(a["height_trace"]), np.array(a["height_retrace"])
    o, q, sf = run_scan(tr, re, pitch, pickle.loads(BUNDLE.read_bytes()))
    # offline replay of the probes over the recorded streams must equal the online outputs
    sys.path.insert(0, str(PKG))
    from stream_probe import Probe, load_model
    rep = 0.0
    for m, a, s in (("one.json", "V1", "V1s"), ("two.json", "V2", "V2s")):
        pr = Probe(int(pitch), load_model(PKG / m))
        for y in range(tr.shape[0]):
            u, v = pr.step(y, o["B"][y], o["G"][y], o["prime"][y], o["physical"][y])
            rep = max(rep, abs(u - o[a][y]), abs(v - o[s][y]))
    return sid, o, q, sf, rep, float(np.max(np.abs(np.maximum(o["prime"], o["physical"]) - o["p"])))


def causality(name, k=500, n_scans=6):
    """Replace every row >= k with rows from a different scan (reversed); outputs for rows < k must be identical."""
    man = json.loads((DP / "synth" / name / f"manifest_{name}.json").read_text())
    picks = [m for m in man if m["degradation_class"] > 0][:n_scans // 2] + [m for m in man if m["degradation_class"] == 0][:n_scans - n_scans // 2]
    other = man[-1]
    with np.load(DP / "synth" / name / other["file"]) as a:
        otr, ore = np.array(a["height_trace"])[::-1], np.array(a["height_retrace"])[::-1]
    bundle = pickle.loads(BUNDLE.read_bytes()); res = {}
    for m in picks:
        with np.load(DP / "synth" / name / m["file"]) as a:
            tr, re = np.array(a["height_trace"]), np.array(a["height_retrace"])
        tr2, re2 = tr.copy(), re.copy(); tr2[k:], re2[k:] = otr[k:], ore[k:]
        a1, _, _ = run_scan(tr, re, m["pixel_size_nm"], bundle); a2, _, _ = run_scan(tr2, re2, m["pixel_size_nm"], bundle)
        # exact equality (g holds -inf on rows without a geometric value; -inf - -inf would be NaN)
        res[m["scan_id"]] = {key: (0.0 if np.array_equal(a1[key][:k], a2[key][:k]) else float(np.nanmax(np.abs(np.nan_to_num(a1[key][:k] - a2[key][:k], nan=1.0)))))
                             for key in KEYS if not key.startswith("ms")}
        res[m["scan_id"]]["future_rows_differ"] = bool(np.any(tr2[k:] != tr[k:]))
    ok = all(v == 0.0 for r in res.values() for kk, v in r.items() if kk != "future_rows_differ") and all(r["future_rows_differ"] for r in res.values())
    out = dict(set=name, k=k, per_scan=res, causal=ok)
    (paths.RESULTS / "metrics" / "exp22_a20_causality.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:800])


def main(name):
    man = json.loads((DP / "synth" / name / f"manifest_{name}.json").read_text())
    ids = [m["scan_id"] for m in man]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(8) as pool:
        R = {r[0]: r[1:] for r in pool.map(job, [(name, m["scan_id"], m["pixel_size_nm"]) for m in man], chunksize=2)}
    S = {k: np.stack([R[s][0][k] for s in ids]) for k in KEYS}
    Q = np.stack([R[s][1] for s in ids])
    np.savez_compressed(DP / "exp22" / f"a20_stream_{name}.npz", ids=np.array(ids), q_final=Q, **S)
    eng = dict(n=len(ids), seconds=time.perf_counter() - t0, safeguards=[s for s in ids if R[s][2]],
               probe_replay_max_abs=max(R[s][3] for s in ids), max_prime_physical_vs_p=max(R[s][4] for s in ids))
    print(name, json.dumps(eng), flush=True)
    return eng


if __name__ == "__main__":
    if sys.argv[1] == "--causality":
        causality(sys.argv[2])
    else:
        out = {n: main(n) for n in sys.argv[1:]}
        (paths.RESULTS / "metrics" / f"exp22_a20_stream_{'_'.join(sys.argv[1:])}.json").write_text(json.dumps(out, indent=1))
