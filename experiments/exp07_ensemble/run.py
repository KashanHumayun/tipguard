import json
import numpy as np
import pandas as pd
from src import paths
from src.evaluation.cv_eval import evaluate, build_leaderboard, fold_of, baseline_p, LB_DIR, SEED
from src.preprocessing.decode_cache import labels
paths.use_official_code()
from evaluation import metrics

D = paths.DATA_PROCESSED
ents = {e["scan_id"]: e for e in labels("train")}
FOLD = fold_of()
D3 = dict(np.load(D / "exp03/pdeg_exp03_D3_hgb_k2.npz"))
G = dict(np.load(D / "exp02/pdeg_exp02_ghost_corr_pos.npz"))
B = {s: baseline_p(s)[0] for s in ents}
C = np.load(D / "exp03/d3_calib_llr.npz")
CLEAN = [s for s, e in ents.items() if e["degradation_class"] == 0]

def cusum_p(llr, k=2.0, s0=5.0):
    S, p = 0.0, np.empty(llr.size)
    for y, x in enumerate(llr.astype(np.float64)):
        S = max(0.0, S + x - k); p[y] = S / (S + s0)
    return p

D3c = {(int(k.split("__")[0]), k.split("__", 1)[1]): cusum_p(C[k]) for k in C.files if k.split("__", 1)[1] in CLEAN}
tau = lambda peaks: metrics.calibrate_threshold(peaks, 0.05)
lg = lambda p: np.log(p / (1 - p + 1e-9) + 1e-12)

# per-fold stats
ST = {}
for f in range(5):
    tr = [s for s in CLEAN if FOLD[s] != f]
    d3c = [D3c[(f, s)] for s in tr]
    st = dict(t3=tau([x.max() for x in d3c]), tg=tau([G[s].max() for s in tr]), tb=tau([B[s].max() for s in tr]))
    for nm, arrs in (("3", d3c), ("g", [G[s] for s in tr]), ("b", [B[s] for s in tr])):
        z = np.concatenate([lg(a) for a in arrs]); st["m" + nm], st["s" + nm] = z.mean(), z.std() + 1e-9
    ST[f] = st

def fuse(rule, f, p3, pg, pb):
    st = ST[f]
    n3, ng, nb = p3 / st["t3"], pg / st["tg"], pb / st["tb"]
    if rule == "F1": return np.maximum.reduce([n3, ng, nb])
    if rule == "F2": return np.maximum(n3, ng)
    if rule == "F3": return sum((lg(p) - st["m" + k]) / st["s" + k] for p, k in ((p3, "3"), (pg, "g"), (pb, "b")))
    run, gate = 0, np.zeros(p3.size, bool)
    for y in range(p3.size):
        run = run + 1 if ng[y] >= 1 else 0
        gate[y] = run >= 5
    return np.where(gate, np.maximum(n3, ng), n3)

MS = {"F1": 37.69, "F2": 35.10, "F3": 37.69, "F4": 35.10}
reps, dfs = {}, {}
d3rep = json.loads((LB_DIR / "exp03_D3_hgb_k2.json").read_text())
for r in ("F1", "F2", "F3", "F4"):
    P = {s: fuse(r, FOLD[s], D3[s], G[s], B[s]) for s in ents}
    calib = {f: [fuse(r, f, D3c[(f, s)], G[s], B[s]).max() for s in CLEAN if FOLD[s] != f] for f in range(5)}
    assert all(len(v) == 24 for v in calib.values())
    nm = f"exp07_{r}"
    reps[r] = evaluate(nm, P, None, ms_per_line=MS[r], trained=True, calib_peaks_by_fold=calib,
                       config_path="experiments/exp07_ensemble/config.json", notes=f"fusion {r}, see config.json")
    dfs[r] = pd.read_csv(LB_DIR / f"{nm}_per_scan.csv").set_index("scan_id")
dfs["D3"] = pd.read_csv(LB_DIR / "exp03_D3_hgb_k2_per_scan.csv").set_index("scan_id")
reps["D3"] = d3rep
deg = dfs["D3"][dfs["D3"].cls > 0].index
print("method FA valid/prem/miss mean med dBase[CI] | blunt fract double debris | 1nm 5nm | paired vs D3 [CI]")
for r in ("D3", "F1", "F2", "F3", "F4"):
    a, bc, bp = reps[r]["all"], reps[r]["by_class"], reps[r]["by_pitch"]
    s = f"{r} {a['n_false_alarms']}/24 {a['valid']}/{a['premature']}/{a['missed']} {a['latency_mean']:.1f} {a['latency_median']:.1f} " \
        f"{reps[r]['delta_mean_latency_vs_baseline']:+.1f}[{reps[r]['delta_95ci'][0]:+.0f},{reps[r]['delta_95ci'][1]:+.0f}] | " \
        + " ".join(f"{bc[k]['latency_mean']:.0f}" for k in ("blunting", "fracture", "double_tip", "debris")) + " | " \
        + " ".join(f"{bp[k]['latency_mean']:.0f}" for k in ("1nm", "5nm"))
    if r != "D3":
        d = (dfs[r].loc[deg, "latency"] - dfs["D3"].loc[deg, "latency"]).to_numpy(float)
        rng = np.random.default_rng(SEED)
        bt = [rng.choice(d, d.size).mean() for _ in range(2000)]
        s += f" | {d.mean():+.1f} [{np.percentile(bt,2.5):+.1f},{np.percentile(bt,97.5):+.1f}]"
    print(s)
print({r: reps[r]["all"]["n_false_alarms"] for r in reps}, "taus F-rules:", {r: reps[r]["taus"] for r in reps if r != "D3"})
build_leaderboard()
