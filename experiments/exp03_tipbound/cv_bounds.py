"""D1 (cert), D2 (flank), D2c (combined) x settings A/B/C, plus official baseline on identical folds."""
import json
import math

import numpy as np
import pandas as pd

from common import CFG, ENTRIES, baseline_p, cv_score, line, load_bounds, paths, summarise
from src.models.tipbound_cusum import run_bounds

common = CFG["D1_D2_settings"]["common"]
SETTINGS = {k: v for k, v in CFG["D1_D2_settings"].items() if k != "common"}
cache = {e["scan_id"]: load_bounds(e["scan_id"]) for e in ENTRIES}
traj = {}


def make_pfun(kind, s):
    cfg = dict(window=s["window"], q=s["q"], ref_q=s["ref_q"], margin=s["margin_log"], clip=s["clip"],
               ref_end=common["ref_end"], k_min=common["k_min"])
    memo = {}

    def pfun(e, fold):
        sid = e["scan_id"]
        if sid not in memo:
            S = run_bounds(cache[sid][kind], **cfg)
            memo[sid] = S / (S + common["s0"])
        return memo[sid]
    return pfun, memo


results = {"official_baseline": cv_score(lambda e, f: baseline_p(e["scan_id"]))}
for kind, dname in (("cert", "D1"), ("flank", "D2"), ("combined", "D2c")):
    for sname, s in SETTINGS.items():
        pf, memo = make_pfun(kind, s)
        name = f"{dname}_{kind}_{sname}"
        results[name] = cv_score(pf)
        traj[name] = memo
base = results["official_baseline"]
summary = {k: summarise(v, None if k == "official_baseline" else base) for k, v in results.items()}
out = paths.RESULTS / "metrics"
(out / "exp03_cv_bounds.json").write_text(json.dumps(summary, indent=1))
pd.concat(results).to_csv(out / "exp03_cv_bounds_per_scan.csv")
np.savez_compressed(paths.DATA_PROCESSED / "exp03" / "cv_bounds_trajectories.npz",
                    **{f"{n}__{sid}": p.astype(np.float32) for n, m in traj.items() for sid, p in m.items()})
for k, s in summary.items():
    print(line(k, s))
best = min((k for k in summary if k != "official_baseline"), key=lambda k: summary[k]["latency_mean"])
print("best:", best)
for k in ("official_baseline", best):
    s = summary[k]
    print(k, {c: (x["valid"], x["premature"], x["missed"], round(x["mean"])) for c, x in s["by_class"].items()},
          {p: (x["valid"], x["premature"], x["missed"], round(x["mean"]), round(x["FAR"], 2)) for p, x in s["by_pitch"].items()})
df = results[best]
print("highest clean peaks (set tau):")
print(df[df.cls == 0].sort_values("peak", ascending=False).head(6)[["scan_id", "pitch", "category", "fold", "peak", "tau", "false_alarm"]].to_string())
