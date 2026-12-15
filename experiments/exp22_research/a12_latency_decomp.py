"""A12 workstream 6 headroom: split each detector's latency into the physically unobservable part (onset -> first
observable line, from the simulator truth) and the post-observability detection delay; misses split into
never-observable vs observable-but-missed. Development data only (synthB, synthD, synthE, official train CV)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
res = {}
for n in ("synthB", "synthD", "synthE"):
    es, Lb, Lg = C.load(n)
    for det, X in (("bagD", Lb), ("Fusion", 0.5 * (Lb + Lg))):
        P = C.cusum_P(X); lat = C.latencies(es, P, C.tau_of(es, P))
        hit = P >= C.tau_of(es, P); first = np.where(hit.any(1), hit.argmax(1), -1)
        tot, inv, post, mis_obs, mis_unobs, prem = 0, [], [], [], [], 0
        for i, (l, o) in lat.items():
            e = es[i]; fo = e.get("first_observable_line"); obs = fo is not None and 0 <= fo < C.N
            if o == "valid":
                f = max(fo, e["onset_line"]) if obs else e["onset_line"]
                inv.append(f - e["onset_line"]); post.append(max(0, first[i] - f))
            elif o == "missed":
                (mis_obs if obs else mis_unobs).append(l)
            else:
                prem += 1
        L = np.array([v[0] for v in lat.values()])
        res[f"{n}/{det}"] = dict(mean=round(float(L.mean()), 1), n=len(L),
                                 contrib_valid_invisible=round(sum(inv) / len(L), 1), contrib_valid_post_observable=round(sum(post) / len(L), 1),
                                 contrib_missed_observable=round(sum(mis_obs) / len(L), 1), n_missed_observable=len(mis_obs),
                                 contrib_missed_unobservable=round(sum(mis_unobs) / len(L), 1), n_missed_unobservable=len(mis_unobs),
                                 contrib_premature=round(sum(v[0] for v in lat.values() if v[1] == "premature") / len(L), 1), n_premature=prem,
                                 median_post_observable_delay=float(np.median(post)) if post else None)
        print(n, det, res[f"{n}/{det}"], flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_latency_decomp.json").write_text(json.dumps(res, indent=1))
