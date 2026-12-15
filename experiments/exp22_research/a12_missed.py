"""A12 workstream 6 headroom (dev only): Fusion's observable-but-missed scans: class, pitch, severity, peak p vs tau."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12_common as C  # noqa: E402
res = {}
for n in ("synthB", "synthD", "synthE"):
    es, Lb, Lg = C.load(n)
    P = C.cusum_P(0.5 * (Lb + Lg)); tau = C.tau_of(es, P); lat = C.latencies(es, P, tau)
    miss = [i for i, (l, o) in lat.items() if o == "missed" and es[i].get("first_observable_line") is not None and 0 <= es[i]["first_observable_line"] < C.N]
    pk = np.array([P[i].max() for i in miss])
    res[n] = dict(tau=round(tau, 3), n_missed_observable=len(miss), by_class=dict(Counter(es[i]["degradation_class"] for i in miss)),
                  by_pitch=dict(Counter(es[i]["pixel_size_nm"] for i in miss)),
                  peak_quantiles=np.quantile(pk, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
                  frac_peak_ge_half_tau=round(float(np.mean(pk >= tau / 2)), 3), frac_peak_lt_0p1=round(float(np.mean(pk < 0.1)), 3),
                  observable_lines_median=float(np.median([C.N - es[i]["first_observable_line"] for i in miss])),
                  maxD_over_threshold_median=round(float(np.median([es[i]["max_abs_D_nm"] / es[i]["observable_threshold_nm"] for i in miss if es[i].get("observable_threshold_nm")])), 2))
    print(n, res[n], flush=True)
(C.paths.RESULTS / "metrics" / "exp22_a12_missed.json").write_text(json.dumps(res, indent=1))
