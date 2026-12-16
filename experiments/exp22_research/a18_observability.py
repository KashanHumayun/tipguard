"""A18 descriptive: physically irreducible vs detector latency for arm C (and A) on synthB/D/E, using the simulator's ground-truth
observability (first_observable_line: first row whose |image change from tip degradation| >= 0.3 nm; -1 = never observable).
Evaluation-only use of ground truth. latency = (first_observable - onset) [irreducible floor] + (trigger - first_observable) [detector]."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from a18_eval import arms, first, C  # noqa: E402
NAMES = {1: "blunting", 2: "fracture", 3: "double_tip", 4: "debris"}


def main():
    res = {}; pool = {k: [] for k in ("A", "C")}
    for n in ("synthB", "synthD", "synthE"):
        es, P, _ = arms(n)
        for k in ("A", "C"):
            tau = C.tau_of(es, P[k])
            for i, e in enumerate(es):
                if e["degradation_class"] == 0:
                    continue
                on, fo = e["onset_line"], e.get("first_observable_line", -1)
                tg = first(P[k][i] >= tau); lat, oc = C.metrics.latency(tg, on, C.N)
                pool[k].append(dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], obs=fo >= 0, floor=(fo - on) if fo >= 0 else C.N - on, lat=lat, oc=oc,
                                    det=(tg - fo) if (oc == "valid" and fo >= 0) else None, early_vs_obs=(oc == "valid" and fo >= 0 and tg < fo)))
    for k, rows in pool.items():
        n = len(rows); tot = sum(r["lat"] for r in rows)
        un = [r for r in rows if not r["obs"]]; ob = [r for r in rows if r["obs"]]
        floor = sum(r["floor"] for r in rows)   # an oracle that alarms at the first observable row and never early: mean = floor/n
        res[k] = dict(n=n, mean=round(tot / n, 2), oracle_floor_mean=round(floor / n, 2),
                      unobservable=dict(n=len(un), share_of_mean=round(sum(r["lat"] for r in un) / n, 2), detected=sum(r["oc"] == "valid" for r in un)),
                      observable=dict(n=len(ob), share_of_mean=round(sum(r["lat"] for r in ob) / n, 2),
                                      floor_share=round(sum(r["floor"] for r in ob) / n, 2),
                                      missed=dict(n=sum(r["oc"] == "missed" for r in ob), share=round(sum(r["lat"] for r in ob if r["oc"] == "missed") / n, 2)),
                                      premature=dict(n=sum(r["oc"] == "premature" for r in ob), share=round(sum(r["lat"] for r in ob if r["oc"] == "premature") / n, 2)),
                                      valid_detector_delay_share=round(sum(r["det"] for r in ob if r["det"] is not None) / n, 2),
                                      valid_detector_delay_q=np.percentile([r["det"] for r in ob if r["det"] is not None], [50, 75, 90, 99]).round(1).tolist(),
                                      alarms_before_first_observable=sum(r["early_vs_obs"] for r in ob)),
                      by_class={NAMES[c]: dict(n=sum(r["cls"] == c for r in rows), unobservable=sum(r["cls"] == c and not r["obs"] for r in rows),
                                               unobs_share=round(sum(r["lat"] for r in rows if r["cls"] == c and not r["obs"]) / n, 2),
                                               obs_missed_share=round(sum(r["lat"] for r in rows if r["cls"] == c and r["obs"] and r["oc"] == "missed") / n, 2),
                                               obs_valid_det_share=round(sum(r["det"] for r in rows if r["cls"] == c and r["det"] is not None) / n, 2),
                                               floor_share=round(sum(r["floor"] for r in rows if r["cls"] == c and r["obs"]) / n, 2)) for c in (1, 2, 3, 4)})
    (C.paths.RESULTS / "metrics" / "exp22_a18_observability.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
