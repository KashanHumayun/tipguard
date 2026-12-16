"""A18 descriptive: latency budget of arm C (PS40+DT1+geometric) by failure mechanism, official-train CV150 (5 %, per-fold tau)
and synthB/D/E pooled (set tau). Sum of latencies = valid delays + premature penalties (1024-onset) + missed penalties (1024-onset).
For each premature alarm: the component that crossed tau first; for each miss: max p after onset / tau. Lines needed for 75."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from a18_eval import arms, first, C, cv_eval  # noqa: E402


def comp_at(P_parts, i, y):
    return [k for k, v in P_parts.items() if v[i][y]] or ["Prime05"]


def budget(es, p, tauf, comps):
    dg = [i for i, e in enumerate(es) if e["degradation_class"] > 0]; rows = []
    for i in dg:
        e = es[i]; on = e["onset_line"]; tau = tauf(i); tg = first(p[i] >= tau)
        lat, oc = C.metrics.latency(tg, on, C.N)
        r = dict(scan=e["scan_id"], cls=e["degradation_class"], pitch=e["pixel_size_nm"], src=e.get("sample_source"), onset=on, trig=tg, lat=lat, oc=oc)
        if oc == "premature":
            r["by"] = [k for k in ("seam", "dt1", "geom") if comps[k][i][tg]] or ["Prime05 CUSUM"]
        if oc == "missed":
            r["maxp_over_tau"] = round(float(p[i][on:].max() / tau), 3)
        rows.append(r)
    n = len(rows); tot = sum(r["lat"] for r in rows); v = [r["lat"] for r in rows if r["oc"] == "valid"]
    part = {oc: sum(r["lat"] for r in rows if r["oc"] == oc) for oc in ("valid", "premature", "missed")}
    out = dict(n=n, mean=round(tot / n, 2), sum=tot, share_of_mean={k: round(s / n, 2) for k, s in part.items()},
               counts={k: sum(r["oc"] == k for r in rows) for k in part}, lines_to_75=max(0, tot - 75 * n),
               valid_delay_quantiles=np.percentile(v, [50, 75, 90, 95, 99]).round(1).tolist(),
               valid_tail_gt100=dict(n=sum(x > 100 for x in v), excess_over_100=int(sum(x - 100 for x in v if x > 100))),
               by_class={c: dict(n=sum(r["cls"] == c for r in rows), mean=round(float(np.mean([r["lat"] for r in rows if r["cls"] == c])), 1),
                                 **{k: round(sum(r["lat"] for r in rows if r["cls"] == c and r["oc"] == k) / n, 2) for k in part}) for c in (1, 2, 3, 4)},
               by_pitch={pt: dict(n=sum(r["pitch"] == pt for r in rows), **{k: round(sum(r["lat"] for r in rows if r["pitch"] == pt and r["oc"] == k) / n, 2) for k in part}) for pt in (1.0, 5.0)},
               premature=[r for r in rows if r["oc"] == "premature"], missed=[r for r in rows if r["oc"] == "missed"])
    # counterfactuals (arithmetic, not achievable claims): each mechanism removed and replaced by the median valid delay
    med = float(np.median(v))
    out["counterfactual_mean_if"] = {f"no_{k}": round((tot - part[k] + med * out["counts"][k]) / n, 2) for k in ("premature", "missed")}
    out["counterfactual_mean_if"]["valid_tail_capped_at_100"] = round((tot - out["valid_tail_gt100"]["excess_over_100"]) / n, 2)
    out["counterfactual_mean_if"]["valid_delays_halved"] = round((tot - part["valid"] / 2) / n, 2)
    return out


def main():
    res = {}
    es, P, comps = arms("train"); fo = cv_eval.fold_of()
    cl = [i for i, e in enumerate(es) if e["degradation_class"] == 0]; taus = {}
    for f in range(cv_eval.N_FOLDS):
        taus[f] = C.metrics.calibrate_threshold(sorted((float(P["C"][i].max()) for i in cl if fo[es[i]["scan_id"]] != f), reverse=True), 0.05)
    res["cv150"] = budget(es, P["C"], lambda i: taus[fo[es[i]["scan_id"]]], comps)
    allrows = []
    for n in ("synthB", "synthD", "synthE"):
        es, P, comps = arms(n); tau = C.tau_of(es, P["C"])
        b = budget(es, P["C"], lambda i: tau, comps); res[n] = {k: b[k] for k in ("n", "mean", "share_of_mean", "counts", "valid_delay_quantiles", "valid_tail_gt100", "counterfactual_mean_if", "by_class")}
        res[n]["premature_by"] = {k: sum(k in r["by"] for r in b["premature"]) for k in ("seam", "dt1", "geom", "Prime05 CUSUM")}
        res[n]["missed_maxp_over_tau_quantiles"] = np.percentile([r["maxp_over_tau"] for r in b["missed"]], [10, 50, 90]).round(3).tolist()
        allrows.append(b)
    n = sum(b["n"] for b in allrows); tot = sum(b["sum"] for b in allrows)
    res["synth_pooled"] = dict(n=n, mean=round(tot / n, 2), lines_to_75=max(0, tot - 75 * n),
                               share_of_mean={k: round(sum(b["share_of_mean"][k] * b["n"] for b in allrows) / n, 2) for k in ("valid", "premature", "missed")},
                               by_class={c: {k: round(sum(b["by_class"][c][k] * b["n"] for b in allrows) / n, 2) for k in ("valid", "premature", "missed")} for c in (1, 2, 3, 4)})
    (C.paths.RESULTS / "metrics" / "exp22_a18_budget.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float))


if __name__ == "__main__":
    main()
