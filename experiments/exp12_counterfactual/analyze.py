"""Aggregate EXP12 scores into results/metrics/exp12_summary.json and figures. Simulation evidence only."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *  # noqa

FIG = paths.RESULTS / "figures"
TAU = json.loads((OUT / "tau.json").read_text())
TAUS = {"exp09": TAU["tau_exp09"], "base": TAU["tau_base"]}
KEY = {"exp09": "p_exp09", "base": "p_base"}
ONSET = 400


def load(jid):
    m = json.loads((SCORES / f"{jid}.json").read_text())
    with np.load(SCORES / f"{jid}.npz") as a:
        return m, {k: a[k].astype(np.float64) for k in a.files}


def trig(p, tau, start=0):
    h = np.flatnonzero(p[start:] >= tau)
    return int(h[0] + start) if h.size else -1


def outcome(p, tau, onset=ONSET):
    t = metrics.predicted_onset(p, tau)
    if t < 0:
        return "missed", None
    if t < onset:
        return "premature", None
    return "valid", t - onset


def agg(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    v = [r for r in rows if r["outcome"] == "valid"]
    lat = [r["lat"] for r in v]
    return dict(n=n, valid=len(v), premature=sum(r["outcome"] == "premature" for r in rows),
                missed=sum(r["outcome"] == "missed" for r in rows), detect_rate=len(v) / n,
                latency_median=float(np.median(lat)) if lat else None, latency_mean=float(np.mean(lat)) if lat else None)


def load_all(prefix_plan):
    return [load(j["id"]) for j in prefix_plan]


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    S = dict(tau=TAUS, tau_source=f"calibrate_threshold on synthA clean peaks, n={TAU['n_clean']}, FAR 5%",
             caveat="simulation evidence only; analytic synthetic surfaces; not real-instrument evidence")
    # ---------------- A ----------------
    A = {}
    for j in plan["A"]:
        m, p = load(j["id"]); A[j["id"]] = (m, p)
    surfs = sorted({m["surf_id"] for m, _ in A.values()})
    SA = {}
    for det in ("exp09", "base"):
        tau, key = TAUS[det], KEY[det]
        fa, rows, diffs = [], [], []
        for s in surfs:
            mc, pc = A[f"{s}_clean"]
            fa.append(dict(surf=s, pitch=mc["pitch"], cat=mc["category"], alarm=bool(pc[key].max() >= tau)))
            for k in ("gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup"):
                md, pd_ = A[f"{s}_{k}"]
                oc, lat = outcome(pd_[key], tau)
                d = pd_[key][ONSET:] - pc[key][ONSET:]
                fo = md["first_observable_line"]
                rows.append(dict(surf=s, kind=k, pitch=md["pitch"], cat=md["category"], outcome=oc, lat=lat, fo=fo,
                                 observable=fo >= 0, dmean=float(d.mean()), dend=float(d[-1]), dpeak=float(pd_[key].max() - pc[key].max()),
                                 lat_from_obs=(metrics.predicted_onset(pd_[key], tau) - fo) if (oc == "valid" and fo >= 0) else None))
        out = dict(clean_false_alarms=sum(f["alarm"] for f in fa), n_clean=len(fa),
                   clean_FA_by_pitch={str(p): sum(f["alarm"] for f in fa if f["pitch"] == p) for p in (1.0, 5.0)},
                   clean_FA_by_category={c: [sum(f["alarm"] for f in fa if f["cat"] == c), sum(f["cat"] == c for f in fa)] for c in sorted({f["cat"] for f in fa})},
                   degraded_all=agg(rows), degraded_observable_only=agg([r for r in rows if r["observable"]]),
                   n_unobservable=sum(not r["observable"] for r in rows))
        for name, fn in (("kind", lambda r: r["kind"]), ("pitch", lambda r: str(r["pitch"])), ("category", lambda r: r["cat"]),
                         ("kind_x_pitch", lambda r: f"{r['kind']}|{r['pitch']}")):
            keys = sorted({fn(r) for r in rows})
            out[f"by_{name}"] = {k: dict(agg([r for r in rows if fn(r) == k]),
                                         n_observable=sum(r["observable"] for r in rows if fn(r) == k),
                                         mean_dp_after_onset=float(np.mean([r["dmean"] for r in rows if fn(r) == k])),
                                         median_dp_end=float(np.median([r["dend"] for r in rows if fn(r) == k])))
                                 for k in keys}
        out["by_kind_x_category"] = {f"{k}|{c}": agg([r for r in rows if r["kind"] == k and r["cat"] == c])
                                     for k in sorted({r["kind"] for r in rows}) for c in sorted({r["cat"] for r in rows})}
        out["by_observability"] = {"observable": agg([r for r in rows if r["observable"]]), "unobservable": agg([r for r in rows if not r["observable"]])}
        out["paired_dp_after_onset"] = dict(mean=float(np.mean([r["dmean"] for r in rows])), median_end=float(np.median([r["dend"] for r in rows])),
                                            frac_end_dp_gt_0=float(np.mean([r["dend"] > 0 for r in rows])))
        SA[det] = out
        SA[det]["_rows"] = rows
    S["A"] = {d: {k: v for k, v in SA[d].items() if k != "_rows"} for d in SA}
    S["A"]["step_vs_offline_maxdiff"] = [m.get("step_vs_offline_maxdiff") for m, _ in A.values() if "step_vs_offline_maxdiff" in m]
    # ---------------- B ----------------
    B = [load(j["id"]) for j in plan["B"]]
    SB = {}
    for det in ("exp09", "base"):
        tau, key = TAUS[det], KEY[det]
        rows = []
        for m, p in B:
            t = trig(p[key], tau)
            rows.append(dict(btype=m["btype"], pitch=m["pitch"], alarm_any=t >= 0, alarm_after_switch=trig(p[key], tau, ONSET) >= 0 and (p[key][:ONSET].max() < tau),
                             alarm_before=bool(p[key][:ONSET].max() >= tau), peak_after=float(p[key][ONSET:].max()), dz=m["surface"].get("dz", 0.0)))
        o = dict(n=len(rows), alarm_any=sum(r["alarm_any"] for r in rows), new_alarm_after_switch=sum(r["alarm_after_switch"] for r in rows),
                 alarm_before_switch=sum(r["alarm_before"] for r in rows),
                 by_type={t: dict(n=sum(r["btype"] == t for r in rows), alarm_any=sum(r["alarm_any"] for r in rows if r["btype"] == t),
                                  new_alarm_after_switch=sum(r["alarm_after_switch"] for r in rows if r["btype"] == t),
                                  median_peak_after=float(np.median([r["peak_after"] for r in rows if r["btype"] == t])))
                          for t in sorted({r["btype"] for r in rows})},
                 by_pitch={str(p): dict(n=sum(r["pitch"] == p for r in rows), alarm_any=sum(r["alarm_any"] for r in rows if r["pitch"] == p)) for p in (1.0, 5.0)},
                 height_step_by_dz={str(d): dict(n=sum(r["dz"] == d for r in rows if r["btype"] == "height_step"),
                                                 alarm_any=sum(r["alarm_any"] for r in rows if r["btype"] == "height_step" and r["dz"] == d)) for d in (5.0, 15.0)},
                 median_peak_after_switch=float(np.median([r["peak_after"] for r in rows])),
                 A_degraded_detect_rate=SA[det]["degraded_all"]["detect_rate"], A_degraded_n=SA[det]["degraded_all"]["n"])
        SB[det] = o
    S["B"] = SB
    # ---------------- C ----------------
    C = [load(j["id"]) for j in plan["C"]]
    SC = {}
    cl_fa = sum(p["p_exp09"].max() >= TAUS["exp09"] for m, p in C if m["kind"] == "clean")
    n_cl = sum(m["kind"] == "clean" for m, p in C)
    crow = []
    for m, p in C:
        if m["kind"] == "clean":
            continue
        oc, lat = outcome(p["p_exp09"], TAUS["exp09"])
        crow.append(dict(m, outcome=oc, lat=lat, observable=m["first_observable_line"] >= 0, pk=float(p["p_exp09"].max())))
    for sweep in sorted({r["sweep"] for r in crow}):
        sub = [r for r in crow if r["sweep"] == sweep]
        SC[sweep] = {}
        for val in sorted({str(r["param"]) for r in sub}, key=lambda x: [float(t) for t in x.split("_")]):
            rr = [r for r in sub if str(r["param"]) == val]
            SC[sweep][val] = dict(agg(rr), n_observable=sum(r["observable"] for r in rr),
                                  by_pitch={str(pp): agg([r for r in rr if r["pitch"] == pp]) for pp in (1.0, 5.0)},
                                  detect_given_observable=agg([r for r in rr if r["observable"]]).get("detect_rate"))
    dt = [r for r in crow if r["sweep"] == "double_sep"]
    S["C"] = dict(clean_twin_false_alarms=[int(cl_fa), n_cl], sweeps=SC,
                  double_tip_by_observability={"observable": agg([r for r in dt if r["observable"]]), "unobservable": agg([r for r in dt if not r["observable"]])})
    (paths.RESULTS / "metrics" / "exp12_summary.json").write_text(json.dumps(S, indent=1, default=float))
    figures(A, SA, SB, B, crow, plan, S)
    print(json.dumps({k: S[k] for k in ("tau",)}))


def figures(A, SA, SB, B, crow, plan, S):
    tau9 = TAUS["exp09"]
    # 1 paired example: pick a double-... one per kind, observable, valid detect, pitch 1
    ex = {}
    for r in SA["exp09"]["_rows"]:
        if r["outcome"] == "valid" and r["observable"] and r["kind"] not in ex and r["pitch"] == 1.0:
            ex[r["kind"]] = r["surf"]
    fig, ax = plt.subplots(1, len(ex), figsize=(4 * len(ex), 3.2), sharey=True)
    ax = np.atleast_1d(ax)
    for a, (k, s) in zip(ax, ex.items()):
        a.plot(A[f"{s}_clean"][1]["p_exp09"], color="#4C78A8", label="clean tip")
        a.plot(A[f"{s}_{k}"][1]["p_exp09"], color="#E45756", label=k)
        a.axvline(ONSET, ls=":", c="k"); a.axhline(tau9, ls="--", c="gray")
        a.set_title(f"{s} ({A[f'{s}_clean'][0]['category']})", fontsize=9); a.set_xlabel("line")
    ax[0].set_ylabel("p_deg (exp09)"); ax[0].legend(fontsize=7)
    fig.suptitle("Matched pairs: same surface/noise, nominal vs degraded tip (simulation; dashed = tau_synth, dotted = onset)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "exp12_paired_pdeg_example.png", dpi=140); plt.close(fig)
    # 2 bar chart
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, det in zip(ax, ("exp09", "base")):
        kinds = ["gradual_blunting", "abrupt_fracture", "double_tip", "debris_pickup"]
        vals = [SA[det]["by_kind"][k]["detect_rate"] for k in kinds]
        bt = SB[det]["by_type"]
        names = kinds + ["clean twin FA"] + list(bt)
        vals += [SA[det]["clean_false_alarms"] / SA[det]["n_clean"]] + [bt[t]["alarm_any"] / bt[t]["n"] for t in bt]
        cols = ["#E45756"] * 4 + ["#4C78A8"] * (1 + len(bt))
        a.bar(range(len(vals)), vals, color=cols); a.set_xticks(range(len(vals))); a.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
        a.set_title(f"{det}: red = A detection rate (valid), blue = alarm rate on clean tip", fontsize=8); a.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG / "exp12_AB_bars.png", dpi=140); plt.close(fig)
    # 3 dose-response
    sweeps = sorted(S["C"]["sweeps"])
    fig, ax = plt.subplots(2, len(sweeps) - 0, figsize=(3.2 * len(sweeps), 5.5))
    for i, sw in enumerate(sweeps):
        d = S["C"]["sweeps"][sw]
        if sw == "double_sep":
            continue
        keys = list(d)
        x = [float(k) for k in keys]
        for pp, c in (("1.0", "#4C78A8"), ("5.0", "#F58518")):
            ax[0, i].plot(x, [d[k]["by_pitch"][pp].get("detect_rate", np.nan) for k in keys], "o-", c=c, label=f"{pp} nm/px")
            ax[1, i].plot(x, [d[k]["by_pitch"][pp].get("latency_median") or np.nan for k in keys], "o-", c=c)
        ax[0, i].set_title(sw, fontsize=9); ax[0, i].set_ylim(-0.05, 1.05)
    ax[0, 0].set_ylabel("detection prob (n=10/pitch)"); ax[1, 0].set_ylabel("median latency (lines)")
    # double tip panel
    i = sweeps.index("double_sep")
    dts = [r for r in crow if r["sweep"] == "double_sep"]
    for dz, c in ((0.0, "#4C78A8"), (1.0, "#F58518"), (3.0, "#54A24B")):
        for pp, ls in ((1.0, "-"), (5.0, "--")):
            seps = sorted({r["sep_nm"] for r in dts if r["pitch"] == pp})
            ax[0, i].plot(seps, [np.mean([r["outcome"] == "valid" for r in dts if r["pitch"] == pp and r["sep_nm"] == s and r["dz_nm"] == dz]) for s in seps],
                          ls, marker="o", c=c, label=f"dz={dz}, {pp}nm/px")
    ax[0, i].legend(fontsize=5); ax[0, i].set_xlabel("separation (nm)"); ax[0, i].set_ylim(-0.05, 1.05)
    fo = [(r["sep_nm"], r["lat"]) for r in dts if r["lat"] is not None]
    ax[1, i].scatter([a for a, b in fo], [b for a, b in fo], s=8); ax[1, i].set_xlabel("separation (nm)")
    for k in range(len(sweeps)):
        ax[1, k].set_xlabel(sweeps[k] + (" (nm)" if k != i else ""), fontsize=7)
    fig.suptitle("Dose-response, frozen exp09 at tau_synth (simulation)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "exp12_dose_response.png", dpi=140); plt.close(fig)
    # 4 double-tip observability map
    cats = sorted({r["category"] for r in dts}); seps = sorted({r["sep_nm"] for r in dts})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    maps = {}
    for a, (ttl, fn) in zip(ax, (("fraction observable (first_obs>=0)", lambda rr: np.mean([r["observable"] for r in rr])),
                                 ("fraction detected by exp09", lambda rr: np.mean([r["outcome"] == "valid" for r in rr])),
                                 ("detected | observable", lambda rr: np.mean([r["outcome"] == "valid" for r in rr if r["observable"]]) if any(r["observable"] for r in rr) else np.nan))):
        M = np.full((len(cats), len(seps)), np.nan); Nn = np.zeros_like(M)
        for ci, c in enumerate(cats):
            for si, s in enumerate(seps):
                rr = [r for r in dts if r["category"] == c and r["sep_nm"] == s]
                Nn[ci, si] = len(rr)
                if rr: M[ci, si] = fn(rr)
        im = a.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        a.set_xticks(range(len(seps))); a.set_xticklabels([f"{s:g}" for s in seps], fontsize=7)
        a.set_yticks(range(len(cats))); a.set_yticklabels(cats, fontsize=7); a.set_title(ttl, fontsize=8); a.set_xlabel("separation (nm; snapped to pitch)")
        for ci in range(len(cats)):
            for si in range(len(seps)):
                if not np.isnan(M[ci, si]): a.text(si, ci, f"{M[ci,si]:.2f}\nn={int(Nn[ci,si])}", ha="center", va="center", fontsize=5, color="w")
        maps[ttl] = M.tolist()
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.suptitle("Double-tip observability map (pooled over dz in {0,1,3} nm and both pitches; simulation)", fontsize=9)
    fig.savefig(FIG / "exp12_double_tip_observability_map.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    S["C"]["double_tip_map"] = dict(categories=cats, separations_nm=seps, maps=maps)
    (paths.RESULTS / "metrics" / "exp12_summary.json").write_text(json.dumps(S, indent=1, default=float))


if __name__ == "__main__":
    main()
