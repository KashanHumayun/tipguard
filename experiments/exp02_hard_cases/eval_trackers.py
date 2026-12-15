"""Exp02c: evaluate ghost-tracker scores as single-feature causal detectors on TRAIN.

For each score s(y) (NaN before line 103):
  * clean peak = max_y s(y); tau = smallest threshold with <= 1 of 30 clean scans above
    (official calibrate_threshold, FAR <= 5%). IN-SAMPLE on train -> screening only.
  * degraded scans: official latency (valid / premature / missed, N_y - y0 penalty).
  * separability: per-scan AUROC of post-onset lines (y >= y0) vs pre-onset lines
    (103 <= y < y0) and pooled line-level AUROC degraded-post vs clean lines.
  * offset estimate: final argmax cell vs truth (class 3).
Also reports the official baseline's outcomes on classes 3-4 from
data/processed/pred_baseline_train at the exp00 train tau.
"""
import json
import numpy as np
import pandas as pd
from src import paths
from src.preprocessing.decode_cache import labels
from src.features.ghost_features import expected_cell, expected_peak
paths.use_official_code()
from evaluation import metrics as M  # official formulas

TRAJ = paths.DATA_PROCESSED / "exp02_trajectories"
SCORES = [f"{t}_{k}" for t in ("corr", "pd") for k in ("s_max", "s_top10", "s_pos")]
NY = 1024


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not pos.size or not neg.size:
        return np.nan
    allv = np.concatenate([pos, neg]); r = pd.Series(allv).rank().to_numpy()
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def main():
    L = labels("train")
    T = {e["scan_id"]: np.load(TRAJ / f"{e['scan_id']}.npz") for e in L}
    rows, summary = [], {}
    for s in SCORES:
        clean_peaks = [np.nanmax(T[e["scan_id"]][s]) for e in L if e["degradation_class"] == 0]
        tau = M.calibrate_threshold(clean_peaks, 0.05)
        clean_lines = np.concatenate([T[e["scan_id"]][s][103:] for e in L if e["degradation_class"] == 0])
        per = []
        for e in L:
            c, y0, sid = e["degradation_class"], e["onset_line"], e["scan_id"]
            x = np.nan_to_num(T[sid][s], nan=-np.inf)
            trig = M.predicted_onset(x, tau)
            r = dict(score=s, scan_id=sid, cls=c, pitch=e["pixel_size_nm"], category=e["sample_category"],
                     onset=y0, first_obs=e["first_observable_line"], trigger=trig, peak=float(np.nanmax(T[sid][s])))
            if c > 0:
                lat, out = M.latency(trig, y0, NY)
                r.update(latency=lat, outcome=out,
                         scan_auroc=auroc(T[sid][s][y0:], T[sid][s][103:y0]))
            per.append(r)
        df = pd.DataFrame(per)
        deg = df[df.cls > 0]
        res = {"tau": tau, "far_train_clean": M.false_alarm_rate(clean_peaks, tau)}
        for key, g in [("all", deg)] + [(f"cls{c}", deg[deg.cls == c]) for c in (1, 2, 3, 4)] + \
                      [(f"cls{c}_p{int(p)}", deg[(deg.cls == c) & (deg.pitch == p)]) for c in (3, 4) for p in (1.0, 5.0)]:
            res[key] = {"n": len(g), "valid": int((g.outcome == "valid").sum()), "premature": int((g.outcome == "premature").sum()),
                        "missed": int((g.outcome == "missed").sum()), "lat_mean": float(g.latency.mean()),
                        "lat_median": float(g.latency.median()), "median_scan_auroc": float(g.scan_auroc.median()),
                        "line_auroc_vs_clean": auroc(np.concatenate([T[sid][s][y0:] for sid, y0 in zip(g.scan_id, g.onset)]), clean_lines)}
        summary[s] = res
        rows.append(df)
    allrows = pd.concat(rows)
    allrows.to_csv(paths.RESULTS / "metrics" / "exp02_tracker_per_scan.csv", index=False)

    # offset estimation for class 3 (final-line argmax cell, pd tracker and corr tracker)
    off = []
    for e in L:
        if e["degradation_class"] != 3:
            continue
        du, dv, dz = e["tip_params"]["offset_nm"]; p = e["pixel_size_nm"]
        pdc = tuple(T[e["scan_id"]]["pd_cell"][-1]); cc = tuple(T[e["scan_id"]]["corr_cell"][-1])
        ev, ek = expected_cell(du, dv, p); em, eck = expected_peak(du, dv, p)
        off.append(dict(scan_id=e["scan_id"], pitch=p, du=du, dv=dv, dz=dz, first_obs=e["first_observable_line"],
                        pd_cell=pdc, pd_expected=(ev, ek), pd_hit=bool(abs(pdc[0] - ev) <= 1 and abs(pdc[1] - ek) <= 1),
                        corr_cell=cc, corr_expected=(em, eck), corr_hit=bool(abs(cc[0] - em) <= 1 and (abs(cc[1] - eck) <= 1 or (em == 0 and abs(cc[1] + eck) <= 1)))))
    summary["offset_estimation_cls3"] = {"n": len(off), "pd_hits": sum(o["pd_hit"] for o in off), "corr_hits": sum(o["corr_hit"] for o in off), "rows": off}

    # official baseline on classes 3/4 (context)
    b = json.loads((paths.RESULTS / "metrics" / "exp00_baseline_train.json").read_text())
    btau = b["tau_train_clean_calibrated"]
    bl = []
    for e in L:
        if e["degradation_class"] in (3, 4):
            with np.load(paths.DATA_PROCESSED / "pred_baseline_train" / f"{e['scan_id']}.npz") as z:
                trig = M.predicted_onset(z["p_deg"], btau)
            lat, out = M.latency(trig, e["onset_line"], NY)
            bl.append(dict(cls=e["degradation_class"], pitch=e["pixel_size_nm"], outcome=out, latency=lat))
    bl = pd.DataFrame(bl)
    summary["baseline_cls34"] = {"tau": btau, **{f"cls{c}": {"valid": int(((bl.cls == c) & (bl.outcome == "valid")).sum()),
                                  "premature": int(((bl.cls == c) & (bl.outcome == "premature")).sum()),
                                  "missed": int(((bl.cls == c) & (bl.outcome == "missed")).sum()),
                                  "lat_mean": float(bl[bl.cls == c].latency.mean()), "lat_median": float(bl[bl.cls == c].latency.median())} for c in (3, 4)}}
    (paths.RESULTS / "metrics" / "exp02_tracker_eval.json").write_text(json.dumps(summary, indent=1, default=str))
    # concise print
    print("score            tau    | all: V/P/M  mean  med | cls1 V/P/M | cls2 V/P/M | cls3 V/P/M mean | cls4 V/P/M mean | lineAUC cls3 cls4")
    for s in SCORES:
        r = summary[s]
        f = lambda k: f"{r[k]['valid']}/{r[k]['premature']}/{r[k]['missed']}"
        print(f"{s:15s} {r['tau']:6.2f} | {f('all'):9s} {r['all']['lat_mean']:5.0f} {r['all']['lat_median']:4.0f} | {f('cls1'):8s} | {f('cls2'):8s} | {f('cls3'):8s} {r['cls3']['lat_mean']:4.0f} | {f('cls4'):8s} {r['cls4']['lat_mean']:4.0f} | {r['cls3']['line_auroc_vs_clean']:.2f} {r['cls4']['line_auroc_vs_clean']:.2f}")
    print("baseline cls3/4:", summary["baseline_cls34"])
    o = summary["offset_estimation_cls3"]; print(f"offset est cls3: pd {o['pd_hits']}/{o['n']}, corr {o['corr_hits']}/{o['n']}")


if __name__ == "__main__":
    main()
