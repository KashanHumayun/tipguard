"""R7 gap diagnosis, evaluation (amendment A5). The frozen bagD runs on every level; nothing is trained or tuned.

For each level: (1) evidence separation per degraded scan = mean clipped bagD evidence after first_observable minus
mean before onset (lines >= 103), compared with the per-scan range of the 8 official afMLevel degraded train scans;
(2) morphology descriptors of the healthy lines (r7_gap.descriptors) vs the official afMLevel envelope;
(3) detection with the DEPLOYED operating point (tau from the 30 official-train clean peaks, 5 %) -> clean alarm rate,
valid/premature/missed and mean latency; and at the level's own matched 5 % tau.
A level "reproduces the gap" iff median separation lies inside the afMLevel range AND every morphology descriptor
median lies inside the official envelope.

  PYTHONPATH=. .venv/bin/python experiments/exp22_research/r2_cache.py r7_A r7_A_acq ...   (bagD evidence first)
  OMP_NUM_THREADS=4 PYTHONPATH=. .venv/bin/python experiments/exp22_research/r7_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
import r7_gap as G  # noqa: E402
from src import paths  # noqa: E402
from src.models.learned_detector import REF_END, cusum_scores, to_p  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402

paths.use_official_code()
from evaluation import metrics  # noqa: E402

DP = paths.DATA_PROCESSED
DESC = ("fg", "p99", "fg_height_med", "width_px", "bg_std", "hf_power", "comp_len_med")


def llr(name):
    with np.load(DP / "exp22" / f"llr_{name}.npz") as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def separation(x, e):
    x = np.clip(x, -5, 5); y0, fo = e["onset_line"], e.get("first_observable_line")
    if e["degradation_class"] == 0 or fo is None or fo < 0 or y0 <= REF_END + 10:
        return np.nan
    return float(x[max(fo, REF_END):].mean() - x[REF_END:y0].mean())


def detect(es, P, tau):
    lat, oc, fa = [], {"valid": 0, "premature": 0, "missed": 0}, []
    for e in es:
        t = metrics.predicted_onset(P[e["scan_id"]], tau)
        if e["degradation_class"] == 0:
            fa.append(t >= 0)
        else:
            l, o = metrics.latency(t, e["onset_line"], 1024); lat.append(l); oc[o] += 1
    return dict(mean=round(float(np.mean(lat)), 1), clean_alarm_rate=round(float(np.mean(fa)), 3), **oc)


def main():
    tr = labels("train"); Lt = llr("train")
    Pt = {s: to_p(cusum_scores(v, 1.0, 5.0), 10.0) for s, v in Lt.items()}
    tau_dep = metrics.calibrate_threshold([Pt[e["scan_id"]].max() for e in tr if e["degradation_class"] == 0], 0.05)
    af = [e for e in tr if e["sample_source"] == "afMLevel"]
    sep_af = [separation(Lt[e["scan_id"]], e) for e in af if e["degradation_class"] > 0]
    sep_af = [v for v in sep_af if np.isfinite(v)]
    ref = [G.descriptors(load_scan("train", e["scan_id"])[0]) for e in af]
    env = {k: (float(np.nanmin([r[k] for r in ref])), float(np.nanmax([r[k] for r in ref]))) for k in DESC}
    an = [e for e in tr if e["sample_source"] == "analytic" and e["sample_category"] in ("linear_fibers", "circular_fibers")]
    sep_an = [v for v in (separation(Lt[e["scan_id"]], e) for e in an) if np.isfinite(v)]
    out = dict(tau_deployed=float(tau_dep), afMLevel=dict(sep_per_scan=sep_af, sep_median=float(np.median(sep_af)),
               sep_range=[float(min(sep_af)), float(max(sep_af))], envelope=env),
               train_analytic_fibres=dict(n=len(sep_an), sep_median=float(np.median(sep_an))))
    print(f"official afMLevel separation per scan {np.round(sep_af, 2).tolist()} (median {np.median(sep_af):.2f});"
          f" official analytic fibre scans median {np.median(sep_an):.2f}; tau_deployed {tau_dep:.4f}")
    for lev in G.LEVELS:
        name = f"r7_{lev}"
        es = json.loads((DP / "exp09" / "feats" / name / "_entries.json").read_text())
        L = llr(name)
        P = {s: to_p(cusum_scores(v, 1.0, 5.0), 10.0) for s, v in L.items()}
        sep = np.array([separation(L[e["scan_id"]], e) for e in es])
        sep = sep[np.isfinite(sep)]
        D = []
        for e in es:
            if e["degradation_class"] == 0:
                with np.load(DP / "synth" / name / f"{e['scan_id']}.npz") as a:
                    D.append(G.descriptors(a["height_trace"]))
        dmed = {k: float(np.nanmedian([d[k] for d in D])) for k in DESC}
        inside = {k: env[k][0] <= dmed[k] <= env[k][1] for k in DESC}
        peaks = sorted((float(P[e["scan_id"]].max()) for e in es if e["degradation_class"] == 0), reverse=True)
        tau_own = metrics.calibrate_threshold(peaks, 0.05)
        by_pitch = {str(p): float(np.nanmedian([separation(L[e["scan_id"]], e) for e in es if e["pixel_size_nm"] == p]))
                    for p in (1.0, 5.0)}
        r = dict(n=len(es), sep_median=float(np.median(sep)), sep_iqr=[float(np.percentile(sep, 25)), float(np.percentile(sep, 75))],
                 sep_by_pitch=by_pitch, morph_median=dmed, morph_inside=inside,
                 deployed=detect(es, P, tau_dep), own5=detect(es, P, tau_own),
                 reproduces_gap=bool(min(sep_af) <= np.median(sep) <= max(sep_af) and all(inside.values())))
        out[lev] = r
        print(f"{lev:6s} sep {r['sep_median']:5.2f} [{r['sep_iqr'][0]:.2f},{r['sep_iqr'][1]:.2f}] pitch1/5 {by_pitch['1.0']:.2f}/{by_pitch['5.0']:.2f}"
              f" | morph out: {[k for k, v in inside.items() if not v]} | deployed {r['deployed']} | own5 mean {r['own5']['mean']}"
              f" | GAP {r['reproduces_gap']}", flush=True)
    (paths.RESULTS / "metrics" / "exp22_r7_gap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
