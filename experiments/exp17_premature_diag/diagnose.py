"""EXP17: what drives exp10_hard's official premature alarms? (diagnostic, no training)

  PYTHONPATH=. .venv/bin/python experiments/exp17_premature_diag/diagnose.py

H_a (within-surface texture drift): at the trigger line of premature alarms, line texture departs from the
     reference block (lines 0-102) more than at valid trigger lines or on clean scans.
H_b (confounders): premature scans have atypical confounder settings (drift, tilt, bow, noise, parachuting).
Texture per line = robust std of the levelled trace line (MAD * 1.4826) and the 95-5 % height range.
Departure z = (stat - median_ref) / MAD_ref over a causal 16-line window ending at the line.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402
from src.evaluation.cv_eval import LB_DIR  # noqa: E402
from src.preprocessing.decode_cache import labels, load_scan  # noqa: E402

REF = 103
W = 16


def line_stats(trace):
    x = np.arange(trace.shape[1])
    A = np.vstack([x, np.ones_like(x)]).T.astype(float)
    coef, *_ = np.linalg.lstsq(A, trace.T.astype(float), rcond=None)
    lev = trace - (A @ coef).T
    med = np.median(lev, axis=1, keepdims=True)
    rstd = 1.4826 * np.median(np.abs(lev - med), axis=1)
    rng = np.percentile(lev, 95, axis=1) - np.percentile(lev, 5, axis=1)
    return np.vstack([rstd, rng])  # (2, n_lines)


def departure(stat):
    ref = stat[:REF]
    m, s = np.median(ref), 1.4826 * np.median(np.abs(ref - np.median(ref))) + 1e-9
    win = np.convolve(stat, np.ones(W) / W, mode="full")[: stat.size]  # causal moving mean
    return (win - m) / s


def main():
    ents = {e["scan_id"]: e for e in labels("train")}
    t = pd.read_csv(LB_DIR / "exp10_n3000_hard_per_scan.csv").set_index("scan_id")
    rows = []
    for sid, e in ents.items():
        tr, _ = load_scan("train", sid)
        st = line_stats(np.asarray(tr))
        z = np.vstack([departure(st[0]), departure(st[1])])
        r = t.loc[sid]
        kind = "clean" if e["degradation_class"] == 0 else r.outcome
        trig = int(r.trig)
        rec = dict(scan_id=sid, kind=kind, pitch=e["pixel_size_nm"], category=e["sample_category"],
                   source=e["sample_source"], trig=trig, onset=e["onset_line"],
                   max_abs_z_pre_onset_std=float(np.max(np.abs(z[0, REF:(e["onset_line"] if e["onset_line"] > 0 else 1024)]))),
                   max_abs_z_pre_onset_rng=float(np.max(np.abs(z[1, REF:(e["onset_line"] if e["onset_line"] > 0 else 1024)]))))
        if trig >= REF:
            rec["z_std_at_trig"] = float(z[0, trig]); rec["z_rng_at_trig"] = float(z[1, trig])
        for k, v in (e.get("confounders") or {}).items():
            rec[f"c_{k}"] = float(v)
        rows.append(rec)
    df = pd.DataFrame(rows)
    out = {}
    g = df.groupby("kind")
    out["n"] = g.size().to_dict()
    for col in ("z_std_at_trig", "z_rng_at_trig", "max_abs_z_pre_onset_std", "max_abs_z_pre_onset_rng"):
        out[col] = {k: dict(median=float(np.nanmedian(np.abs(v[col]))), q75=float(np.nanpercentile(np.abs(v[col]), 75)),
                            n=int(v[col].notna().sum())) for k, v in g if v[col].notna().any()}
    a = df[df.kind == "premature"]; b = df[df.kind == "valid"]
    for col in ("z_std_at_trig", "z_rng_at_trig", "max_abs_z_pre_onset_std", "max_abs_z_pre_onset_rng"):
        p = mannwhitneyu(np.abs(a[col].dropna()), np.abs(b[col].dropna())).pvalue if a[col].notna().sum() and b[col].notna().sum() else None
        out.setdefault("mw_premature_vs_valid", {})[col] = p
    deg = df[df.kind.isin(["premature", "valid", "missed"])]
    conf = {}
    for c in [c for c in df.columns if c.startswith("c_")]:
        x, y = np.abs(deg[deg.kind == "premature"][c]), np.abs(deg[deg.kind != "premature"][c])
        conf[c] = dict(median_abs_premature=float(x.median()), median_abs_other=float(y.median()),
                       mw_p=float(mannwhitneyu(x, y).pvalue))
    out["confounders_premature_vs_other_degraded"] = conf
    out["premature_scans"] = df[df.kind == "premature"][["scan_id", "pitch", "category", "source", "trig", "onset",
                                                         "z_std_at_trig", "z_rng_at_trig"]].round(2).to_dict("records")
    df.to_csv(paths.RESULTS / "metrics" / "exp17_premature_diag_per_scan.csv", index=False)
    (paths.RESULTS / "metrics" / "exp17_premature_diag.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "premature_scans"}, indent=1, default=lambda o: round(o, 3)))
    for r in out["premature_scans"]:
        print(r)


if __name__ == "__main__":
    main()
