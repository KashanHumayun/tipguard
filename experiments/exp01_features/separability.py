"""Analyses 1-3: per-feature separability, normalisation comparison (H4), trace-retrace (H3).

Outputs results/metrics/exp01_separability_*.csv and exp01_normalisation.json.
"""
import json
import numpy as np
import pandas as pd
from common import CFG, CLASS_NAMES, auroc, load_all, paths
from src.features.reference import static_z, rolling_z, no_ref_z

REF = CFG["ref_end"]; EARLY = 100
entries, feats, names = load_all()
nf = len(names)
OUT = paths.RESULTS / "metrics"; OUT.mkdir(parents=True, exist_ok=True)

# --- 1. per-scan AUROC (raw feature, post-onset vs pre-onset lines within the scan)
rows = []
for e in entries:
    c, y0 = e["degradation_class"], e["onset_line"]
    if c == 0:
        continue
    F = feats[e["scan_id"]]
    zs = static_z(F, REF, CFG["z_clip"])
    for j, n in enumerate(names):
        rows.append(dict(scan_id=e["scan_id"], cls=c, pitch=e["pixel_size_nm"], feature=n,
                         auroc_all=auroc(F[y0:, j], F[:y0, j]),
                         auroc_early=auroc(F[y0:y0 + EARLY, j], F[:y0, j]),
                         med_z_early=float(np.median(zs[y0:y0 + EARLY, j]))))
per_scan = pd.DataFrame(rows)
per_scan.to_csv(OUT / "exp01_separability_per_scan.csv", index=False)
agg = (per_scan.groupby(["feature", "cls", "pitch"])
       .agg(median_auroc_early=("auroc_early", "median"), median_auroc_all=("auroc_all", "median"),
            median_z_early=("med_z_early", "median"),
            frac_scans_strong=("auroc_early", lambda a: float(np.mean(np.abs(np.asarray(a) - 0.5) > 0.25))))
       .reset_index())
agg.to_csv(OUT / "exp01_separability_by_class_pitch.csv", index=False)

# --- 2. normalisation comparison: pooled line AUROC, early post-onset degraded lines vs clean lines>=REF
# 'none' = global per-pitch median/MAD of each feature over all train clean-scan lines (an in-sample
# global standardisation: the most favourable version of 'no self-reference').
glob = {}
for p in (1.0, 5.0):
    block = np.vstack([feats[e["scan_id"]] for e in entries if e["degradation_class"] == 0 and e["pixel_size_nm"] == p])
    med = np.nanmedian(block, 0); mad = np.nanmedian(np.abs(block - med), 0) * 1.4826 + 1e-9
    glob[p] = (med, mad)
Z = {"static": {}, "rolling": {}, "none": {}}
for e in entries:
    F = feats[e["scan_id"]]; sid = e["scan_id"]
    Z["static"][sid] = static_z(F, REF, CFG["z_clip"])
    Z["rolling"][sid] = rolling_z(F, CFG["rolling"]["window"], CFG["rolling"]["gap"], REF, CFG["z_clip"])
    Z["none"][sid] = no_ref_z(F, REF, CFG["z_clip"], *glob[e["pixel_size_nm"]])
np.savez_compressed(paths.DATA_PROCESSED / "features" / "exp01_z.npz",
                    **{f"{m}__{sid}": z.astype(np.float32) for m in Z for sid, z in Z[m].items()})

norm = {}
for m in Z:
    res = {}
    for c in range(1, 5):
        for p in (1.0, 5.0):
            pos = np.vstack([Z[m][e["scan_id"]][e["onset_line"]:e["onset_line"] + EARLY] for e in entries
                             if e["degradation_class"] == c and e["pixel_size_nm"] == p])
            neg = np.vstack([Z[m][e["scan_id"]][REF:] for e in entries
                             if e["degradation_class"] == 0 and e["pixel_size_nm"] == p])
            res[f"{c}|{p}"] = {n: auroc(pos[:, j], neg[:, j]) for j, n in enumerate(names)}
    # clean-scan peaks: max |z| over lines >= REF per clean scan (drives tau)
    peaks = np.array([np.abs(Z[m][e["scan_id"]][REF:]).max(0) for e in entries if e["degradation_class"] == 0])
    clean_frac_clip = {n: float(np.mean(peaks[:, j] >= CFG["z_clip"] - 1e-9)) for j, n in enumerate(names)}
    clean_mean_absz = {n: float(np.mean([np.abs(Z[m][e["scan_id"]][REF:, j]).mean()
                       for e in entries if e["degradation_class"] == 0])) for j, n in enumerate(names)}
    norm[m] = {"pooled_line_auroc": res, "clean_frac_scans_hitting_clip": clean_frac_clip,
               "clean_mean_abs_z": clean_mean_absz}
(OUT / "exp01_normalisation.json").write_text(json.dumps(norm, indent=1))

# --- summaries printed
pd.set_option("display.width", 200, "display.max_columns", 20)
tab = agg.pivot_table(index="feature", columns=["cls", "pitch"], values="median_auroc_early").round(2)
tab.columns = [f"{CLASS_NAMES[c][:5]}@{int(p)}" for c, p in tab.columns]
print("Median per-scan AUROC (first 100 post-onset lines vs pre-onset), raw features:\n", tab)
dev = (tab - 0.5).abs().mean(1).sort_values(ascending=False)
print("\nMean |AUROC-0.5| over class x pitch:\n", dev.round(3))
for m in Z:
    s = pd.DataFrame(norm[m]["pooled_line_auroc"]).T
    print(f"\n[{m}] pooled line AUROC |.-0.5| mean over class x pitch (top 6):",
          (s - 0.5).abs().mean().sort_values(ascending=False).head(6).round(3).to_dict())
    print(f"[{m}] clean mean |z| (median over features): {np.median(list(norm[m]['clean_mean_abs_z'].values())):.2f}; "
          f"frac clean scans hitting clip (median over features): {np.median(list(norm[m]['clean_frac_scans_hitting_clip'].values())):.2f}")
