"""Scientific diagnostics of Stage 5 (fit OOF mainly; dev only where stated).

Writes reports/stage5_diagnostics.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

import stage5_common as C
from spm import ROOT, detector as D, features, local as L, stage2
from evaluation import metrics

OOF = {"gbdt_A": "runs/stage3/standard/oof", "changeonly": "runs/stage5/changeonly/oof",
       "gbdt_B": "runs/stage3/regularised/oof", "cusum_oof": "runs/stage5/cusum/oof",
       "bayes_B": "runs/stage4/B/oof", "local": "runs/stage5/local/oof", "baseline": "runs/pred_train"}
IN_SAMPLE = {"gbdt_A": "runs/stage3/standard/fit", "changeonly": "runs/stage5/changeonly/fit",
             "local": "runs/stage5/local/fit", "bayes_B": "runs/stage4/B/fit"}
DEV = {"gbdt_A": "runs/stage3/standard/dev", "changeonly": "runs/stage5/changeonly/dev",
       "gbdt_B": "runs/stage3/regularised/dev", "cusum_oof": "runs/stage2/cusum/dev",
       "bayes_B": "runs/stage4/B/dev", "local": "runs/stage5/local/dev", "baseline": "runs/pred_train"}
D96 = [features.FEATURE_NAMES.index(f"{b}__d96") for b in features.BASE_NAMES]
ROUGH = features.BASE_NAMES.index("rough")


def read(folder, scan_id):
    with np.load(ROOT / folder / f"{scan_id}.npz") as z:
        return z["p_deg"]


def rank_correlation(a, b):
    rank = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1])


def drift_index(scan_id):
    """How far a scan's content moves from its own first 96 rows: mean over rows
    191.. of the median |d96| of the 21 base values. A description of the scan,
    used for correlation only."""
    matrix = stage2.cached(scan_id)[1]
    return float(np.nanmean(np.nanmedian(np.abs(matrix[191:, D96]), axis=1)))


def appearance(scans, dev):
    clean = [s for s in scans if not s["class"]]
    drift = [drift_index(s["id"]) for s in clean]
    rough = [float(np.nanmedian(stage2.cached(s["id"])[0][:96, ROUGH])) for s in clean]
    out = {"n_clean_oof": len(clean), "n_clean_dev": sum(not s["class"] for s in dev)}
    for m, folder in OOF.items():
        p = [read(folder, s["id"]) for s in clean]
        early, peak = [x[96:128].mean() for x in p], [x.max() for x in p]
        dev_p = [read(DEV[m], s["id"]) for s in dev if not s["class"]]
        out[m] = {"oof_early_vs_peak": rank_correlation(early, peak),
                  "oof_drift_vs_peak": rank_correlation(drift, peak),
                  "oof_reference_roughness_vs_peak": rank_correlation(rough, peak),
                  "dev_early_vs_peak": rank_correlation([x[96:128].mean() for x in dev_p], [x.max() for x in dev_p])}
    out["drift_index"] = {s["id"]: d for s, d in zip(clean, drift)}
    return out


def separation(scans, folders):
    """Threshold-free evidence. post: P(post-onset peak of a damaged scan > peak of
    a clean scan). pre: P(pre-onset peak of a damaged scan > peak of a clean scan
    over the same rows 96..onset-1); 0.5 means no difference before onset."""
    out = {}
    clean = [s for s in scans if not s["class"]]
    damaged = [s for s in scans if s["class"]]
    for m, folder in folders.items():
        cp = {s["id"]: read(folder, s["id"]) for s in clean}
        post, pre = [], []
        for s in damaged:
            p = read(folder, s["id"])
            after = p[s["onset"]:].max()
            post += [float(after > c.max()) + 0.5 * float(after == c.max()) for c in cp.values()]
            if s["onset"] > 104:
                before = p[96:s["onset"]].max()
                pre += [float(before > c[96:s["onset"]].max()) + 0.5 * float(before == c[96:s["onset"]].max())
                        for c in cp.values()]
        out[m] = {"post_onset_auc": float(np.mean(post)), "pre_onset_matched_auc": float(np.mean(pre))}
    return out


def by_class_post_peak(scans, folders):
    out = {}
    for m, folder in folders.items():
        clean = sorted(read(folder, s["id"]).max() for s in scans if not s["class"])
        tau = metrics.calibrate_threshold(clean, 0.05)
        cell = {"clean_peak_median": float(np.median(clean)), "tau": tau}
        for c in range(1, 5):
            peaks = [read(folder, s["id"])[s["onset"]:].max() for s in scans if s["class"] == c]
            cell[str(c)] = {"post_onset_peak_median": float(np.median(peaks)),
                            "share_above_clean_median": float(np.mean(np.array(peaks) > np.median(clean)))}
        out[m] = cell
    return out


def window_trajectories(job):
    params, scan = job
    core = L.LocalCore(params, scan["pitch"])
    xs = np.zeros((1024, len(L.WINDOWS)))
    for t, row in enumerate(stage2.cached(scan["id"])[0]):
        core.step(L.channel_values(row))
        if t >= L.WARMUP_ROWS:
            xs[t] = np.nan_to_num(core.window_x, nan=0.0)
    return scan["id"], xs


def persistence_score(x):
    out = np.zeros(len(x))
    for t in range(L.WARMUP_ROWS, len(x)):
        out[t] = x[max(L.WARMUP_ROWS, t - L.PERSISTENCE_ROWS + 1):t + 1].mean()
    return out / (1 + out)


def windows(scans):
    """Short and long window alone (fold statistics unchanged), against both."""
    fold_of = C.fold_of()
    models = [json.loads((ROOT / f"models/stage5_local_fold{k}.json").read_text()) for k in range(C.N_FOLDS)]
    with ProcessPoolExecutor(4) as pool:
        xs = dict(pool.map(window_trajectories, [(models[fold_of[s["id"]]], s) for s in scans]))
    out = {}
    variants = {"both": lambda x: x.max(axis=1), "16_only": lambda x: x[:, 0], "64_only": lambda x: x[:, 1]}
    for name, pick in variants.items():
        preds = [(persistence_score(pick(xs[s["id"]])), np.array([1.0, 0, 0, 0, 0])) for s in scans]
        if name == "both":
            assert all(np.allclose(p, read(OOF["local"], s["id"]), rtol=0, atol=1e-12)
                       for (p, _), s in zip(preds, scans))
        peaks = sorted((p.max() for (p, _), s in zip(preds, scans) if not s["class"]), reverse=True)
        tau = metrics.calibrate_threshold(peaks, 0.05)
        r = metrics.score_scans(C.scorable(scans, preds), tau)
        cell = {"tau": tau, "latency_mean": r["latency_lines"]["mean"], "outcomes": r["trigger_outcomes_degraded"]}
        if name == "both":
            longer = []
            for row in r["per_scan"]:
                if row["degradation_class"] and row.get("outcome") == "valid":
                    longer.append(bool(xs[row["scan_id"]][row["predicted_onset"], 1]
                                       > xs[row["scan_id"]][row["predicted_onset"], 0]))
            cell["valid_alarms_where_64_window_dominates"] = f"{sum(longer)}/{len(longer)}"
        out[name] = cell
    # rank correlation of the two windows' clean-scan peaks
    clean = [s for s in scans if not s["class"]]
    out["clean_peak_rank_correlation_16_vs_64"] = rank_correlation(
        [xs[s["id"]][:, 0].max() for s in clean], [xs[s["id"]][:, 1].max() for s in clean])
    out["low_clean_peaks"] = {s["id"]: {"peak": float(read(OOF["local"], s["id"]).max()),
                                        "finite_channel_share": float(np.isfinite(stage2.cached(s["id"])[0][:, L._AT]).mean())}
                              for s in clean if read(OOF["local"], s["id"]).max() < 0.2}
    return out


def synthetic():
    """Noise-free channels; the radius (or roughness and the 10-40 nm band together)
    changes by `size` clean spreads (Stage 2 sigma), as a step or a linear ramp,
    starting at row 300. Rows from onset to the alarm at each method's OOF tau."""
    oof = json.loads((ROOT / "reports/stage5_oof.json").read_text())["tau"]
    local = L.load_params(ROOT / "configs/stage5_local.json")
    cusum = D.load_params(ROOT / "configs/detector_cusum.json")
    onset = 300
    out = {}
    for pitch in (1.0, 5.0):
        sigma = cusum["pitch"][D.pitch_key(pitch)]["spread"]
        ghost = cusum["pitch"][D.pitch_key(pitch)]["ghost_center"]
        for route, names in (("radius", ("app_log_radius",)), ("rough+band_high", ("rough", "band_high"))):
            for ramp in (0, 100, 300):
                for size in (5, 10, 30):
                    base = np.zeros((1024, len(features.BASE_NAMES)), dtype=np.float32)
                    t = np.arange(1024)
                    shape = np.clip((t - onset + 1) / max(ramp, 1), 0, 1)
                    for n in names:
                        base[:, features.BASE_NAMES.index(n)] = (size * sigma[n] * shape).astype(np.float32)
                    p_local = L.run_cached(local, pitch, base)[0]
                    core = D.StatisticalCore(cusum, pitch)
                    p_cusum = []
                    for b in base:
                        values = np.array([b[features.BASE_NAMES.index(n)] if n != "ghost_excess96" else ghost
                                           for n in D.NAMES], dtype=np.float64)
                        p_cusum.append(core.outputs(*core.step(values))[0])
                    p_cusum = np.array(p_cusum)
                    delay = lambda p, tau: int(np.argmax(p >= tau)) - onset if (p >= tau).any() else None
                    out[f"{pitch:g}nm|{route}|ramp{ramp}|{size}sigma"] = {
                        "local": delay(p_local, oof["local"]), "cusum": delay(p_cusum, oof["cusum_oof"]),
                        "local_peak": float(p_local.max())}
    return out


def drifting_clean(scans, dev):
    """Peaks of the clean scans that set or broke earlier thresholds, against each
    method's own OOF tau."""
    tau = json.loads((ROOT / "reports/stage5_oof.json").read_text())["tau"]
    out = {}
    for sid in ("scan_train_123", "scan_train_069"):
        out[sid] = {m: {"peak": float(read(f, sid).max()), "alarm": bool(read(f, sid).max() >= tau[m])}
                    for m, f in OOF.items()}
    for sid in ("scan_train_091", "scan_train_120", "scan_train_013"):
        out[sid] = {m: {"peak": float(read(f, sid).max()), "alarm": bool(read(f, sid).max() >= tau[m])}
                    for m, f in DEV.items()}
    return out


def gap(scans):
    """Generalisation gap of both tree models: in-sample against OOF."""
    training = {"gbdt_A": json.loads((ROOT / "reports/stage3_training.json").read_text())["standard"],
                "changeonly": json.loads((ROOT / "reports/stage5_changeonly_training.json").read_text())}
    sep_in = separation(scans, {m: IN_SAMPLE[m] for m in ("gbdt_A", "changeonly")})
    sep_oof = separation(scans, {m: OOF[m] for m in ("gbdt_A", "changeonly")})
    out = {}
    for m in ("gbdt_A", "changeonly"):
        out[m] = {"log_loss_in_sample": training[m]["weighted_log_loss_in_sample"],
                  "log_loss_oof": training[m]["weighted_log_loss_out_of_fold"],
                  "post_onset_auc_in_sample": sep_in[m]["post_onset_auc"],
                  "post_onset_auc_oof": sep_oof[m]["post_onset_auc"]}
    return out


def main():
    scans, dev = C.fit_scans(), stage2.scan_table("dev")
    out = {"appearance": appearance(scans, dev),
           "separation_oof": separation(scans, OOF),
           "separation_dev": separation(dev, DEV),
           "post_onset_peaks_by_class_oof": by_class_post_peak(scans, OOF),
           "generalisation_gap": gap(scans),
           "windows": windows(scans),
           "synthetic": synthetic(),
           "drifting_clean": drifting_clean(scans, dev)}
    C.dump(ROOT / "reports/stage5_diagnostics.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
