"""Scientific diagnostics of the two supervised candidates.

Fitting scans are examined out of fold wherever possible. Development scans are
described but nothing is chosen from them. Writes reports/stage3_diagnostics.json.
"""

import json

import numpy as np

import stage3_common as C
from spm import ROOT, features, stage2, supervised as S
import stage2_evaluate as E
import stage3_evaluate as V
from evaluation import metrics

CANDIDATES = ("standard", "regularised")
ONSET_BINS = (-384, -192, -64, 0, 32, 96, 256, 512)
ROW_BINS = (96, 192, 320, 512, 768, 1024)


def read(name, split, scan_id):
    with np.load(C.RUNS / name / split / f"{scan_id}.npz") as z:
        return z["p_deg"], z["class_probs"]


def row_losses(probs, scan):
    y = S.row_labels(scan["class"], scan["onset"])[96:]
    q = np.clip(probs[96:], 1e-15, 1)
    five = -np.log(q[np.arange(y.size), y])
    two = -np.log(np.where(y == 0, q[:, 0], np.clip(1 - q[:, 0], 1e-15, 1)))
    return five, two


def losses_by_split(name, scans):
    out = {}
    for label, split in (("fit_in_sample", "fit"), ("fit_out_of_fold", "oof"), ("dev", "dev")):
        table = scans["dev" if split == "dev" else "fit"]
        both = {s["id"]: row_losses(read(name, split, s["id"])[1], s) for s in table}
        out[label] = {"five_class": C.weighted_log_loss(table, {k: v[0] for k, v in both.items()}),
                      "clean_vs_damaged": C.weighted_log_loss(table, {k: v[1] for k, v in both.items()})}
    return out


def scan_peaks(name, split, table):
    clean = [float(read(name, split, s["id"])[0].max()) for s in table if not s["class"]]
    after = [float(read(name, split, s["id"])[0][s["onset"]:].max()) for s in table if s["class"]]
    wins = np.mean([[a > c for c in clean] for a in after])
    return {"clean_median_peak": float(np.median(clean)), "damaged_median_peak_after_onset": float(np.median(after)),
            "probability_damaged_peak_exceeds_clean_peak": float(wins)}


def importance(name, scans, fold_of):
    """Split gain of the full model; permutation importance on held-out folds."""
    columns = S.family_columns()
    with np.load(C.MODELS / f"stage3_{name}.npz") as z:
        gain = np.bincount(z["feature"][~z["leaf"] & (z["gain"] > 0)],
                           weights=z["gain"][~z["leaf"] & (z["gain"] > 0)],
                           minlength=len(features.FEATURE_NAMES))
    share = gain / gain.sum()
    top = np.argsort(share)[::-1][:15]
    out = {"gain_share_by_family": {f: float(share[c].sum()) for f, c in columns.items()},
           "features_per_family": {f: len(c) for f, c in columns.items()},
           "gain_share_by_temporal_form": {
               kind: float(sum(v for f, v in zip(features.FEATURE_NAMES, share) if f.endswith("__" + kind)))
               for kind in features.TEMPORAL},
           "top_features_by_gain": [[features.FEATURE_NAMES[i], float(share[i])] for i in top]}

    models = [S.TreeModel.load(C.MODELS / f"stage3_{name}_fold{k}.npz") for k in range(5)]
    held = {k: [s for s in scans if fold_of[s["id"]] == k] for k in range(5)}
    matrices = {k: np.concatenate([stage2.cached(s["id"])[1][96::4] for s in held[k]]) for k in held}
    rng = np.random.default_rng(S.SEED)

    def loss(family):
        five, two = {}, {}
        for k, model in enumerate(models):
            x = matrices[k]
            if family:
                x = x.copy()
                x[:, columns[family]] = x[rng.permutation(len(x))][:, columns[family]]
            q = np.stack([model.probabilities(row) for row in x])
            start = 0
            for s in held[k]:
                n = len(range(96, 1024, 4))
                probs = np.zeros((n, 5))
                probs[:] = q[start:start + n]
                start += n
                y = S.row_labels(s["class"], s["onset"])[96::4]
                p = np.clip(probs, 1e-15, 1)
                five[s["id"]] = -np.log(p[np.arange(n), y])
                two[s["id"]] = -np.log(np.where(y == 0, p[:, 0], np.clip(1 - p[:, 0], 1e-15, 1)))
        weights = S.row_weights([s["class"] for s in scans], [s["onset"] for s in scans])
        total = sum(w[::4].sum() for w in weights)
        return [sum(np.dot(w[::4], d[s["id"]]) for s, w in zip(scans, weights)) / total
                for d in (five, two)]

    base = loss(None)
    out["out_of_fold_loss_every_4th_row"] = {"five_class": float(base[0]), "clean_vs_damaged": float(base[1])}
    out["permutation_loss_increase"] = {}
    for family in columns:
        repeats = np.array([loss(family) for _ in range(3)]) - base
        out["permutation_loss_increase"][family] = {
            "five_class": float(repeats[:, 0].mean()), "clean_vs_damaged": float(repeats[:, 1].mean())}
    return out


def operating_point(table, outputs, tau=None):
    """Official scores; tau = the rule on these clean scans when not given."""
    if tau is None:
        tau = metrics.calibrate_threshold([p.max() for s, (p, _) in zip(table, outputs) if not s["class"]], 0.05)
    r = metrics.score_scans(V.scorable(table, outputs), tau)
    clean = [x for x in r["per_scan"] if not x["degradation_class"]]
    return {"tau": tau, "false_alarms": sum(x["predicted_onset"] >= 0 for x in clean),
            "n_clean": len(clean), "latency_mean": r["latency_lines"]["mean"],
            "outcomes": r["trigger_outcomes_degraded"], "macro_f1": r["macro_f1"],
            "valid_by_class": [sum(x["degradation_class"] == c and x.get("outcome") == "valid"
                                   for x in r["per_scan"]) for c in range(1, 5)]}


def radius_reliance(name, config, scans, fold_of):
    persistence = config["persistence_rows"]
    folds = [S.TreeModel.load(C.MODELS / f"stage3_{name}_fold{k}.npz") for k in range(5)]
    full = S.TreeModel.load(ROOT / config["model_file"])

    def run(model, scan):
        p, q = S.run_cached(model, S.hide_radius(stage2.cached(scan["id"])[1]), persistence)
        return p, q[-1]

    hidden_oof = [run(folds[fold_of[s["id"]]], s) for s in scans["fit"]]
    hidden_dev = [run(full, s) for s in scans["dev"]]
    seen_oof = V.load(C.RUNS / name / "oof", scans["fit"])
    seen_dev = V.load(C.RUNS / name / "dev", scans["dev"])
    out = {"out_of_fold": {
               "with_radius": operating_point(scans["fit"], seen_oof, config["tau_oof"]),
               "radius_hidden_same_tau": operating_point(scans["fit"], hidden_oof, config["tau_oof"]),
               "radius_hidden_recalibrated": operating_point(scans["fit"], hidden_oof)},
           "dev": {"with_radius": operating_point(scans["dev"], seen_dev, config["tau"]),
                   "radius_hidden_same_tau": operating_point(scans["dev"], hidden_dev, config["tau"])}}
    # scans where the radius is naturally absent more often than present
    column = features.BASE_NAMES.index("app_log_radius")
    missing = [float(np.mean(~np.isfinite(stage2.cached(s["id"])[0][96:, column]))) for s in scans["fit"]]
    for label, keep in (("radius_mostly_present", [m <= 0.5 for m in missing]),
                        ("radius_mostly_missing", [m > 0.5 for m in missing])):
        table = [s for s, k in zip(scans["fit"], keep) if k]
        rows = metrics.score_scans(V.scorable(table, [o for o, k in zip(seen_oof, keep) if k]),
                                   config["tau_oof"])
        out["out_of_fold"][label] = {
            "n_scans": len(table), "latency_mean": rows["latency_lines"]["mean"],
            "outcomes": rows["trigger_outcomes_degraded"],
            "false_alarm_rate": rows["false_alarm_rate_clean"]}
    return out


def around_onset(name, split, table):
    """Mean p_deg by rows relative to onset: scan averages, then mean over scans."""
    out = {}
    for c in range(1, 5):
        cells = [[] for _ in ONSET_BINS[:-1]]
        for s in (s for s in table if s["class"] == c):
            p = read(name, split, s["id"])[0]
            delta = np.arange(p.size) - s["onset"]
            for i, (lo, hi) in enumerate(zip(ONSET_BINS[:-1], ONSET_BINS[1:])):
                keep = (delta >= lo) & (delta < hi) & (np.arange(p.size) >= 96)
                if keep.any():
                    cells[i].append(p[keep].mean())
        out[str(c)] = {"mean": [float(np.mean(v)) if v else None for v in cells],
                       "n_scans": [len(v) for v in cells]}
    return out


def by_row_position(name, split, table):
    """Mean p_deg of undamaged rows by row position (a learned position prior?)."""
    out = {}
    for label, keep_scan in (("clean_scans", lambda s: not s["class"]), ("before_onset", lambda s: s["class"])):
        cells = [[] for _ in ROW_BINS[:-1]]
        for s in filter(keep_scan, table):
            p = read(name, split, s["id"])[0]
            end = s["onset"] if s["class"] else p.size
            for i, (lo, hi) in enumerate(zip(ROW_BINS[:-1], ROW_BINS[1:])):
                if min(hi, end) > lo:
                    cells[i].append(p[lo:min(hi, end)].mean())
        out[label] = {"mean": [float(np.mean(v)) if v else None for v in cells],
                      "n_scans": [len(v) for v in cells]}
    return out


def start_of_scan(name, table, split):
    """Rank correlation, over undamaged scans, of the mean score in the first 32
    rows after warm-up (nothing has had time to change) with the peak score."""
    early, peak = [], []
    for s in table:
        if not s["class"]:
            p = read(name, split, s["id"])[0]
            early.append(p[96:128].mean())
            peak.append(p.max())
    rank = lambda v: np.argsort(np.argsort(v))
    return {"n": len(early), "rank_correlation": float(np.corrcoef(rank(early), rank(peak))[0, 1]),
            "early_score_range": [float(min(early)), float(max(early))]}


def out_of_fold_against_references(results):
    """80 damaged fit scans; every method at 1 false alarm in the 20 clean ones."""
    out = {}
    for name in CANDIDATES:
        for other in ("cusum", "baseline"):
            merged = {"a": {"fit": results["results"][f"{name}_oof_tau"]["oof"]},
                      "b": {"fit": results["results"][other]["fit"]}}
            out[f"{name}_minus_{other}"] = E.paired(merged, "fit", "a", "b")
    return out


def main():
    scans = {split: stage2.scan_table(split) for split in stage2.ALLOWED}
    fold_of = C.folds(scans["fit"])
    results = json.loads((ROOT / "reports/stage3_results.json").read_text())
    out = {"onset_bins": ONSET_BINS, "row_bins": ROW_BINS,
           "out_of_fold_paired_latency": out_of_fold_against_references(results)}
    for name in CANDIDATES:
        config = S.load_config(ROOT / f"configs/stage3_{name}.json")
        out[name] = {
            "log_loss": losses_by_split(name, scans),
            "scan_separation": {label: scan_peaks(name, split, scans["dev" if split == "dev" else "fit"])
                                for label, split in (("fit_in_sample", "fit"), ("fit_out_of_fold", "oof"),
                                                     ("dev", "dev"))},
            "importance": importance(name, scans["fit"], fold_of),
            "radius": radius_reliance(name, config, scans, fold_of),
            "around_onset": {"out_of_fold": around_onset(name, "oof", scans["fit"]),
                             "dev": around_onset(name, "dev", scans["dev"])},
            "clean_start_vs_peak": {"out_of_fold": start_of_scan(name, scans["fit"], "oof"),
                                    "dev": start_of_scan(name, scans["dev"], "dev")},
            "row_position": {"out_of_fold": by_row_position(name, "oof", scans["fit"]),
                             "dev": by_row_position(name, "dev", scans["dev"])},
        }
        print(name, "done")
    C.dump(ROOT / "reports/stage3_diagnostics.json", out)


if __name__ == "__main__":
    main()
