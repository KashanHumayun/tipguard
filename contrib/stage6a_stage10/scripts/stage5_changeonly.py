"""Train candidate A (change-only GBDT) on the fitting scans: full model and the
five grouped folds. Run in ml-env (scikit-learn). Identical to Stage 3 GBDT A
except for the feature columns.

Writes models/stage5_changeonly{,_fold0-4}.npz, runs/stage5/changeonly/{fit,oof}/,
configs/stage5_changeonly.json and reports/stage5_changeonly_training.json.
No development, calibration or validation scan is read.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage5_common as C
import stage3_common as T
from spm import ROOT, changeonly as A, features, stage2, supervised as S
from evaluation import metrics

NAME = "changeonly"


def train(job):
    train_ids, apply_ids = job
    table = {s["id"]: s for s in C.fit_scans()}
    train, apply = [table[i] for i in train_ids], [table[i] for i in apply_ids]
    columns = A.retained_columns()
    x, y, w = T.training_arrays(train)
    model = S.fit_model(x[:, columns], y, w, C.SPEC["candidates"][NAME]["params"])
    arrays = A.to_full_indices(S.export_model(model), columns)
    trees = S.TreeModel(arrays)
    raw, losses, check = {}, {}, 0.0
    for s in apply:
        matrix = stage2.cached(s["id"])[1]
        raw[s["id"]] = S.raw_probabilities(trees, matrix)
        sub = matrix[S.WARMUP_ROWS:][:, columns]
        labels = S.row_labels(s["class"], s["onset"])[S.WARMUP_ROWS:]
        losses[s["id"]] = [-np.log(np.clip(p[np.arange(labels.size), labels], 1e-15, None))
                           for i, p in enumerate(model.staged_predict_proba(sub)) if (i + 1) % 10 == 0]
        check = max(check, float(np.abs(model.predict_proba(sub) - raw[s["id"]]).max()))
    return arrays, raw, losses, check


def save_predictions(folder, raw):
    out = {}
    for scan_id, r in raw.items():
        p, probs = S.outputs_from_raw(r, 1)
        C.save(folder, scan_id, p, probs)
        out[scan_id] = p
    return out


def main():
    spec = C.SPEC["candidates"][NAME]
    assert spec["params"] == T.STANDARD, "candidate A must use the GBDT A configuration"
    stage3 = json.loads((ROOT / "configs/stage3_candidates.json").read_text())["candidates"]["standard"]
    assert spec["params"] == stage3["params"] and spec["persistence_rows"] == stage3["persistence_rows"]
    scans = C.fit_scans()
    fold_of = C.fold_of()
    assert fold_of == T.folds(scans), "folds differ from Stage 3"
    ids = [s["id"] for s in scans]
    jobs = [(ids, ids)] + [([i for i in ids if fold_of[i] != k], [i for i in ids if fold_of[i] == k])
                           for k in range(C.N_FOLDS)]
    started = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(train, jobs))
    seconds = time.perf_counter() - started

    np.savez_compressed(ROOT / f"models/stage5_{NAME}.npz", **results[0][0])
    oof_raw, oof_loss = {}, {}
    for k, (arrays, raw, losses, _) in enumerate(results[1:]):
        np.savez_compressed(ROOT / f"models/stage5_{NAME}_fold{k}.npz", **arrays)
        oof_raw.update(raw)
        oof_loss.update(losses)
    in_sample = save_predictions(C.RUNS / NAME / "fit", results[0][1])
    oof = save_predictions(C.RUNS / NAME / "oof", oof_raw)
    clean = [s["id"] for s in scans if not s["class"]]
    tau, tau_oof = (metrics.calibrate_threshold([p[i].max() for i in clean], 0.05) for p in (in_sample, oof))

    columns = A.retained_columns()
    config = {"name": NAME, "description": spec["description"], "model_file": f"models/stage5_{NAME}.npz",
              "persistence_rows": 1, "params": spec["params"], "seed": S.SEED,
              "warmup_rows": S.WARMUP_ROWS, "pitches_nm": [1.0, 5.0],
              "n_features": len(features.FEATURE_NAMES), "retained_features": [features.FEATURE_NAMES[i] for i in columns],
              "removed_features": A.removed_names(), "feature_config_hash": features.config_hash(),
              "tau": tau_oof, "tau_in_sample": tau,
              "tau_source": "official rule on OOF peaks of the 20 fitting-clean scans (provisional)"}
    C.dump(ROOT / f"configs/stage5_{NAME}.json", config)

    used = set()
    for arrays, *_ in results:
        used |= set(arrays["feature"][~arrays["leaf"]].tolist())
    gain = np.zeros(len(features.FEATURE_NAMES))
    split = ~results[0][0]["leaf"]
    np.add.at(gain, results[0][0]["feature"][split], results[0][0]["gain"][split])
    loss = lambda staged: T.weighted_log_loss(scans, {i: v[-1] for i, v in staged.items()})
    staged_curve = lambda staged: [T.weighted_log_loss(scans, {i: v[m] for i, v in staged.items()})
                                   for m in range(len(next(iter(staged.values()))))]
    report = {"n_retained": int(columns.size), "n_removed": len(A.removed_names()),
              "removed": A.removed_names(),
              "split_features_all_retained": bool(used <= set(columns.tolist())),
              "fold_of_equals_stage3": True, "tau_in_sample": tau, "tau_oof": tau_oof,
              "oof_clean_peaks_sorted": sorted((float(oof[i].max()) for i in clean), reverse=True),
              "numpy_vs_sklearn_max_abs_difference": max(r[3] for r in results),
              "cross_validation_seconds_4_workers": seconds,
              "weighted_log_loss_in_sample": loss(results[0][2]),
              "weighted_log_loss_out_of_fold": loss(oof_loss),
              "weighted_log_loss_by_10_iterations": {"in_sample": staged_curve(results[0][2]),
                                                     "out_of_fold": staged_curve(oof_loss)},
              "gain_share_full_model": {features.FEATURE_NAMES[i]: float(gain[i] / gain.sum())
                                        for i in np.argsort(gain)[::-1][:20]}}
    C.dump(ROOT / f"reports/stage5_{NAME}_training.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("gain_share_full_model",)}, indent=1))


if __name__ == "__main__":
    main()
