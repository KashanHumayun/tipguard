"""Train the frozen candidates of configs/stage3_candidates.json on fitting scans.

Writes models/stage3_*.npz, runs/stage3/<name>/{fit,oof}/, configs/stage3_<name>.json
and reports/stage3_training.json. No development, calibration or validation scan
is read.

tau      required provisional rule: official calibration on the 20 fit-clean
         scans, predicted by the model that was trained on them (optimistic).
tau_oof  supplementary: the same rule on out-of-fold predictions of those scans.
"""

import json
import time

import numpy as np

import stage3_common as C
from spm import ROOT, features, supervised as S
from evaluation import metrics


def save_predictions(folder, raw, persistence):
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for scan_id, r in raw.items():
        p, probs = S.outputs_from_raw(r, persistence)
        np.savez_compressed(folder / f"{scan_id}.npz", p_deg=p, class_probs=probs)
        out[scan_id] = p
    return out


def main():
    spec = json.loads((ROOT / "configs/stage3_candidates.json").read_text())
    scans = C.fit_scans()
    clean = [s["id"] for s in scans if s["class"] == 0]
    C.MODELS.mkdir(exist_ok=True)
    trained, report = {}, {}
    for name, candidate in spec["candidates"].items():
        params, persistence = candidate["params"], candidate["persistence_rows"]
        key = json.dumps(params, sort_keys=True)
        if key not in trained:
            started = time.perf_counter()
            trained[key] = C.cross_validate(params, scans)
            trained[key]["seconds"] = time.perf_counter() - started
            trained[key]["model_name"] = name
        result = trained[key]
        model_name = result["model_name"]
        if model_name == name:
            np.savez_compressed(C.MODELS / f"stage3_{name}.npz", **result["arrays"])
            for k, arrays in enumerate(result["fold_arrays"]):
                np.savez_compressed(C.MODELS / f"stage3_{name}_fold{k}.npz", **arrays)
        in_sample = save_predictions(C.RUNS / name / "fit", result["in_sample"], persistence)
        oof = save_predictions(C.RUNS / name / "oof", result["oof"], persistence)
        tau, tau_oof = (metrics.calibrate_threshold([p[s].max() for s in clean], 0.05)
                        for p in (in_sample, oof))
        config = {"name": name, "description": candidate["description"],
                  "model_file": f"models/stage3_{model_name}.npz",
                  "persistence_rows": persistence, "params": params,
                  "seed": S.SEED, "warmup_rows": S.WARMUP_ROWS, "pitches_nm": [1.0, 5.0],
                  "n_features": len(features.FEATURE_NAMES),
                  "feature_config_hash": features.config_hash(),
                  "tau": tau, "tau_oof": tau_oof,
                  "tau_source": "official rule, 20 fit-clean scans, in-sample (provisional)"}
        C.dump(ROOT / f"configs/stage3_{name}.json", config)
        losses = lambda staged: C.weighted_log_loss(scans, {k: v[-1] for k, v in staged.items()})
        report[name] = {
            "tau": tau, "tau_oof": tau_oof, "fold_of": result["fold_of"],
            "numpy_vs_sklearn_max_abs_difference": result["numpy_vs_sklearn"],
            "cross_validation_seconds_4_workers": result["seconds"],
            "weighted_log_loss_in_sample": losses(result["in_staged"]),
            "weighted_log_loss_out_of_fold": losses(result["oof_staged"]),
        }
        print(name, {k: v for k, v in report[name].items() if k != "fold_of"})

    # one single-core training of each distinct model, for the runtime table
    x, y, w = C.training_arrays(scans)
    for name, result in ((r["model_name"], r) for r in trained.values()):
        started = time.perf_counter()
        model = S.fit_model(x, y, w, spec["candidates"][name]["params"])
        report[name]["training_seconds_one_core"] = time.perf_counter() - started
        again = S.export_model(model)
        report[name]["retraining_reproduces_saved_trees"] = bool(
            all(np.array_equal(again[k], result["arrays"][k]) for k in again))
    report["training_rows"] = int(len(y))
    report["weight_share_by_class"] = [float(w[y == c].sum() / w.sum()) for c in range(5)]
    report["rows_by_class"] = np.bincount(y).tolist()
    C.dump(ROOT / "reports/stage3_training.json", report)
    print({k: report[k] for k in ("training_rows", "weight_share_by_class", "rows_by_class")})


if __name__ == "__main__":
    main()
