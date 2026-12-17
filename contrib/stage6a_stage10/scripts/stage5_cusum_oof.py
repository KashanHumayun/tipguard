"""Out-of-fold statistical reference: the Stage 2 CUSUM detector with its null
statistics, channel norms and class templates refitted inside each grouped fold.

The Stage 2 fitting functions are imported unchanged. A refit on all 100 fitting
scans must reproduce configs/detector_cusum.json exactly. Nothing earlier is
overwritten. Writes models/stage5_cusum_fold{k}.json, runs/stage5/cusum/oof/ and
reports/stage5_cusum_oof.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

import stage5_common as C
from spm import ROOT, detector as D, features, stage2
import stage2_fit as F
from evaluation.metrics import calibrate_threshold


def refit(scans, values):
    params = {**D.COMMON, **D.CONFIGS["cusum"], "name": "cusum",
              "feature_config_hash": features.config_hash(),
              "channels": [dict(zip(("name", "source", "family", "rise_only"), c)) for c in D.CHANNELS],
              "pitch": F.null_statistics(scans, values)}
    for key, norm in F.channel_norms(params, scans, values).items():
        params["pitch"][key]["norm"] = norm
    for key, templates in F.class_templates(params, scans, values).items():
        params["pitch"][key]["templates"] = templates
    return params


def job(args):
    k, train_ids, test_ids = args
    scans = {s["id"]: s for s in C.fit_scans()}
    train = [scans[i] for i in train_ids]
    values = {s["id"]: F.channel_matrix(s["id"]) for s in train}
    params = refit(train, values)
    params["fold"] = k
    preds = {i: D.run_cached(params, scans[i]["pitch"], *stage2.cached(i)) for i in test_ids}
    return params, preds


def main():
    scans = C.fit_scans()
    fold_of = C.fold_of()
    ids = [s["id"] for s in scans]
    jobs = [(None, ids, [])] + [(k, [i for i in ids if fold_of[i] != k], [i for i in ids if fold_of[i] == k])
                                 for k in range(C.N_FOLDS)]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(job, jobs))

    full = results[0][0]
    stored = json.loads((ROOT / "configs/detector_cusum.json").read_text())
    same = all(json.dumps(full["pitch"][k], sort_keys=True) == json.dumps(stored["pitch"][k], sort_keys=True)
               for k in stored["pitch"])
    assert same, "refit on all fitting scans does not reproduce the Stage 2 statistics"

    oof = {}
    for k, (params, preds) in enumerate(results[1:]):
        C.dump(ROOT / f"models/stage5_cusum_fold{k}.json", params)
        for i, (p, q) in preds.items():
            C.save(C.RUNS / "cusum" / "oof", i, p, q)
            oof[i] = p
    clean = [s["id"] for s in scans if not s["class"]]
    peaks = sorted((float(oof[i].max()) for i in clean), reverse=True)
    tau_oof = calibrate_threshold([oof[i].max() for i in clean], 0.05)
    report = {"refit_reproduces_stage2": same, "tau_in_sample_stage2": stored["tau"],
              "tau_oof": tau_oof, "oof_clean_peaks_sorted": peaks}
    C.dump(ROOT / "reports/stage5_cusum_oof.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
