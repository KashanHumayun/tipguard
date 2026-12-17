"""Fit candidate B (local multiscale detector) on the fitting scans: full model
and the five grouped folds, each fold's statistics from its training scans only.

Writes models/stage5_local{,_fold0-4}.json, runs/stage5/local/{fit,oof}/,
configs/stage5_local.json and reports/stage5_local_fit.json. No development,
calibration or validation scan is read.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage5_common as C
from spm import ROOT, local as L, local_fit as F, stage2
from evaluation import metrics

NAME = "local"


def contrasts(scan_id):
    return scan_id, F.raw_contrasts(stage2.cached(scan_id)[0])


def predict(job):
    params, scan = job
    return scan["id"], L.run_cached(params, scan["pitch"], stage2.cached(scan["id"])[0])


def main():
    scans = C.fit_scans()
    fold_of = C.fold_of()
    started = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        raw = dict(pool.map(contrasts, [s["id"] for s in scans]))
    contrast_seconds = time.perf_counter() - started
    started = time.perf_counter()
    full = F.fit(scans, raw)
    fit_seconds = time.perf_counter() - started
    folds = []
    for k in range(C.N_FOLDS):
        params = F.fit([s for s in scans if fold_of[s["id"]] != k], raw)
        params["fold"] = k
        assert not set(params["fit_scans"]) & {i for i, f in fold_of.items() if f == k}
        folds.append(params)
        C.dump(ROOT / f"models/stage5_{NAME}_fold{k}.json", params)
    C.dump(ROOT / f"models/stage5_{NAME}.json", full)

    with ProcessPoolExecutor(4) as pool:
        in_sample = dict(pool.map(predict, [(full, s) for s in scans]))
        oof = dict(pool.map(predict, [(folds[fold_of[s["id"]]], s) for s in scans]))
    for folder, preds in (("fit", in_sample), ("oof", oof)):
        for i, (p, q) in preds.items():
            C.save(C.RUNS / NAME / folder, i, p, q)
    clean = [s["id"] for s in scans if not s["class"]]
    tau, tau_oof = (metrics.calibrate_threshold([p[i][0].max() for i in clean], 0.05) for p in (in_sample, oof))
    config = {**full, "tau": tau_oof, "tau_in_sample": tau,
              "tau_source": "official rule on OOF peaks of the 20 fitting-clean scans (provisional)"}
    C.dump(ROOT / f"configs/stage5_{NAME}.json", config)
    report = {"tau_in_sample": tau, "tau_oof": tau_oof,
              "oof_clean_peaks_sorted": sorted((float(oof[i][0].max()) for i in clean), reverse=True),
              "contrast_seconds_4_workers": contrast_seconds, "fit_seconds_one_core": fit_seconds,
              "pitch": {k: {"scale": v["scale"], "norm": v["norm"]} for k, v in full["pitch"].items()},
              "fold_norms": [{k: v["norm"] for k, v in f["pitch"].items()} for f in folds]}
    C.dump(ROOT / f"reports/stage5_{NAME}_fit.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
