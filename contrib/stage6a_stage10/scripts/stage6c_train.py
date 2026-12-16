"""Train the augmented change-only GBDT (ml-env: scikit-learn): full model (100 fitting
scans + 48 matched pairs) and the five grouped fold models (other four folds + all pairs).
Stage 5 change-only configuration unchanged (88 features, hyperparameters, seed).

Writes models/stage6c_changeonly_aug{,_fold0-4}.npz, runs/stage6c/changeonly_aug/{fit,oof,dev}/
and reports/stage6c_training.json. No calibration or validation scan is read.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

import stage5_common as C
import stage6c_common as P
from spm import ROOT, changeonly as A, stage2, supervised as S

PARAMS = json.loads((ROOT / "configs/stage5_changeonly.json").read_text())["params"]


def train(job):
    name, train_ids, apply = job
    table = {s["id"]: s for s in C.fit_scans()}
    train_scans = [table[i] for i in train_ids]
    pairs = P.load_pairs()
    x, y, w, origin = P.augmented_arrays(train_scans, pairs)
    cols = P.columns()
    model = S.fit_model(x[:, cols], y, w, PARAMS)
    arrays = A.to_full_indices(S.export_model(model), cols)
    trees = S.TreeModel(arrays)
    raw = {sid: S.raw_probabilities(trees, stage2.cached(sid)[1]) for sid in apply}
    first = apply[0]
    check = float(np.abs(model.predict_proba(stage2.cached(first)[1][S.WARMUP_ROWS:][:, cols]) - raw[first]).max())
    weights = {str(c): {"original": float(w[(y == c) & (origin == 0)].sum()), "synthetic": float(w[(y == c) & (origin == 1)].sum()),
                        "rows_original": int(np.sum((y == c) & (origin == 0))), "rows_synthetic": int(np.sum((y == c) & (origin == 1)))}
               for c in range(S.N_CLASSES)}
    return name, arrays, raw, check, weights, sorted(train_ids)


def main():
    scans = C.fit_scans()
    fold_of = C.fold_of()
    ids = [s["id"] for s in scans]
    dev = stage2.split_ids("dev")
    jobs = [("full", ids, ids + dev)] + [(f"fold{k}", [i for i in ids if fold_of[i] != k], [i for i in ids if fold_of[i] == k])
                                         for k in range(C.N_FOLDS)]
    started = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(train, jobs))
    seconds = time.perf_counter() - started
    report = {"params": PARAMS, "n_features_used": int(P.columns().size), "seconds_4_workers": seconds, "jobs": {}}
    oof = {}
    for name, arrays, raw, check, weights, train_ids in results:
        suffix = "" if name == "full" else f"_{name}"
        np.savez_compressed(ROOT / f"models/stage6c_changeonly_aug{suffix}.npz", **arrays)
        report["jobs"][name] = {"numpy_vs_sklearn": check, "weights": weights, "n_train_scans": len(train_ids),
                                "train_ids": train_ids, "applied_to": sorted(raw)}
        for sid, r in raw.items():
            p, probs = S.outputs_from_raw(r, 1)
            if name == "full":
                C.save(P.RUNS / "changeonly_aug" / ("dev" if sid in dev else "fit"), sid, p, probs)
            else:
                assert sid not in train_ids
                C.save(P.RUNS / "changeonly_aug" / "oof", sid, p, probs)
                oof[sid] = p
    assert sorted(oof) == sorted(ids)
    C.dump(ROOT / "reports/stage6c_training.json", report)
    for name, j in report["jobs"].items():
        shares = {c: round(v["synthetic"] / (v["original"] + v["synthetic"]), 6) for c, v in j["weights"].items()}
        print(name, "check", j["numpy_vs_sklearn"], "synthetic weight share", shares)
    print(f"{seconds:.0f} s")


if __name__ == "__main__":
    main()
