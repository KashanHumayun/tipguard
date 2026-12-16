"""Freeze the Stage 6C candidate from training evidence only (OOF fitting scans):
the augmented change-only centre and the fused thresholds tau_0 / tau_1. Writes
configs/stage6c_changeonly_aug.json, configs/stage6c_policy.json, configs/stage6c_frozen.json.
No dev scan, simulation bank or calibration scan is read.
"""

import copy
import hashlib
import json

import numpy as np

import stage5_common as C
import stage5b_common as B
import stage6b_common as K
import stage6c_common as P
from evaluation import metrics
from spm import ROOT, features, fusion as F


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    scans = C.fit_scans()
    clean = [s for s in scans if not s["class"]]
    aug = C.load(P.RUNS / "changeonly_aug" / "oof", clean)
    center_c = metrics.calibrate_threshold([float(p.max()) for p, _ in aug], 0.05)
    centers = dict(B.centers(), changeonly=center_c)
    g = K.load_g("oof", scans)
    out = {"label": "Stage 6C candidate frozen from OOF fitting-scan evidence only, before dev or any simulation bank was scored",
           "centers": {"stage6a": B.centers(), "stage6c": centers}}
    for name, augmented, cen in (("stage6a", False, B.centers()), ("stage6c", True, centers)):
        bank = P.CenterBank(scans, P.fit_dev_bases("oof", scans, augmented), cen)
        pol = P.policy(cen)
        preds = K.extend(bank.outputs(pol), g)
        ref = K.extend([(p, q[-1]) for p, q in bank.reference(pol)], g)
        assert all(np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1], atol=1e-15) for a, b in zip(preds, ref))
        tau = {f"tau_{k}": K.threshold(scans, preds, k) for k in (0, 1)}
        peaks = [float(p.max()) for s, (p, _) in zip(scans, preds) if not s["class"]]
        assert tau["tau_1"] == metrics.calibrate_threshold(peaks, 0.05)
        out[name] = tau | {"oof_clean_peaks_sorted": sorted(peaks, reverse=True)}
    s5 = json.loads((ROOT / "configs/stage5b_policy.json").read_text())
    assert out["stage6a"]["tau_1"] == s5["tau"]  # Stage 6A reproduced

    co = json.loads((ROOT / "configs/stage5_changeonly.json").read_text())
    co.update({"name": "changeonly_aug", "description": "Stage 6C: change-only GBDT retrained with 48 matched counterfactual pairs (25 % of each class's weight)",
               "model_file": "models/stage6c_changeonly_aug.npz", "tau": center_c, "tau_in_sample": None,
               "tau_source": "official rule on OOF peaks of the 20 fitting-clean scans (augmented fold models)",
               "augmentation": "configs/stage6c_spec.json", "feature_config_hash": features.config_hash()})
    C.dump(P.CO_CONFIG, co)
    cfg = copy.deepcopy(s5)
    cfg["base_detectors"]["changeonly"]["model_file"] = "models/stage6c_changeonly_aug.npz"
    cfg.update({"name": "stage6c_policy", "description": "Stage 6A fusion (weights, half-life unchanged) with the augmented change-only GBDT; use with the Stage 6A geometric alarm",
                "frozen": out["label"], "centers": centers, "tau": out["stage6c"]["tau_1"],
                "tau_source": "official 5 % rule on the OOF fused peaks (+ geometric alarm) of the 20 fitting-clean scans",
                "bo_evaluation_index": None, "adopted_by_rule": None})
    F.check_policy(cfg)
    C.dump(P.POLICY, cfg)
    out["files"] = {str(p.relative_to(ROOT)): sha(p) for p in
                    [P.POLICY, P.CO_CONFIG, P.MODEL] + [ROOT / f"models/stage6c_changeonly_aug_fold{k}.npz" for k in range(5)]}
    C.dump(P.FROZEN, out)
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
