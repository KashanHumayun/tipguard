"""Freeze the retained detectors before calibration: record SHA-256 of every
implementation, configuration and model file they load, and their provisional
thresholds. Writes configs/stage6_frozen.json. Reads no scan.
"""

import json
import sys

import stage6_common as K
from spm import ROOT, features


def main():
    files = sorted({f for d in K.DETECTORS.values() for f in d[3]} | set(K.SHARED))
    frozen = {
        "stage": 6,
        "frozen": "2026-12-14, before any calibration scan was streamed",
        "note": "methodology frozen: no feature, model parameter, fusion weight, smoothing or BO setting may change",
        "feature_config_hash": features.config_hash(),
        "interpreter": sys.executable,
        "detectors": {n: {"label": d[0], "spec": d[1], "role": d[2], "files": d[3]} for n, d in K.DETECTORS.items()},
        "primary": "policy", "fallback": "changeonly",
        "provisional_thresholds": K.provisional_thresholds(),
        "provisional_rule": "official 5 % rule on the 20 fitting-clean OOF peaks (k = 1 of 20); baseline: as used in Stages 2-5",
        "sha256": {f: K.sha256(f) for f in files},
    }
    K.dump(K.FROZEN, frozen)
    print(json.dumps({k: frozen[k] for k in ("feature_config_hash", "provisional_thresholds")}, indent=1))
    print(len(frozen["sha256"]), "files hashed")


if __name__ == "__main__":
    main()
