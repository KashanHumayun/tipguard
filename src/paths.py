"""Canonical project paths. Import from here instead of hard-coding locations."""

import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"

# Official Challenge 3.10 package (read-only; never modify).
# $TIPGUARD_OFFICIAL_ROOT may point at a copy of the official package elsewhere (portable bundles ship no organizer code).
OFFICIAL_ROOT = Path(os.environ.get("TIPGUARD_OFFICIAL_ROOT", DATA_RAW / "tip_degradation_dataset"))
OFFICIAL_CODE = OFFICIAL_ROOT / "code"
GATED_TRAIN = OFFICIAL_ROOT / "data" / "gated" / "train"
GATED_VAL = OFFICIAL_ROOT / "data" / "gated" / "val"
LABELS_TRAIN = OFFICIAL_ROOT / "data" / "release" / "train" / "manifest_train.json"
LABELS_VAL = OFFICIAL_ROOT / "data" / "release" / "val" / "manifest_val.json"

DATASET_ZIP_SHA256 = "962f873abf9696b8af63c8aa5ceef7ff21cec3f2430fc8281c564f350a977fd8"


def use_official_code() -> None:
    """Make the official `simulator` and `evaluation` packages importable."""
    path = str(OFFICIAL_CODE)
    if path not in sys.path:
        sys.path.insert(0, path)
