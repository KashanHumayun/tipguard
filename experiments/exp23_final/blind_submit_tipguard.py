"""Blind-test helper: the official blind_submit.py with the full frozen TipGuard detector.

  PYTHONPATH=. .venv/bin/python experiments/exp23_final/blind_submit_tipguard.py --tau TAU \
      --manifest data/blind_test/manifest.json --scans data/blind_test --out predictions.csv

TAU must be the threshold agreed after the validation evaluation (exp23 val_once.py, results/metrics/exp23_val_once.json);
it is required here (the official default 0.5 is not calibrated). All other flags are forwarded to the official
code/evaluation/blind_submit.py unchanged. Only causal row streaming is used there; class probabilities are read at the
last line. Not run on any test data in this repository.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import paths  # noqa: E402

paths.use_official_code()
from evaluation import blind_submit  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--tau" not in argv:
        sys.exit("--tau is required (use the validation-calibrated threshold)")
    if "--detector" not in argv:
        argv += ["--detector", "src.models.tipguard:make_detector"]
    blind_submit.main(argv)


if __name__ == "__main__":
    main()
