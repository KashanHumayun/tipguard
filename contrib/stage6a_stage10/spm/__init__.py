"""Project code for Challenge 3.10. The official package under upstream/ is read only."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream"

if str(UPSTREAM / "code") not in sys.path:
    sys.path.append(str(UPSTREAM / "code"))
