"""exp08 regression test: the shared CV harness must equal an independent re-implementation."""
import json
import subprocess
import sys

import pytest

from src import paths

pytestmark = pytest.mark.skipif(not (paths.RESULTS / "metrics/leaderboard/official_baseline.json").exists(),
                                reason="leaderboard not built")


def test_independent_recompute_matches_leaderboard():
    subprocess.run([sys.executable, "-I", str(paths.PROJECT_ROOT / "experiments/exp08_audit/recompute.py")],
                   check=True, capture_output=True)
    rep = json.loads((paths.RESULTS / "metrics/exp08_recompute.json").read_text())
    assert rep["official_baseline"]["match"] and rep["exp02_ghost_corr_pos"]["match"]
    assert rep["folds_stratified"]
