"""Unit tests for the R13 survival objective (A9): exactness vs the official scorer and numerical stability."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "exp22_research"))
import r13_survival as R  # noqa: E402
from evaluation import metrics  # noqa: E402  (path set by r13_survival via paths.use_official_code)

N, REF = R.N, R.REF_END


def analytic_EL(z, t):
    log_h, logS, _ = R.log_surv_parts(torch.as_tensor(z, dtype=torch.float64)[None])
    y = np.arange(N)
    return float((N - t) - np.sum(np.where(y >= t, N - y, 0) * np.exp((log_h + logS)[0].numpy())))


@pytest.mark.parametrize("t", [103, 104, 300, 700, 1000, 1023])
def test_deterministic_limit_equals_official_latency(t):
    """Hazards of 0/1 (|z| = 60) reproduce metrics.latency exactly for alarms before, at and after onset, and none."""
    for alarm in [-1, 103, t - 1, t, t + 5, 1023]:
        if alarm != -1 and (alarm < REF or alarm >= N):
            continue
        z = np.full(N, -60.0)
        if alarm >= 0:
            z[alarm] = 60.0
        official = metrics.latency(alarm, t, N)[0]
        assert analytic_EL(z, t) == pytest.approx(official, abs=1e-6)


@pytest.mark.parametrize("seed,t", [(0, 150), (1, 400), (2, 900), (3, 104)])
def test_expected_penalty_matches_monte_carlo_of_official_scorer(seed, t):
    rng = np.random.default_rng(seed)
    z = rng.normal(-5.5, 1.5, N)
    h = 1 / (1 + np.exp(-z)); h[:REF] = 0
    M = 40000
    al = rng.random((M, N)) < h
    first = np.where(al.any(1), al.argmax(1), -1)
    lat = np.array([metrics.latency(int(f), t, N)[0] for f in first], float)
    se = lat.std() / np.sqrt(M)
    assert abs(analytic_EL(z, t) - lat.mean()) < 4 * se + 1e-9


def test_scan_level_false_alarm_matches_monte_carlo():
    """P_FA is the probability that a CLEAN SCAN alarms at least once (scan level), not a per-line rate."""
    rng = np.random.default_rng(7)
    z = rng.normal(-8, 1.0, N)
    _, pfa = R.aligned_loss(torch.as_tensor(z)[None], torch.tensor([-1]), 1.0)
    h = 1 / (1 + np.exp(-z)); h[:REF] = 0
    exact = 1 - np.prod(1 - h)
    al = rng.random((60000, N)) < h
    assert pfa == pytest.approx(exact, rel=1e-9)
    assert abs(al.any(1).mean() - exact) < 4 * np.sqrt(exact * (1 - exact) / 60000)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_numerical_stability_over_1024_lines(dtype):
    for z0 in (-80.0, -30.0, 0.0, 30.0, 80.0):
        z = torch.full((3, N), z0, dtype=dtype, requires_grad=True)
        loss, pfa = R.aligned_loss(z, torch.tensor([200, 900, -1]), 1.0)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
        _, logS, incl = R.log_surv_parts(z.detach())
        S = torch.exp(incl)
        assert (S >= 0).all() and (S <= 1 + 1e-6).all()
        assert (torch.diff(incl, dim=1) <= 1e-6).all()          # survival never increases
        assert 0.0 <= pfa <= 1.0 + 1e-6


def test_deployed_statistic_is_monotone_first_passage():
    """p_y = 1 - S_{y+1} is non-decreasing, so the official first-threshold-crossing rule is well defined."""
    rng = np.random.default_rng(3)

    class Fixed(torch.nn.Module):
        def __init__(self, z): super().__init__(); self.z = torch.as_tensor(z)
        def forward(self, x): return self.z
    z = rng.normal(-6, 2, (5, N))
    P = R.deploy("aligned", [Fixed(z)], np.zeros((5, N, 1), np.float32), prior=0.2)
    assert (np.diff(P, axis=1) >= -1e-12).all() and (P[:, :REF] == 0).all()
