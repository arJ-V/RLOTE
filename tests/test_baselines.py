"""Tests for Almgren-Chriss and TWAP/VWAP baselines."""

from __future__ import annotations

import numpy as np
import pytest

from baselines.almgren_chriss import ac_trajectory, ac_trajectory_bps
from baselines.twap_vwap import twap_schedule, u_shaped_profile, vwap_schedule
from env.impact_model import LinearImpactModel

IMPACT = LinearImpactModel(gamma=2.5e-7, eta=2.5e-6, epsilon=0.01)
X, N, SIGMA, S0 = 1_000_000.0, 50, 0.1, 100.0


def test_twap_sums_to_total_and_is_uniform():
    sched = twap_schedule(X, N)
    assert sched.sum() == pytest.approx(X)
    assert np.allclose(sched, X / N)


def test_vwap_flat_profile_equals_twap():
    assert np.allclose(vwap_schedule(X, N), twap_schedule(X, N))


def test_vwap_u_shape_front_and_back_loaded():
    sched = vwap_schedule(X, N, u_shaped_profile(N))
    assert sched.sum() == pytest.approx(X)
    assert sched[0] > sched[N // 2]
    assert sched[-1] > sched[N // 2]


def test_ac_lambda_zero_is_twap():
    """The λ→0 limit must reproduce the linear TWAP schedule exactly."""
    res = ac_trajectory(X, N, risk_aversion=0.0, impact=IMPACT, sigma=SIGMA)
    assert res.kappa == 0.0
    assert np.allclose(res.schedule, twap_schedule(X, N))
    assert res.remaining[0] == pytest.approx(X)
    assert res.remaining[-1] == pytest.approx(0.0)


def test_ac_schedule_conserves_inventory():
    for lam in [0.0, 1e-7, 1e-6, 1e-5]:
        res = ac_trajectory(X, N, lam, IMPACT, SIGMA)
        assert res.schedule.sum() == pytest.approx(X, rel=1e-9)
        assert np.all(res.schedule >= -1e-6)
        # shares remaining monotonically non-increasing
        assert np.all(np.diff(res.remaining) <= 1e-6)


def test_ac_more_risk_averse_front_loads_and_costs_more():
    low = ac_trajectory_bps(X, N, 1e-8, IMPACT, SIGMA, S0)
    high = ac_trajectory_bps(X, N, 1e-5, IMPACT, SIGMA, S0)
    # higher lambda => faster decay => more front-loaded
    assert high.kappa > low.kappa
    assert high.schedule[0] > low.schedule[0]
    # higher lambda trades lower variance for higher expected cost
    assert high.variance < low.variance
    assert high.expected_cost > low.expected_cost


def test_ac_bps_fields_filled():
    res = ac_trajectory_bps(X, N, 1e-6, IMPACT, SIGMA, S0)
    assert np.isfinite(res.expected_cost_bps)
    assert np.isfinite(res.std_bps)
    assert res.expected_cost_bps > 0.0
