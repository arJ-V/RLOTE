"""The AC <-> simulator consistency gate, as fast regression tests.

The full Monte-Carlo sweep lives in ``eval/consistency_check.py``; here we run a
lighter version so it fits in CI while still guarding the conventions.
"""

from __future__ import annotations

import numpy as np
import pytest

from baselines.almgren_chriss import ac_trajectory_bps
from baselines.twap_vwap import twap_schedule
from env.execution_env import ExecutionEnv
from env.impact_model import LinearImpactModel
from env.price_process import ABMPriceProcess
from env.rollout import rollout_schedule

IMPACT = LinearImpactModel(gamma=2.5e-7, eta=2.5e-6, epsilon=0.01)
X, N, SIGMA, S0 = 1_000_000.0, 50, 0.1, 100.0


@pytest.mark.parametrize("lam", [0.0, 1e-7, 1e-6, 1e-5])
def test_zero_vol_rollout_equals_analytic_expected_cost(lam):
    """Deterministic (zero-vol) sim must reproduce analytic E[IS] to ~machine eps."""
    ac = ac_trajectory_bps(X, N, lam, IMPACT, SIGMA, S0)
    env = ExecutionEnv(
        total_shares=X, horizon=N,
        price_process=ABMPriceProcess(s0=S0, sigma_per_step=0.0),
        impact_model=IMPACT,
    )
    info = rollout_schedule(env, ac.schedule, seed=0)
    assert info["implementation_shortfall"] == pytest.approx(ac.expected_cost, rel=1e-7)


def test_twap_zero_vol_matches_analytic():
    ac = ac_trajectory_bps(X, N, 0.0, IMPACT, SIGMA, S0)
    env = ExecutionEnv(
        total_shares=X, horizon=N,
        price_process=ABMPriceProcess(s0=S0, sigma_per_step=0.0),
        impact_model=IMPACT,
    )
    info = rollout_schedule(env, twap_schedule(X, N), seed=0)
    assert info["implementation_shortfall"] == pytest.approx(ac.expected_cost, rel=1e-9)


@pytest.mark.parametrize("lam", [0.0, 1e-6])
def test_mc_mean_and_std_match_analytic(lam):
    """Over many seeds, sim mean ~ E[IS] and sim std ~ sqrt(Var)."""
    ac = ac_trajectory_bps(X, N, lam, IMPACT, SIGMA, S0)
    env = ExecutionEnv(
        total_shares=X, horizon=N,
        price_process=ABMPriceProcess(s0=S0, sigma_per_step=SIGMA),
        impact_model=IMPACT,
    )
    n_paths = 4000
    sims = np.array(
        [rollout_schedule(env, ac.schedule, seed=s)["implementation_shortfall"]
         for s in range(n_paths)]
    )
    mean_se = sims.std(ddof=1) / np.sqrt(n_paths)
    z = (sims.mean() - ac.expected_cost) / mean_se
    assert abs(z) < 5.0
    assert abs(sims.std(ddof=1) - np.sqrt(ac.variance)) / np.sqrt(ac.variance) < 0.05
