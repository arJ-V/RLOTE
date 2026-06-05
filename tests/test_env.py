"""Invariant tests for ExecutionEnv (the §8 must-haves):
inventory conservation, guaranteed terminal liquidation, and correct cost signs.
"""

from __future__ import annotations

import numpy as np
import pytest

from env.execution_env import ExecutionEnv
from env.impact_model import LinearImpactModel
from env.price_process import ABMPriceProcess
from env.rollout import rollout_schedule


def make_env(**kwargs):
    return ExecutionEnv(
        total_shares=1_000_000.0,
        horizon=50,
        price_process=ABMPriceProcess(s0=100.0, sigma_per_step=0.1),
        impact_model=LinearImpactModel(gamma=2.5e-7, eta=2.5e-6, epsilon=0.01),
        **kwargs,
    )


def test_spaces_shapes():
    env = make_env()
    assert env.observation_space.shape == (6,)
    assert env.action_space.shape == (1,)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_observation_always_in_space_random_policy():
    env = make_env()
    for ep in range(20):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            assert env.observation_space.contains(obs), obs
            obs, r, done, trunc, info = env.step(env.action_space.sample())


def test_inventory_conservation_and_full_liquidation():
    """Whatever the agent does, all shares are sold by the terminal step."""
    env = make_env()
    rng = np.random.default_rng(0)
    for ep in range(30):
        obs, _ = env.reset(seed=ep)
        sold = 0.0
        done = False
        while not done:
            # adversarial: try to procrastinate by trading almost nothing
            obs, r, done, trunc, info = env.step(
                env.fraction_to_action(rng.uniform(0, 0.05))
            )
            sold += info["shares"]
        assert info["inventory_left"] == pytest.approx(0.0, abs=1e-6)
        assert sold == pytest.approx(env.total_shares, rel=1e-9)


def test_zero_trades_until_forced_terminal_liquidation():
    """Selling fraction 0 every step still liquidates fully on the last slice."""
    env = make_env()
    obs, _ = env.reset(seed=1)
    done = False
    shares_each = []
    while not done:
        obs, r, done, trunc, info = env.step(env.fraction_to_action(0.0))
        shares_each.append(info["shares"])
    assert np.allclose(shares_each[:-1], 0.0)
    assert shares_each[-1] == pytest.approx(env.total_shares, rel=1e-9)


def test_cost_sign_positive_under_no_price_noise():
    """With zero volatility, liquidation can only cost money (IS > 0)."""
    env = ExecutionEnv(
        total_shares=1_000_000.0,
        horizon=50,
        price_process=ABMPriceProcess(s0=100.0, sigma_per_step=0.0),
        impact_model=LinearImpactModel(gamma=2.5e-7, eta=2.5e-6, epsilon=0.01),
    )
    twap = np.full(env.horizon, env.total_shares / env.horizon)
    info = rollout_schedule(env, twap, seed=0)
    assert info["implementation_shortfall"] > 0.0
    assert info["is_bps"] > 0.0


def test_reward_sums_to_negative_scaled_objective():
    """Episodic return == -reward_scale * (IS + lambda*Var) for a fixed schedule.

    With risk_aversion=0 this is just -reward_scale * IS; we verify the dense
    rewards telescope to the terminal shortfall.
    """
    env = make_env(risk_aversion=0.0, reward_mode="realized")
    twap = np.full(env.horizon, env.total_shares / env.horizon)
    obs, _ = env.reset(seed=7)
    total_reward = 0.0
    done = False
    k = 0
    while not done:
        remaining = env.inventory
        frac = twap[k] / remaining
        obs, r, done, trunc, info = env.step(env.fraction_to_action(frac))
        total_reward += r
        k += 1
    assert total_reward == pytest.approx(-env.reward_scale * info["implementation_shortfall"], rel=1e-9)


def _episode_return_and_is(env, schedule, seed):
    from env.rollout import rollout_schedule
    obs, _ = env.reset(seed=seed)
    total_r = 0.0
    k = 0
    done = False
    while not done:
        remaining = env.inventory
        frac = schedule[k] / remaining if remaining > 0 else 0.0
        obs, r, done, trunc, info = env.step(env.fraction_to_action(frac))
        total_r += r
        k += 1
    return total_r, info["implementation_shortfall"]


def test_analytic_reward_is_path_independent():
    """For a fixed schedule the analytic reward is deterministic (noise removed)."""
    twap = np.full(50, 1_000_000.0 / 50)
    env = make_env(reward_mode="analytic", risk_aversion=1e-6)
    ret0, _ = _episode_return_and_is(env, twap, seed=0)
    ret1, _ = _episode_return_and_is(env, twap, seed=999)
    assert ret0 == pytest.approx(ret1, rel=1e-9)


def test_analytic_cost_equals_expected_realized_cost():
    """Analytic episodic cost == mean realized IS over many paths (same optimum)."""
    twap = np.full(50, 1_000_000.0 / 50)
    analytic_env = make_env(reward_mode="analytic", risk_aversion=0.0)
    realized_env = make_env(reward_mode="realized", risk_aversion=0.0)

    analytic_cost = -_episode_return_and_is(analytic_env, twap, seed=0)[0] / analytic_env.reward_scale
    realized_is = np.array(
        [_episode_return_and_is(realized_env, twap, seed=s)[1] for s in range(4000)]
    )
    sem = realized_is.std(ddof=1) / np.sqrt(len(realized_is))
    assert abs(analytic_cost - realized_is.mean()) < 5 * sem
