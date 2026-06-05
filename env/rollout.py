"""Run a fixed shares-schedule (e.g. an Almgren-Chriss trajectory) through the
ExecutionEnv, so baselines and the RL agent are scored by the *exact same*
simulator on the *exact same* price path (given the same seed).

This is the linchpin of fair comparison and of the AC<->sim consistency check.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .execution_env import ExecutionEnv


def rollout_schedule(
    env: ExecutionEnv, shares_schedule: np.ndarray, seed: int | None = None
) -> dict[str, Any]:
    """Execute a deterministic per-slice ``shares_schedule`` in ``env``.

    The schedule is converted on-the-fly to the env's "fraction of remaining"
    action so it shares one code path with the agent. The schedule must sum to
    (approximately) ``total_shares``; any rounding remainder is liquidated by the
    forced terminal trade.

    Returns the terminal ``info`` dict (implementation shortfall, bps, etc.).
    """
    schedule = np.asarray(shares_schedule, dtype=float)
    if len(schedule) != env.horizon:
        raise ValueError(
            f"schedule length {len(schedule)} != horizon {env.horizon}"
        )

    obs, info = env.reset(seed=seed)
    terminated = False
    last_info = info
    while not terminated:
        k = env.t
        remaining = env.inventory
        n_k = schedule[k]
        fraction = 0.0 if remaining <= 1e-12 else np.clip(n_k / remaining, 0.0, 1.0)
        obs, reward, terminated, truncated, last_info = env.step(
            env.fraction_to_action(fraction)
        )
    return last_info


def rollout_policy(env: ExecutionEnv, policy, seed: int | None = None) -> dict[str, Any]:
    """Execute a trained policy (anything with ``.predict(obs)``) through ``env``."""
    obs, info = env.reset(seed=seed)
    terminated = False
    last_info = info
    while not terminated:
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, last_info = env.step(action)
    return last_info
