"""Strict out-of-sample (walk-forward) evaluation harness.

The agent is scored on held-out seeds it never trained on. For every held-out
seed we run the agent AND the baselines (AC at the same lambda, TWAP) through the
SAME env on the SAME price path, so comparisons are exactly paired.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agents.common import build_impact, make_execution_env
from baselines.almgren_chriss import ac_trajectory_bps
from baselines.twap_vwap import twap_schedule
from env.execution_env import ExecutionEnv
from env.rollout import rollout_schedule


@dataclass
class OOSResult:
    seeds: np.ndarray
    agent_bps: np.ndarray
    ac_bps: np.ndarray
    twap_bps: np.ndarray
    agent_remaining: np.ndarray   # (n_episodes, horizon+1) inventory path, shares
    ac_remaining: np.ndarray      # (horizon+1,) analytic AC inventory path
    risk_aversion: float
    meta: dict[str, Any] = field(default_factory=dict)


def _rollout_agent_record(env: ExecutionEnv, model, seed: int) -> tuple[float, np.ndarray]:
    """Run the agent for one episode, recording shares-remaining at each step."""
    obs, info = env.reset(seed=seed)
    remaining = [env.inventory]
    terminated = False
    last_info = info
    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, last_info = env.step(action)
        remaining.append(env.inventory)
    # pad/truncate to horizon+1 (episodes that liquidate early end short)
    rem = np.array(remaining, dtype=float)
    full = np.zeros(env.horizon + 1)
    full[: len(rem)] = rem
    return last_info["is_bps"], full


def evaluate_oos(
    model,
    cfg: dict[str, Any],
    risk_aversion: float,
    n_episodes: int | None = None,
    seed_offset: int | None = None,
    price_process_override: dict[str, Any] | None = None,
) -> OOSResult:
    """Evaluate ``model`` vs AC and TWAP over held-out seeds.

    ``price_process_override`` lets you evaluate in a different regime than
    training (e.g. out-of-distribution volatility) for robustness checks.
    """
    ev = cfg["eval"]
    env_cfg = cfg["env"]
    n_episodes = int(n_episodes or ev["n_episodes"])
    seed_offset = int(seed_offset if seed_offset is not None else ev["eval_seed_offset"])

    X = float(env_cfg["total_shares"])
    N = int(env_cfg["horizon"])
    s0 = float(env_cfg["s0"])
    sigma = float(env_cfg["sigma_per_step"])
    impact = build_impact(cfg)

    # One eval env; the price process may differ from training via override.
    env = make_execution_env(cfg, risk_aversion=risk_aversion,
                             price_process_override=price_process_override)
    eval_sigma = env.sigma  # may differ from training sigma if overridden

    ac = ac_trajectory_bps(X, N, risk_aversion, impact, eval_sigma, s0)
    ac_schedule = ac.schedule
    twap = twap_schedule(X, N)

    seeds = np.arange(seed_offset, seed_offset + n_episodes)
    agent_bps = np.empty(n_episodes)
    ac_bps = np.empty(n_episodes)
    twap_bps = np.empty(n_episodes)
    agent_remaining = np.empty((n_episodes, N + 1))

    for i, s in enumerate(seeds):
        s = int(s)
        agent_bps[i], agent_remaining[i] = _rollout_agent_record(env, model, s)
        ac_bps[i] = rollout_schedule(env, ac_schedule, seed=s)["is_bps"]
        twap_bps[i] = rollout_schedule(env, twap, seed=s)["is_bps"]

    return OOSResult(
        seeds=seeds,
        agent_bps=agent_bps,
        ac_bps=ac_bps,
        twap_bps=twap_bps,
        agent_remaining=agent_remaining,
        ac_remaining=ac.remaining,
        risk_aversion=risk_aversion,
        meta={
            "n_episodes": n_episodes,
            "eval_sigma": eval_sigma,
            "ac_expected_cost_bps": ac.expected_cost_bps,
            "ac_std_bps": ac.std_bps,
            "price_process_override": price_process_override,
        },
    )
