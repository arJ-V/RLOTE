"""Gymnasium environment for single-parent-order optimal execution.

One episode = liquidate ``total_shares`` over ``horizon`` slices (a sell program).

Reward design (own this for interviews)
---------------------------------------
We use the **mean-variance shaped, dense per-step** reward. Let ``cost_inc_k`` be
this slice's implementation-shortfall contribution (benchmarked to arrival price
``S_0``) and ``q_k`` the inventory remaining *after* the slice:

    r_k = -reward_scale * ( cost_inc_k + risk_aversion * sigma**2 * q_k**2 )

Summed over an episode this equals ``-reward_scale * (IS + lambda * Var[IS])``
for any deterministic schedule, because with independent price innovations the
shortfall variance is exactly ``sigma**2 * sum_k q_k**2`` (see impact_model). So:

* ``risk_aversion = 0``  -> the agent minimizes expected cost (matches AC at lambda->0, i.e. TWAP-ish front-loading driven only by impact convexity);
* sweeping ``risk_aversion`` traces the agent's efficient frontier, directly
  comparable to Almgren-Chriss's ``E[cost] + lambda*Var[cost]`` frontier.

``reward_scale`` (default ``1e4 / notional``) only rescales reward into "bps of
notional" for numerical conditioning; it does not change the optimal policy.

Timeline of slice ``k`` (matches the AC discrete convention exactly)
--------------------------------------------------------------------
1. Observe state (incl. signal ``I_{k-1}`` in Phase 2).
2. Choose fraction ``f`` of remaining inventory; ``n_k = f * q`` (final slice
   forces ``n_k = q`` so the program always fully liquidates).
3. Execute at ``mid - temporary_penalty(n_k)`` (temporary impact never moves mid).
4. Apply permanent impact: ``mid -= gamma * n_k``.
5. Apply exogenous innovation: ``mid += delta`` (vol; Phase 2 also drift = beta*I).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .impact_model import LinearImpactModel
from .price_process import ABMPriceProcess


class ExecutionEnv(gym.Env):
    """Macro execution simulator as a Gymnasium environment.

    Parameters
    ----------
    total_shares:
        Parent order size ``X`` to fully liquidate over the horizon.
    horizon:
        Number of trading slices ``N`` (episode length).
    price_process:
        Object producing exogenous mid innovations (see ``price_process.py``).
        Defaults to clean ABM. Injected for testability / Phase-2 swap.
    impact_model:
        Permanent + temporary impact model. Defaults to ``LinearImpactModel``.
    risk_aversion:
        ``lambda`` in the mean-variance reward. 0 => pure expected-cost.
    reward_scale:
        Multiplier on reward. Defaults to ``1e4 / (total_shares * s0)`` so the
        episodic return is (negative) cost in bps of notional.
    vol_window:
        Lookback for the realized-vol observation feature.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        total_shares: float = 1_000_000.0,
        horizon: int = 50,
        price_process: Any | None = None,
        impact_model: LinearImpactModel | None = None,
        risk_aversion: float = 0.0,
        reward_scale: float | None = None,
        vol_window: int = 5,
        reward_mode: str = "analytic",
    ) -> None:
        super().__init__()
        self.total_shares = float(total_shares)
        self.horizon = int(horizon)
        self.price_process = price_process if price_process is not None else ABMPriceProcess()
        self.impact = impact_model if impact_model is not None else LinearImpactModel()
        self.risk_aversion = float(risk_aversion)
        self.vol_window = int(vol_window)
        if reward_mode not in {"analytic", "realized"}:
            raise ValueError("reward_mode must be 'analytic' or 'realized'")
        # 'analytic': reward uses the noise-free expected execution price (zero-mean
        #   exogenous price moves removed), keeping only the predictable drift the
        #   signal provides. Same EXPECTATION as 'realized' so the optimum is
        #   unchanged, but far lower variance -> trainable at low risk-aversion.
        # 'realized': reward uses the actual realized execution price (noisy).
        # The reported implementation shortfall is ALWAYS realized, regardless.
        self.reward_mode = reward_mode

        self.s0 = float(getattr(self.price_process, "s0", 100.0))
        self.sigma = float(getattr(self.price_process, "sigma_per_step", 0.1))
        # normalization floor: avoids div-by-zero in the zero-vol sanity regime
        self._sigma_norm = self.sigma if self.sigma > 0.0 else 1.0
        self.signal_scale = float(getattr(self.price_process, "signal_sigma", 1.0)) or 1.0
        self.notional = self.total_shares * self.s0
        self.reward_scale = (
            float(reward_scale) if reward_scale is not None else 1e4 / self.notional
        )

        # Observation: [time_remaining, inventory_remaining, signed_return,
        #               realized_vol, signal, spread_proxy], all ~ [-1, 1] / [0, 1].
        low = np.array([0.0, 0.0, -1.0, -1.0, -1.0, 0.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        # Action: a symmetric [-1, 1] control mapped to "fraction of *remaining*
        # inventory to sell" via (a + 1) / 2. Symmetry is deliberate: a Gaussian
        # policy initializes near net-output 0, which here means "sell half of
        # remaining" -- a sane basin -- instead of the "sell nothing until the
        # forced terminal dump" trap you fall into with a [0, 1] action space.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # static cost proxy feature (relative half-spread in bps/10), constant here
        self._spread_proxy = float(
            np.clip(self.impact.epsilon / self.s0 * 1e4 / 10.0, 0.0, 1.0)
        )

        self._reset_internal_state()

    # ------------------------------------------------------------------ helpers
    def _reset_internal_state(self) -> None:
        self.t = 0
        self.inventory = self.total_shares
        self.mid = self.s0
        self.expected_mid = self.s0   # mid with only the PREDICTABLE drift (no noise)
        self.proceeds = 0.0
        self.cum_cost = 0.0
        self._returns: deque[float] = deque(maxlen=self.vol_window)
        self._last_delta = 0.0
        self._pp_state: dict[str, Any] = {}

    def _get_obs(self) -> np.ndarray:
        time_remaining = (self.horizon - self.t) / self.horizon
        inv_remaining = self.inventory / self.total_shares
        signed_return = np.clip(self._last_delta / self._sigma_norm, -3.0, 3.0) / 3.0
        if len(self._returns) >= 2:
            rv = np.std(self._returns) / self._sigma_norm
        else:
            rv = 1.0
        realized_vol = np.clip(rv - 1.0, -1.0, 1.0)
        signal_raw = self.price_process.observe_signal(self._pp_state)
        signal = np.clip(signal_raw / self.signal_scale, -3.0, 3.0) / 3.0
        return np.array(
            [time_remaining, inv_remaining, signed_return, realized_vol, signal, self._spread_proxy],
            dtype=np.float32,
        )

    @staticmethod
    def action_to_fraction(action) -> float:
        """Map a raw [-1, 1] action to a sell-fraction in [0, 1]."""
        a = float(np.asarray(action).reshape(-1)[0])
        return float(np.clip((a + 1.0) * 0.5, 0.0, 1.0))

    @staticmethod
    def fraction_to_action(fraction: float) -> np.ndarray:
        """Inverse of ``action_to_fraction`` (used to replay fixed schedules)."""
        return np.array([2.0 * float(np.clip(fraction, 0.0, 1.0)) - 1.0], dtype=np.float32)

    # -------------------------------------------------------------------- gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._reset_internal_state()
        # self.np_random is seeded by gym; reuse it so episodes are reproducible.
        self._pp_state = self.price_process.reset(self.np_random)
        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        fraction = self.action_to_fraction(action)
        is_last = self.t == self.horizon - 1

        # Final slice forces full liquidation (no procrastination possible).
        shares = self.inventory if is_last else fraction * self.inventory
        shares = min(shares, self.inventory)

        # 1-3. Execute this slice's trade at the current mid.
        penalty = self.impact.temporary_penalty(shares)
        exec_price = self.mid - penalty
        # Noise-free counterpart: execute at the expected mid (predictable drift only).
        exec_price_expected = self.expected_mid - penalty
        self.proceeds += shares * exec_price
        cost_inc = shares * (self.s0 - exec_price)            # realized IS contribution
        cost_inc_expected = shares * (self.s0 - exec_price_expected)  # noise-free counterpart
        self.cum_cost += cost_inc                              # IS is ALWAYS realized
        self.inventory -= shares

        # 4. Permanent impact moves both the realized and the expected mid.
        drop = self.impact.permanent_drop(shares)
        self.mid -= drop
        self.expected_mid -= drop

        # 5. Exogenous innovation: realized delta hits the mid; only its predictable
        #    component (E[delta|state]) hits the expected mid.
        predictable = self.price_process.predictable_drift(self._pp_state)
        delta, self._pp_state = self.price_process.increment(self._pp_state, self.np_random)
        self.mid += delta
        self.expected_mid += predictable
        self._last_delta = delta
        self._returns.append(delta)

        # Mean-variance shaped, dense reward (risk penalty uses inventory AFTER trade).
        risk_pen = self.risk_aversion * (self.sigma**2) * (self.inventory**2)
        cost_term = cost_inc_expected if self.reward_mode == "analytic" else cost_inc
        reward = -self.reward_scale * (cost_term + risk_pen)

        self.t += 1
        terminated = self.inventory <= 1e-9 or self.t >= self.horizon
        truncated = False

        info: dict[str, Any] = {"cost_inc": cost_inc, "shares": shares, "mid": self.mid}
        if terminated:
            implementation_shortfall = self.cum_cost  # == X*S0 - proceeds
            info.update(
                {
                    "implementation_shortfall": implementation_shortfall,
                    "is_bps": implementation_shortfall / self.notional * 1e4,
                    "proceeds": self.proceeds,
                    "inventory_left": self.inventory,
                }
            )
        return self._get_obs(), float(reward), terminated, truncated, info
