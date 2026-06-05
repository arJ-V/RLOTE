"""Permanent + temporary market-impact and transaction-cost model.

Conventions (own these for interviews)
--------------------------------------
Let a slice have length ``tau`` and let ``n`` be the number of shares traded in
that slice (``n > 0`` means selling, for a liquidation). The trading *rate* is
``v = n / tau``.

* Permanent impact (moves the mid for everyone, forever):
      mid_{k} = mid_{k-1} + exogenous_delta - gamma * n_k
  i.e. selling ``n`` shares depresses the mid by ``gamma * n`` from then on.

* Temporary impact + fixed cost (a per-share concession paid only on this slice;
  does NOT move the mid):
      execution_price_k = mid_{k-1} - ( eta * v_k + epsilon * sgn(n_k) )
  ``eta`` penalizes the trading *rate* (linear temporary impact), ``epsilon`` is
  a fixed per-share cost (half-spread + fees).

These are exactly the Almgren-Chriss (2000) linear impact functions. With this
convention the expected implementation shortfall of a deterministic schedule
``{n_k}`` (benchmarked against arrival price, for a full liquidation of ``X``)
is the closed form

      E[IS] = 0.5 * gamma * X**2                 # permanent (schedule-independent)
            + epsilon * X                        # fixed cost  (schedule-independent)
            + (eta / tau - gamma / 2) * sum n_k**2   # temporary (schedule-dependent)

and the variance from exogenous price risk is

      Var[IS] = sigma_per_step**2 * sum_{k=1}^{N-1} q_k**2

where ``q_k`` is shares remaining after slice ``k``. The schedule-dependent
temporary coefficient ``eta_tilde / tau`` with ``eta_tilde = eta - gamma*tau/2``
is what AC trades off against risk -- see ``baselines/almgren_chriss.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearImpactModel:
    """Almgren-Chriss linear permanent + temporary impact with a fixed cost.

    Parameters
    ----------
    gamma:
        Permanent impact coefficient (price units per share).
    eta:
        Temporary impact coefficient (price units per unit trading *rate*).
    epsilon:
        Fixed per-share cost: half-spread + fees (price units per share).
    tau:
        Slice length (time units). Defaults to 1.0 so parameters are per-slice.
    """

    gamma: float = 2.5e-7
    eta: float = 2.5e-6
    epsilon: float = 0.01
    tau: float = 1.0

    def permanent_drop(self, n: float) -> float:
        """Permanent downward shift of the mid caused by trading ``n`` shares."""
        return self.gamma * n

    def temporary_penalty(self, n: float) -> float:
        """Per-share price concession (temporary impact + fixed cost) for ``n`` shares.

        Positive for selling (``n > 0``); the agent receives mid minus this.
        Zero trade incurs zero cost (no fixed cost on a no-op).
        """
        if n == 0.0:
            return 0.0
        rate = n / self.tau
        return self.eta * rate + self.epsilon * np.sign(n)

    def execution_price(self, mid: float, n: float) -> float:
        """Average per-share execution price when selling ``n`` shares at ``mid``."""
        return mid - self.temporary_penalty(n)

    @property
    def eta_tilde(self) -> float:
        """Risk-neutral temporary coefficient ``eta - gamma*tau/2`` (AC's ``eta~``).

        Must be positive for the AC problem to be well posed; if permanent impact
        is too large relative to temporary impact the trade-off degenerates.
        """
        return self.eta - 0.5 * self.gamma * self.tau

    def expected_cost(self, schedule: np.ndarray, total_shares: float) -> float:
        """Closed-form E[IS] (in price * share units) for a deterministic schedule.

        ``schedule`` is the array of per-slice traded shares ``n_k`` (must sum to
        ``total_shares``). This is the analytic prediction the simulator must
        reproduce in the consistency check.
        """
        schedule = np.asarray(schedule, dtype=float)
        permanent = 0.5 * self.gamma * total_shares**2
        fixed = self.epsilon * np.sum(np.abs(schedule))
        temporary = (self.eta / self.tau - 0.5 * self.gamma) * np.sum(schedule**2)
        return float(permanent + fixed + temporary)
