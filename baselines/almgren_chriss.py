"""Closed-form Almgren-Chriss (2000) optimal liquidation trajectory.

This MUST use the same impact/cost conventions as ``env/impact_model.py`` -- the
fairness of the whole RL-vs-AC comparison depends on it. The discrete solution
minimizes ``E[IS] + lambda * Var[IS]`` with

    E[IS]   = 0.5*gamma*X^2 + epsilon*X + (eta_tilde/tau) * sum n_k^2
    Var[IS] = sigma^2 * sum_{k=1..N-1} x_k^2          (x_k = shares remaining)
    eta_tilde = eta - 0.5*gamma*tau

The optimal shares-remaining trajectory is

    x_j = X * sinh(kappa*(T - t_j)) / sinh(kappa*T),   j = 0..N,   t_j = j*tau

with   cosh(kappa*tau) = 1 + 0.5 * kappa_tilde^2 * tau^2,
       kappa_tilde^2  = lambda * sigma^2 / eta_tilde.

Limits:
* lambda -> 0  =>  kappa -> 0  =>  x_j linear in time  =>  **TWAP**.
* larger lambda => front-loaded (sell faster early to cut inventory risk).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from env.impact_model import LinearImpactModel


@dataclass
class ACResult:
    risk_aversion: float
    kappa: float
    remaining: np.ndarray   # x_0..x_N  (length horizon+1), x_0 = X, x_N = 0
    schedule: np.ndarray    # n_1..n_N  (length horizon), shares sold per slice
    expected_cost: float    # analytic E[IS] in price*share units
    variance: float         # analytic Var[IS]
    expected_cost_bps: float
    std_bps: float


def _kappa(risk_aversion: float, sigma: float, eta_tilde: float, tau: float) -> float:
    """Discrete AC decay rate; returns 0 in the lambda->0 (TWAP) limit."""
    if risk_aversion <= 0.0:
        return 0.0
    if eta_tilde <= 0.0:
        raise ValueError(
            "eta_tilde <= 0: permanent impact too large vs temporary; AC ill-posed."
        )
    kappa_tilde_sq = risk_aversion * sigma**2 / eta_tilde
    # cosh(kappa*tau) = 1 + 0.5 * kappa_tilde^2 * tau^2
    return float(np.arccosh(1.0 + 0.5 * kappa_tilde_sq * tau**2) / tau)


def ac_trajectory(
    total_shares: float,
    horizon: int,
    risk_aversion: float,
    impact: LinearImpactModel,
    sigma: float,
    tau: float = 1.0,
) -> ACResult:
    """Compute the closed-form AC liquidation trajectory and its analytic cost."""
    X, N = float(total_shares), int(horizon)
    kappa = _kappa(risk_aversion, sigma, impact.eta_tilde, tau)
    T = N * tau
    t = np.arange(N + 1) * tau

    if kappa == 0.0:
        # TWAP limit: shares remaining decay linearly.
        remaining = X * (T - t) / T
    else:
        remaining = X * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)
    remaining[0] = X
    remaining[-1] = 0.0

    schedule = -np.diff(remaining)  # n_j = x_{j-1} - x_j  >= 0

    expected_cost = impact.expected_cost(schedule, X)
    variance = sigma**2 * float(np.sum(remaining[1:N] ** 2))  # x_1..x_{N-1}
    # bps fields require the arrival price; filled by ``ac_trajectory_bps``.
    return ACResult(
        risk_aversion=risk_aversion,
        kappa=kappa,
        remaining=remaining,
        schedule=schedule,
        expected_cost=expected_cost,
        variance=variance,
        expected_cost_bps=float("nan"),
        std_bps=float("nan"),
    )


def ac_trajectory_bps(
    total_shares: float,
    horizon: int,
    risk_aversion: float,
    impact: LinearImpactModel,
    sigma: float,
    s0: float,
    tau: float = 1.0,
) -> ACResult:
    """Same as ``ac_trajectory`` but also fills in bps fields using arrival price ``s0``."""
    res = ac_trajectory(total_shares, horizon, risk_aversion, impact, sigma, tau)
    notional = total_shares * s0
    res.expected_cost_bps = res.expected_cost / notional * 1e4
    res.std_bps = np.sqrt(res.variance) / notional * 1e4
    return res


def ac_frontier(
    total_shares: float,
    horizon: int,
    risk_aversions,
    impact: LinearImpactModel,
    sigma: float,
    s0: float,
    tau: float = 1.0,
) -> list[ACResult]:
    """Trace the analytic efficient frontier by sweeping risk aversion ``lambda``."""
    return [
        ac_trajectory_bps(total_shares, horizon, lam, impact, sigma, s0, tau)
        for lam in risk_aversions
    ]
