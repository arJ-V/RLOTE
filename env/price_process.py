"""Exogenous mid-price dynamics.

Conventions (own these for interviews)
--------------------------------------
* Prices are in absolute currency units (dollars), NOT log-prices. Almgren-Chriss
  assumes *arithmetic* Brownian motion for the mid, so we match that exactly.
* Time is measured in "slices". One slice has length ``tau`` (default 1.0). All
  volatility / impact parameters are therefore expressed *per slice*, which keeps
  the AC<->simulator comparison free of annualization bookkeeping.
* A price process here produces ONLY the exogenous innovations of the mid-price
  (volatility, and in Phase 2 a weak predictive drift). Market-impact from the
  agent's own trades is applied separately by the environment via the impact
  model, so impact and exogenous dynamics never get tangled.

The interface every process implements:
    reset(rng)            -> state
    has_signal            -> bool         (does observation expose a predictive signal?)
    observe_signal(state) -> float        (current observable signal, 0.0 if none)
    increment(state, rng) -> (delta, state)  exogenous mid change for the upcoming slice
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ABMPriceProcess:
    """Arithmetic Brownian motion mid-price (the AC-optimal / "clean" regime).

    The exogenous increment over one slice is ``sigma_per_step * N(0, 1)``.
    There is no drift and no predictive signal, so in this world AC is
    near-optimal by construction and RL should only *recover* it.

    Parameters
    ----------
    s0:
        Arrival mid-price (used by the env as the IS benchmark).
    sigma_per_step:
        Standard deviation of the exogenous mid change over a single slice,
        in absolute price units. For a horizon of ``N`` slices the total mid
        dispersion is ``sigma_per_step * sqrt(N)``.
    """

    s0: float = 100.0
    sigma_per_step: float = 0.1

    has_signal: bool = field(default=False, init=False)

    def reset(self, rng: np.random.Generator) -> dict[str, Any]:
        return {"signal": 0.0}

    def observe_signal(self, state: dict[str, Any]) -> float:
        return 0.0

    def predictable_drift(self, state: dict[str, Any]) -> float:
        """E[next exogenous increment | state]. Zero for pure ABM (no drift)."""
        return 0.0

    def increment(
        self, state: dict[str, Any], rng: np.random.Generator
    ) -> tuple[float, dict[str, Any]]:
        delta = self.sigma_per_step * rng.standard_normal()
        return float(delta), state


@dataclass
class SignalPriceProcess:
    """ABM mid-price plus a weak, observable predictive signal (Phase 2 edge).

    A latent order-book-imbalance ``I`` follows an AR(1) process and weakly
    predicts the *next* slice's exogenous mid move:

        delta_{k}   = beta * I_{k-1} + sigma_per_step * N(0, 1)
        I_{k}       = phi * I_{k-1} + sqrt(1 - phi**2) * signal_sigma * N(0, 1)

    Timing is the whole point: at decision time for slice ``k`` the agent
    observes ``I_{k-1}`` (the value driving the drift it is about to trade
    into). Almgren-Chriss never sees ``I`` and trades a fixed deterministic
    schedule, so it cannot lean into / against the predictable move. RL can.

    The signal is deliberately *weak* (small ``beta``): strong enough to exploit
    statistically over many episodes, not so strong that the problem becomes
    trivial directional betting.

    ``signal_sigma`` is set so the stationary std of ``I`` is ``signal_sigma``.
    """

    s0: float = 100.0
    sigma_per_step: float = 0.1
    phi: float = 0.5
    signal_sigma: float = 1.0
    beta: float = 0.02

    has_signal: bool = field(default=True, init=False)

    def reset(self, rng: np.random.Generator) -> dict[str, Any]:
        # Draw the initial imbalance from its stationary distribution.
        return {"signal": float(self.signal_sigma * rng.standard_normal())}

    def observe_signal(self, state: dict[str, Any]) -> float:
        return float(state["signal"])

    def predictable_drift(self, state: dict[str, Any]) -> float:
        """E[next exogenous increment | imbalance] = beta * I (the exploitable part)."""
        return float(self.beta * state["signal"])

    def increment(
        self, state: dict[str, Any], rng: np.random.Generator
    ) -> tuple[float, dict[str, Any]]:
        imbalance = state["signal"]
        delta = self.beta * imbalance + self.sigma_per_step * rng.standard_normal()
        innovation = np.sqrt(1.0 - self.phi**2) * self.signal_sigma * rng.standard_normal()
        next_imbalance = self.phi * imbalance + innovation
        return float(delta), {"signal": float(next_imbalance)}


def make_price_process(name: str, **kwargs: Any):
    """Factory used by config-driven training/eval."""
    name = name.lower()
    if name in {"abm", "brownian", "clean"}:
        valid = {"s0", "sigma_per_step"}
        return ABMPriceProcess(**{k: v for k, v in kwargs.items() if k in valid})
    if name in {"signal", "imbalance"}:
        valid = {"s0", "sigma_per_step", "phi", "signal_sigma", "beta"}
        return SignalPriceProcess(**{k: v for k, v in kwargs.items() if k in valid})
    raise ValueError(f"Unknown price process: {name!r}")
