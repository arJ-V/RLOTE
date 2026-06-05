"""Naive schedule baselines: TWAP and VWAP (sanity floors).

If the RL agent cannot beat TWAP, something is broken. These produce per-slice
shares-schedules consumable by ``env.rollout.rollout_schedule``.
"""

from __future__ import annotations

import numpy as np


def twap_schedule(total_shares: float, horizon: int) -> np.ndarray:
    """Trade an equal number of shares every slice (== AC at lambda -> 0)."""
    return np.full(int(horizon), float(total_shares) / int(horizon))


def vwap_schedule(
    total_shares: float, horizon: int, volume_profile: np.ndarray | None = None
) -> np.ndarray:
    """Trade in proportion to a (forecast) volume profile.

    With a flat profile this collapses to TWAP. A U-shaped profile (heavier at
    the open/close) is the classic intraday curve; supply your own if desired.
    """
    N = int(horizon)
    if volume_profile is None:
        profile = np.ones(N)
    else:
        profile = np.asarray(volume_profile, dtype=float)
        if len(profile) != N:
            raise ValueError(f"volume_profile length {len(profile)} != horizon {N}")
        if np.any(profile < 0):
            raise ValueError("volume_profile must be non-negative")
    weights = profile / profile.sum()
    return float(total_shares) * weights


def u_shaped_profile(horizon: int, intensity: float = 2.0) -> np.ndarray:
    """A simple symmetric U-shaped intraday volume curve for VWAP demos."""
    N = int(horizon)
    x = np.linspace(-1.0, 1.0, N)
    return 1.0 + intensity * x**2
