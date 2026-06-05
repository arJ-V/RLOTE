"""Evaluation metrics: implementation shortfall, paired bootstrap CI, frontier.

All costs are handled in *bps of notional* unless noted. The comparison between
the agent and a baseline is **paired**: the same price-path seed is used for
both, so per-episode differences cancel common price noise -- exactly what makes
"beats AC by X bps" statistically meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def is_bps(implementation_shortfall: float, notional: float) -> float:
    """Implementation shortfall expressed in bps of traded notional."""
    return implementation_shortfall / notional * 1e4


@dataclass
class CostSummary:
    mean_bps: float
    std_bps: float
    sem_bps: float       # standard error of the mean
    n: int

    def __str__(self) -> str:
        return f"{self.mean_bps:.3f} +/- {self.sem_bps:.3f} bps (std {self.std_bps:.3f}, n={self.n})"


def summarize_costs(costs_bps: np.ndarray) -> CostSummary:
    costs = np.asarray(costs_bps, dtype=float)
    n = len(costs)
    std = float(costs.std(ddof=1)) if n > 1 else 0.0
    return CostSummary(
        mean_bps=float(costs.mean()),
        std_bps=std,
        sem_bps=std / np.sqrt(n) if n > 0 else 0.0,
        n=n,
    )


@dataclass
class PairedResult:
    mean_diff_bps: float        # agent - baseline; NEGATIVE => agent is cheaper (better)
    ci_low_bps: float
    ci_high_bps: float
    win_rate: float             # fraction of episodes where agent strictly cheaper
    n: int
    alpha: float
    significant: bool           # CI excludes 0

    def __str__(self) -> str:
        verdict = "significant" if self.significant else "n.s."
        return (
            f"agent - baseline = {self.mean_diff_bps:.3f} bps "
            f"[{self.ci_low_bps:.3f}, {self.ci_high_bps:.3f}] "
            f"({int((1 - self.alpha) * 100)}% CI, {verdict}); "
            f"win-rate {self.win_rate:.1%} (n={self.n})"
        )


def paired_bootstrap_ci(
    agent_costs_bps: np.ndarray,
    baseline_costs_bps: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedResult:
    """Bootstrap CI for the per-episode cost difference (agent - baseline).

    Episodes must be paired (same index == same price-path seed). A CI strictly
    below zero means the agent significantly beats the baseline.
    """
    agent = np.asarray(agent_costs_bps, dtype=float)
    base = np.asarray(baseline_costs_bps, dtype=float)
    if agent.shape != base.shape:
        raise ValueError("agent and baseline cost arrays must be paired (same shape)")
    diff = agent - base
    n = len(diff)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return PairedResult(
        mean_diff_bps=float(diff.mean()),
        ci_low_bps=float(lo),
        ci_high_bps=float(hi),
        win_rate=float(np.mean(agent < base)),
        n=n,
        alpha=alpha,
        significant=bool(hi < 0 or lo > 0),
    )


@dataclass
class FrontierPoint:
    label: str
    risk_aversion: float
    mean_cost_bps: float
    std_cost_bps: float


def frontier_from_costs(
    label: str, risk_aversion: float, costs_bps: np.ndarray
) -> FrontierPoint:
    s = summarize_costs(costs_bps)
    return FrontierPoint(label, risk_aversion, s.mean_bps, s.std_bps)
