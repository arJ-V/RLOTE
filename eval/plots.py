"""Figures: trajectory overlay, efficient frontier, and cost-comparison bars.

Uses a non-interactive backend so it runs headless in scripts/CI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval.metrics import FrontierPoint, summarize_costs  # noqa: E402
from eval.walk_forward import OOSResult  # noqa: E402


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_trajectory_overlay(oos: OOSResult, path: str | Path, title: str | None = None) -> Path:
    """Mean agent inventory path (with +/-1 std band) vs the analytic AC path."""
    path = _ensure_parent(path)
    N = oos.ac_remaining.shape[0] - 1
    X = oos.ac_remaining[0]
    t = np.arange(N + 1)

    agent_mean = oos.agent_remaining.mean(axis=0) / X
    agent_std = oos.agent_remaining.std(axis=0) / X
    ac_curve = oos.ac_remaining / X

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, ac_curve, "k--", lw=2, label=f"Almgren-Chriss (λ={oos.risk_aversion:.0e})")
    ax.plot(t, agent_mean, color="C0", lw=2, label="RL agent (mean)")
    ax.fill_between(t, agent_mean - agent_std, agent_mean + agent_std,
                    color="C0", alpha=0.2, label="RL agent ±1 std")
    ax.set_xlabel("Trading slice")
    ax.set_ylabel("Inventory remaining  (fraction of X)")
    ax.set_title(title or "Liquidation trajectory: RL vs Almgren-Chriss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_cost_comparison(oos: OOSResult, path: str | Path, title: str | None = None) -> Path:
    """Bar chart of mean IS (bps) for RL vs AC vs TWAP with SEM error bars."""
    path = _ensure_parent(path)
    labels = ["RL agent", "Almgren-Chriss", "TWAP"]
    summaries = [summarize_costs(oos.agent_bps), summarize_costs(oos.ac_bps),
                 summarize_costs(oos.twap_bps)]
    means = [s.mean_bps for s in summaries]
    sems = [s.sem_bps for s in summaries]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(labels, means, yerr=sems, capsize=5,
                  color=["C0", "k", "C7"], alpha=0.8)
    ax.set_ylabel("Mean implementation shortfall (bps)")
    ax.set_title(title or f"OOS cost (n={oos.meta.get('n_episodes')})")
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_frontier(
    agent_points: list[FrontierPoint],
    ac_points: list[tuple[float, float]],
    path: str | Path,
    title: str | None = None,
    twap_point: tuple[float, float] | None = None,
) -> Path:
    """Efficient frontier: cost (y) vs risk/std (x).

    ``ac_points`` is a list of (std_bps, mean_cost_bps) along the analytic AC
    frontier; ``agent_points`` are the trained agents' realized (std, mean).
    """
    path = _ensure_parent(path)
    ac_sorted = sorted(ac_points)
    ac_std = [p[0] for p in ac_sorted]
    ac_cost = [p[1] for p in ac_sorted]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ac_std, ac_cost, "k--o", lw=2, ms=4, label="Almgren-Chriss frontier")
    ag_sorted = sorted(agent_points, key=lambda p: p.std_cost_bps)
    ax.plot([p.std_cost_bps for p in ag_sorted], [p.mean_cost_bps for p in ag_sorted],
            "C0-s", lw=2, ms=7, label="RL agent frontier")
    for p in ag_sorted:
        ax.annotate(f"λ={p.risk_aversion:.0e}", (p.std_cost_bps, p.mean_cost_bps),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    if twap_point is not None:
        ax.plot([twap_point[0]], [twap_point[1]], "C3*", ms=14, label="TWAP")
    ax.set_xlabel("Risk: std of implementation shortfall (bps)")
    ax.set_ylabel("Cost: mean implementation shortfall (bps)")
    ax.set_title(title or "Efficient frontier: RL vs Almgren-Chriss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
