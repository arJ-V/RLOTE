"""Render presentation-quality figures for the README into ``assets/``.

Reads the saved ``results/phase{1,2}/results.json`` (produced by
``run_experiment.py``) and the per-phase diagnostic PNGs, and composes a small
set of polished, self-explanatory figures suitable for a portfolio / README.

Usage:
    python -m scripts.build_assets
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

AC_COLOR = "#222222"
RL_COLOR = "#1f77b4"
TWAP_COLOR = "#d62728"


def _load(phase: int) -> dict:
    return json.loads((ROOT / f"results/phase{phase}/results.json").read_text())


def _frontier_axes(ax, res, title):
    ac = sorted(res["ac_frontier_xy"])
    ax.plot([p[0] for p in ac], [p[1] for p in ac], "--o", color=AC_COLOR,
            lw=2, ms=4, label="Almgren–Chriss")
    ag = sorted(res["agent_frontier"], key=lambda p: p["std_cost_bps"])
    ax.plot([p["std_cost_bps"] for p in ag], [p["mean_cost_bps"] for p in ag],
            "-s", color=RL_COLOR, lw=2.2, ms=8, label="RL agent")
    tw = res["twap_point"]
    ax.plot([tw[0]], [tw[1]], "*", color=TWAP_COLOR, ms=16, label="TWAP")
    ax.set_xlabel("Risk — std of implementation shortfall (bps)")
    ax.set_ylabel("Cost — mean implementation shortfall (bps)")
    ax.set_title(title, fontweight="bold")
    ax.legend(frameon=False)


def build_frontier_comparison():
    r1, r2 = _load(1), _load(2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    _frontier_axes(axes[0], r1, "Phase 1 — RL recovers Almgren–Chriss\n(clean regime: frontiers overlap)")
    _frontier_axes(axes[1], r2, "Phase 2 — RL beats Almgren–Chriss\n(imbalance signal: RL reaches lower cost)")
    fig.suptitle("Efficient frontier: cost vs. risk of implementation shortfall",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = ASSETS / "frontiers.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_phase2_edge():
    r2 = _load(2)
    rows = r2["rows"]
    lams = [f"{r['lambda']:.0e}" for r in rows]
    diffs = np.array([r["vs_ac_diff_bps"] for r in rows])
    ci = np.array([r["vs_ac_ci"] for r in rows])
    yerr = np.abs(ci.T - diffs)  # asymmetric error bars from the bootstrap CI
    sig = [r["vs_ac_significant"] and r["vs_ac_diff_bps"] < 0 for r in rows]
    colors = ["#2ca02c" if s else "#999999" for s in sig]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.axhline(0, color="k", lw=1)
    ax.bar(lams, diffs, yerr=yerr, capsize=5, color=colors, alpha=0.9)
    for i, r in enumerate(rows):
        ax.text(i, diffs[i] - 0.6, f"{diffs[i]:+.1f}", ha="center", va="top",
                fontsize=9, fontweight="bold")
    ax.set_xlabel("Risk aversion λ")
    ax.set_ylabel("RL − AC implementation shortfall (bps)")
    ax.set_title("Phase 2 edge: RL cost minus AC cost  (negative = RL cheaper)\n"
                 "green = significant at 95% bootstrap CI", fontweight="bold")
    fig.tight_layout()
    out = ASSETS / "phase2_edge.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def copy_diagnostics():
    mapping = {
        "results/phase1/figures/trajectory_lam1e-06.png": "phase1_trajectory.png",
        "results/phase2/figures/trajectory_lam1e-06.png": "phase2_trajectory.png",
        "results/phase1/figures/cost_bars_lam1e-06.png": "phase1_cost_bars.png",
        "results/phase2/figures/cost_bars_lam1e-06.png": "phase2_cost_bars.png",
    }
    copied = []
    for src, dst in mapping.items():
        s = ROOT / src
        if s.exists():
            shutil.copy2(s, ASSETS / dst)
            copied.append(dst)
    return copied


if __name__ == "__main__":
    print("frontiers       ->", build_frontier_comparison())
    print("phase2 edge     ->", build_phase2_edge())
    for f in copy_diagnostics():
        print("copied          ->", ASSETS / f)
