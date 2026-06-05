"""AC <-> simulator consistency check -- THE GATE before any training.

We feed the closed-form Almgren-Chriss schedule through our own ExecutionEnv and
confirm:

  (1) Zero-volatility:    a single simulated rollout reproduces the analytic
                          E[IS] to machine precision (validates the deterministic
                          cost decomposition: permanent + fixed + temporary).
  (2) With volatility:    over many seeds, the mean simulated IS matches analytic
                          E[IS] and the simulated std matches sqrt(analytic Var),
                          within Monte-Carlo error (validates the variance term).

If these disagree, the impact model and the AC implementation use inconsistent
conventions -- fix that before training anything.
"""

from __future__ import annotations

import numpy as np

from baselines.almgren_chriss import ac_trajectory_bps
from env.execution_env import ExecutionEnv
from env.impact_model import LinearImpactModel
from env.price_process import ABMPriceProcess
from env.rollout import rollout_schedule


def _run_mc(impact, sigma, s0, X, N, risk_aversion, n_paths, seed0):
    ac = ac_trajectory_bps(X, N, risk_aversion, impact, sigma, s0)

    # Deterministic (zero-vol) check: one rollout must equal analytic E[IS].
    det_env = ExecutionEnv(
        total_shares=X, horizon=N,
        price_process=ABMPriceProcess(s0=s0, sigma_per_step=0.0),
        impact_model=impact,
    )
    det_info = rollout_schedule(det_env, ac.schedule, seed=0)
    det_is = det_info["implementation_shortfall"]

    # Monte-Carlo (with vol) check on the stochastic env.
    mc_env = ExecutionEnv(
        total_shares=X, horizon=N,
        price_process=ABMPriceProcess(s0=s0, sigma_per_step=sigma),
        impact_model=impact,
    )
    sims = np.array(
        [rollout_schedule(mc_env, ac.schedule, seed=seed0 + i)["implementation_shortfall"]
         for i in range(n_paths)]
    )
    return ac, det_is, sims


def run_consistency_check(
    total_shares=1_000_000.0,
    horizon=50,
    sigma=0.1,
    s0=100.0,
    impact=None,
    risk_aversions=(0.0, 1e-7, 1e-6, 1e-5),
    n_paths=20_000,
    seed0=10_000,
    verbose=True,
):
    impact = impact or LinearImpactModel(gamma=2.5e-7, eta=2.5e-6, epsilon=0.01)
    rows = []
    for lam in risk_aversions:
        ac, det_is, sims = _run_mc(
            impact, sigma, s0, total_shares, horizon, lam, n_paths, seed0
        )
        analytic_E = ac.expected_cost
        analytic_std = np.sqrt(ac.variance)
        sim_mean = sims.mean()
        sim_std = sims.std(ddof=1)
        # standard error of the MC mean estimate
        mean_se = sim_std / np.sqrt(n_paths)
        rows.append(
            {
                "lambda": lam,
                "kappa": ac.kappa,
                "analytic_E": analytic_E,
                "det_sim_IS": det_is,
                "det_rel_err": abs(det_is - analytic_E) / analytic_E,
                "sim_mean": sim_mean,
                "mean_z": (sim_mean - analytic_E) / mean_se,   # ~N(0,1) if consistent
                "analytic_std": analytic_std,
                "sim_std": sim_std,
                "std_rel_err": abs(sim_std - analytic_std) / analytic_std,
            }
        )

    if verbose:
        print(f"\nAC <-> simulator consistency  (N={horizon}, sigma={sigma}, paths={n_paths})")
        print("-" * 108)
        print(
            f"{'lambda':>10} {'kappa':>9} {'E[IS] analytic':>16} {'det sim IS':>14} "
            f"{'det relerr':>11} {'mean z':>8} {'std analytic':>13} {'sim std':>13} {'std relerr':>11}"
        )
        for r in rows:
            print(
                f"{r['lambda']:>10.1e} {r['kappa']:>9.4f} {r['analytic_E']:>16.2f} "
                f"{r['det_sim_IS']:>14.2f} {r['det_rel_err']:>11.2e} {r['mean_z']:>8.2f} "
                f"{r['analytic_std']:>13.2f} {r['sim_std']:>13.2f} {r['std_rel_err']:>11.2e}"
            )
        print("-" * 108)
        print(
            "PASS criteria: det relerr ~ 1e-9 (deterministic decomposition exact); "
            "|mean z| < ~4 and std relerr < ~3% (Monte-Carlo)."
        )
    return rows


if __name__ == "__main__":
    run_consistency_check()
