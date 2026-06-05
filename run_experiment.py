"""End-to-end experiment driver: train a frontier of agents, evaluate OOS vs
Almgren-Chriss and TWAP, and emit the headline figures + a results JSON.

Phase 1 (clean ABM regime): the agent frontier should OVERLAP the AC frontier
            -> validates simulator/reward/training (RL recovers AC).
Phase 2 (predictive-signal regime): the agent frontier should DOMINATE AC
            -> the interview centerpiece (RL beats AC, with paired-bootstrap CI).

Examples
--------
    python -m run_experiment --phase 1 --timesteps 400000 --eval-episodes 2000
    python -m run_experiment --phase 2 --timesteps 400000 --eval-episodes 2000
    python -m run_experiment --phase 1 --no-train          # reuse saved models
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC

from agents.common import build_impact, load_config
from agents.train import train_agent
from baselines.almgren_chriss import ac_frontier
from eval.metrics import frontier_from_costs, paired_bootstrap_ci, summarize_costs
from eval.plots import plot_cost_comparison, plot_frontier, plot_trajectory_overlay
from eval.walk_forward import evaluate_oos

ALGOS = {"ppo": PPO, "sac": SAC}


def main() -> None:
    p = argparse.ArgumentParser(description="Train+eval the RL-vs-AC frontier.")
    p.add_argument("--phase", type=int, choices=[1, 2], default=1)
    p.add_argument("--timesteps", type=int, default=400_000)
    p.add_argument("--eval-episodes", type=int, default=2000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--algo", default="ppo", choices=list(ALGOS))
    p.add_argument("--lambdas", type=float, nargs="*", default=None)
    p.add_argument("--reward-mode", default=None, choices=["analytic", "realized"],
                   help="override env reward_mode (default: phase 1 analytic, phase 2 realized)")
    p.add_argument("--no-train", action="store_true", help="reuse saved models")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = load_config()
    process = "abm" if args.phase == 1 else "signal"
    cfg["price_process"]["name"] = process
    # Phase 1 needs the variance-reduced analytic reward to train at low lambda;
    # Phase 2 uses the realized reward so the agent feels the noise-risk of holding
    # inventory to time the signal (analytic would hide it -> variance blow-ups).
    cfg["env"]["reward_mode"] = args.reward_mode or ("analytic" if args.phase == 1 else "realized")
    lambdas = args.lambdas or [float(x) for x in cfg["eval"]["frontier_lambdas"]]

    env_cfg = cfg["env"]
    X, N = float(env_cfg["total_shares"]), int(env_cfg["horizon"])
    s0, sigma = float(env_cfg["s0"]), float(env_cfg["sigma_per_step"])
    impact = build_impact(cfg)

    out_dir = Path("results") / f"phase{args.phase}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    # Analytic AC frontier (the reference curve).
    ac_pts = ac_frontier(X, N, lambdas, impact, sigma, s0)
    ac_frontier_xy = [(r.std_bps, r.expected_cost_bps) for r in ac_pts]

    agent_points = []
    rows = []
    representative = lambdas[len(lambdas) // 2]
    twap_point = None

    rmode = cfg["env"]["reward_mode"]
    for lam in lambdas:
        tag = f"{args.algo}_{process}_{rmode}_lam{lam:.0e}"
        model_path = Path("runs") / tag / "model.zip"

        if not args.no_train or not model_path.exists():
            train_agent(cfg, lam, args.timesteps, algo=args.algo,
                        n_envs=args.n_envs, seed=args.seed, tag=tag)

        model = ALGOS[args.algo].load(str(model_path))
        oos = evaluate_oos(model, cfg, lam, n_episodes=args.eval_episodes)

        agent_s = summarize_costs(oos.agent_bps)
        ac_s = summarize_costs(oos.ac_bps)
        twap_s = summarize_costs(oos.twap_bps)
        paired_ac = paired_bootstrap_ci(oos.agent_bps, oos.ac_bps)
        paired_twap = paired_bootstrap_ci(oos.agent_bps, oos.twap_bps)

        agent_points.append(frontier_from_costs("RL", lam, oos.agent_bps))
        if twap_point is None:
            twap_point = (twap_s.std_bps, twap_s.mean_bps)

        rows.append({
            "lambda": lam,
            "agent": str(agent_s), "ac": str(ac_s), "twap": str(twap_s),
            "agent_mean_bps": agent_s.mean_bps, "agent_std_bps": agent_s.std_bps,
            "ac_mean_bps": ac_s.mean_bps, "ac_std_bps": ac_s.std_bps,
            "vs_ac": str(paired_ac), "vs_twap": str(paired_twap),
            "vs_ac_diff_bps": paired_ac.mean_diff_bps,
            "vs_ac_ci": [paired_ac.ci_low_bps, paired_ac.ci_high_bps],
            "vs_ac_significant": paired_ac.significant,
            "win_rate_vs_ac": paired_ac.win_rate,
        })

        # Representative-lambda diagnostic plots.
        if lam == representative:
            plot_trajectory_overlay(
                oos, fig_dir / f"trajectory_lam{lam:.0e}.png",
                title=f"Phase {args.phase}: trajectory (λ={lam:.0e})")
            plot_cost_comparison(
                oos, fig_dir / f"cost_bars_lam{lam:.0e}.png",
                title=f"Phase {args.phase}: OOS cost (λ={lam:.0e}, n={args.eval_episodes})")

    plot_frontier(
        agent_points, ac_frontier_xy, fig_dir / "frontier.png",
        title=f"Phase {args.phase} efficient frontier: RL vs Almgren-Chriss",
        twap_point=twap_point,
    )

    results = {
        "phase": args.phase, "process": process, "lambdas": lambdas,
        "timesteps": args.timesteps, "eval_episodes": args.eval_episodes,
        "rows": rows,
        "agent_frontier": [asdict(p) for p in agent_points],
        "ac_frontier_xy": ac_frontier_xy,
        "twap_point": twap_point,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    # Console summary.
    print("\n" + "=" * 100)
    print(f"PHASE {args.phase} ({process})  -- OOS over {args.eval_episodes} held-out episodes")
    print("=" * 100)
    print(f"{'lambda':>9} | {'RL mean':>9} {'RL std':>9} | {'AC mean':>9} {'AC std':>9} | "
          f"{'RL-AC bps':>10} {'95% CI':>22} {'sig':>4} {'win%':>6}")
    print("-" * 100)
    for r in rows:
        ci = f"[{r['vs_ac_ci'][0]:+.3f},{r['vs_ac_ci'][1]:+.3f}]"
        print(f"{r['lambda']:>9.1e} | {r['agent_mean_bps']:>9.3f} {r['agent_std_bps']:>9.2f} | "
              f"{r['ac_mean_bps']:>9.3f} {r['ac_std_bps']:>9.2f} | {r['vs_ac_diff_bps']:>+10.3f} "
              f"{ci:>22} {'Y' if r['vs_ac_significant'] else 'n':>4} {r['win_rate_vs_ac']*100:>5.1f}%")
    print("=" * 100)
    print(f"figures -> {fig_dir}/   results -> {out_dir}/results.json")


if __name__ == "__main__":
    main()
