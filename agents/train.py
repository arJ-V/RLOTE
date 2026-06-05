"""Stable-Baselines3 training entrypoint, fully driven by ``config.yaml``.

Examples
--------
    python -m agents.train                                  # use config defaults
    python -m agents.train --risk-aversion 1e-6 --timesteps 400000
    python -m agents.train --price-process signal           # Phase 2 edge
    python -m agents.train --tag phase1_lam1e-6

Artifacts are written under ``runs/<tag>/``: the model, VecNormalize stats are
not used (observations are already normalized), plus a copy of the resolved
config for reproducibility.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from agents.common import env_thunk, load_config

ALGOS = {"ppo": PPO, "sac": SAC}


def _tb_available() -> bool:
    try:
        import tensorboard  # noqa: F401
        return True
    except Exception:
        return False


def build_model(algo: str, venv, cfg_train: dict, seed: int, log_dir: Path):
    policy_kwargs = dict(cfg_train.get("policy_kwargs") or {})
    common = dict(
        policy="MlpPolicy",
        env=venv,
        gamma=float(cfg_train.get("gamma", 1.0)),
        learning_rate=float(cfg_train.get("learning_rate", 3e-4)),
        seed=seed,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=str(log_dir / "tb") if _tb_available() else None,
    )
    if algo == "ppo":
        return PPO(
            n_steps=int(cfg_train.get("n_steps", 512)),
            batch_size=int(cfg_train.get("batch_size", 1024)),
            n_epochs=int(cfg_train.get("n_epochs", 10)),
            gae_lambda=float(cfg_train.get("gae_lambda", 0.95)),
            clip_range=float(cfg_train.get("clip_range", 0.2)),
            ent_coef=float(cfg_train.get("ent_coef", 0.0)),
            **common,
        )
    if algo == "sac":
        return SAC(buffer_size=200_000, batch_size=256, train_freq=1, **common)
    raise ValueError(f"Unknown algo {algo!r}")


def train_agent(
    cfg: dict,
    risk_aversion: float,
    timesteps: int,
    *,
    algo: str = "ppo",
    n_envs: int = 8,
    seed: int = 0,
    tag: str | None = None,
) -> Path:
    """Train one agent and return the path to the saved model.

    Reusable from scripts (e.g. the frontier sweep) as well as the CLI.
    """
    algo = algo.lower()
    tag = tag or f"{algo}_{cfg['price_process']['name']}_lam{risk_aversion:.0e}"
    log_dir = Path("runs") / tag
    log_dir.mkdir(parents=True, exist_ok=True)

    # Distinct seed per env so the parallel workers explore different price paths.
    venv = SubprocVecEnv(
        [env_thunk(cfg, risk_aversion, seed=seed + 1000 * i) for i in range(n_envs)]
    )
    venv = VecMonitor(venv)
    if bool(cfg["training"].get("norm_reward", False)):
        # Only reward is normalized; observations are already in [-1, 1]. Eval reads
        # implementation shortfall from info (raw env), so no stats need restoring.
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True,
                            gamma=float(cfg["training"].get("gamma", 1.0)))
    model = build_model(algo, venv, cfg["training"], seed, log_dir)

    ckpt = CheckpointCallback(
        save_freq=max(1, timesteps // (n_envs * 5)),
        save_path=str(log_dir / "checkpoints"),
        name_prefix="model",
    )
    resolved = {
        "tag": tag, "algo": algo, "risk_aversion": risk_aversion,
        "timesteps": timesteps, "n_envs": n_envs, "seed": seed,
        "price_process": cfg["price_process"]["name"], "config": cfg,
    }
    (log_dir / "run_config.json").write_text(json.dumps(resolved, indent=2, default=str))

    print(f"[train] tag={tag} algo={algo} lambda={risk_aversion:.1e} "
          f"steps={timesteps} n_envs={n_envs} process={cfg['price_process']['name']}")
    model.learn(total_timesteps=timesteps, callback=ckpt, progress_bar=False)

    model_path = log_dir / "model.zip"
    model.save(str(model_path))
    venv.close()
    print(f"[train] saved -> {model_path}")
    return model_path


def main() -> None:
    p = argparse.ArgumentParser(description="Train an RL execution agent.")
    p.add_argument("--config", default=None)
    p.add_argument("--risk-aversion", type=float, default=None)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--algo", default=None, choices=list(ALGOS))
    p.add_argument("--price-process", default=None, choices=["abm", "signal"])
    p.add_argument("--n-envs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default=None, help="run name under runs/")
    args = p.parse_args()

    cfg = load_config(args.config)
    ct = cfg["training"]
    if args.price_process:
        cfg["price_process"]["name"] = args.price_process
    algo = (args.algo or ct.get("algo", "ppo")).lower()
    risk_aversion = args.risk_aversion if args.risk_aversion is not None else float(ct["risk_aversion"])
    timesteps = args.timesteps or int(ct["total_timesteps"])
    n_envs = args.n_envs or int(ct.get("n_envs", 8))
    seed = args.seed if args.seed is not None else int(ct.get("seed", 0))

    train_agent(cfg, risk_aversion, timesteps, algo=algo, n_envs=n_envs,
                seed=seed, tag=args.tag)


if __name__ == "__main__":
    main()
