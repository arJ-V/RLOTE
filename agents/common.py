"""Shared helpers: config loading and env construction for train + eval."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from env.execution_env import ExecutionEnv
from env.impact_model import LinearImpactModel
from env.price_process import make_price_process

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config. ``1.0e-6``-style scalars are parsed as floats."""
    path = Path(path) if path is not None else CONFIG_PATH
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return _coerce_numbers(cfg)


def _coerce_numbers(obj: Any) -> Any:
    """YAML 1.1 sometimes reads ``1_000_000`` / ``1.0e-6`` as strings; coerce."""
    if isinstance(obj, dict):
        return {k: _coerce_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_numbers(v) for v in obj]
    if isinstance(obj, str):
        s = obj.replace("_", "")
        try:
            if any(c in s for c in ".eE"):
                return float(s)
            return int(s)
        except ValueError:
            return obj
    return obj


def build_impact(cfg: dict[str, Any]) -> LinearImpactModel:
    ic = cfg["impact"]
    return LinearImpactModel(
        gamma=float(ic["gamma"]),
        eta=float(ic["eta"]),
        epsilon=float(ic["epsilon"]),
        tau=float(ic.get("tau", 1.0)),
    )


def build_price_process(cfg: dict[str, Any], override: dict[str, Any] | None = None):
    pc = dict(cfg["price_process"])
    if override:
        pc.update(override)
    env_cfg = cfg["env"]
    return make_price_process(
        pc["name"],
        s0=float(env_cfg["s0"]),
        sigma_per_step=float(env_cfg["sigma_per_step"]),
        phi=float(pc.get("phi", 0.5)),
        signal_sigma=float(pc.get("signal_sigma", 1.0)),
        beta=float(pc.get("beta", 0.0)),
    )


def make_execution_env(
    cfg: dict[str, Any],
    risk_aversion: float | None = None,
    price_process_override: dict[str, Any] | None = None,
) -> ExecutionEnv:
    """Construct a single ExecutionEnv from a config dict (picklable factory)."""
    env_cfg = cfg["env"]
    impact = build_impact(cfg)
    process = build_price_process(cfg, price_process_override)
    lam = (
        float(risk_aversion)
        if risk_aversion is not None
        else float(cfg["training"]["risk_aversion"])
    )
    return ExecutionEnv(
        total_shares=float(env_cfg["total_shares"]),
        horizon=int(env_cfg["horizon"]),
        price_process=process,
        impact_model=impact,
        risk_aversion=lam,
        reward_mode=str(env_cfg.get("reward_mode", "analytic")),
    )


def env_thunk(cfg: dict[str, Any], risk_aversion: float | None, seed: int):
    """Return a zero-arg callable that builds a seeded env (for SB3 vec envs)."""
    cfg = copy.deepcopy(cfg)

    def _make():
        env = make_execution_env(cfg, risk_aversion=risk_aversion)
        env.reset(seed=seed)
        return env

    return _make
