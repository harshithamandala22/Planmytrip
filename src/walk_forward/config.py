"""Walk-forward YAML resolution and experiment modes."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.regime.config import overlay_regime_enabled
from src.risk.config import apply_risk_variant, overlay_risk_aware


MODES = ("smoke", "pilot", "final")


def walk_forward_section(config: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(config.get("walk_forward") or {})


def resolve_mode_config(config: dict[str, Any], mode: str) -> dict[str, Any]:
    """Overlay mode-specific walk_forward settings onto a copy of config."""
    if mode not in MODES:
        raise ValueError(f"Unknown walk-forward mode {mode!r}; expected {MODES}")
    cfg = deepcopy(config)
    wf = cfg.setdefault("walk_forward", {})
    wf["mode"] = mode
    overlay = wf.get(mode) or {}
    for key, value in overlay.items():
        if key in ("ppo", "sac", "dqn", "environment", "regime", "gbm"):
            continue
        wf[key] = value
    if "ppo" in overlay:
        cfg.setdefault("ppo", {}).update(overlay["ppo"])
    if "sac" in overlay:
        cfg.setdefault("sac", {}).update(overlay["sac"])
    if "dqn" in overlay:
        cfg.setdefault("dqn", {}).update(overlay["dqn"])
    if "environment" in overlay:
        cfg.setdefault("environment", {}).update(overlay["environment"])
    if "regime" in overlay:
        cfg.setdefault("regime", {}).update(overlay["regime"])
    if "gbm" in overlay:
        cfg.setdefault("gbm", {}).update(overlay["gbm"])
    return cfg


def apply_variant(config: dict[str, Any], variant: str) -> dict[str, Any]:
    """base | risk | risk_regime. Coefficients come from walk_forward.risk_overlay."""
    variant = variant.lower()
    cfg = deepcopy(config)
    wf = cfg.get("walk_forward") or {}
    overlay = wf.get("risk_overlay") or {}
    if variant == "base":
        cfg["risk_aware"] = False
        if "risk" in cfg:
            cfg["risk"]["enabled"] = False
        if "regime" in cfg:
            cfg["regime"]["enabled"] = False
        return cfg
    if variant not in {"risk", "risk_regime"}:
        raise ValueError(f"Unknown variant {variant!r}")
    cfg = overlay_risk_aware(cfg, True)
    # Reward penalties + position cap. Economic slippage stays at the
    # experiment-wide environment setting so wealth is comparable.
    cfg = apply_risk_variant(
        cfg,
        position=True,
        slippage=bool(overlay.get("enable_slippage", False)),
        turnover_penalty=True,
        drawdown=True,
        cvar=True,
        slippage_rate=overlay.get("slippage_rate", 0.0005),
        turnover_coefficient=overlay.get("turnover_coefficient", 0.05),
        drawdown_coefficient=overlay.get("drawdown_coefficient", 1.0),
        cvar_coefficient=overlay.get("cvar_coefficient", 1.0),
    )
    if variant == "risk_regime":
        cfg = overlay_regime_enabled(cfg, True)
    else:
        if "regime" in cfg:
            cfg["regime"]["enabled"] = False
    return cfg


def estimate_workload(config: dict[str, Any], n_folds: int) -> dict[str, Any]:
    wf = walk_forward_section(config)
    seeds = list(wf.get("seeds") or [config.get("seed", 42)])
    algorithms = list(wf.get("algorithms") or ["equal_weight"])
    variants = list(wf.get("variants") or ["base"])
    rl = [a for a in algorithms if a in {"ppo", "sac", "dqn"}]
    timesteps = {
        "ppo": int(config.get("ppo", {}).get("total_timesteps", 0)) if "ppo" in algorithms else 0,
        "sac": int(config.get("sac", {}).get("total_timesteps", 0)) if "sac" in algorithms else 0,
        "dqn": int(config.get("dqn", {}).get("total_timesteps", 0)) if "dqn" in algorithms else 0,
    }
    rl_steps = 0
    for algo in rl:
        rl_steps += n_folds * len(seeds) * len(variants) * timesteps.get(algo, 0)
    return {
        "mode": wf.get("mode", "smoke"),
        "n_folds": n_folds,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "algorithms": algorithms,
        "variants": variants,
        "timesteps": timesteps,
        "estimated_rl_timesteps": rl_steps,
        "synthetic_trajectories_configured": int(
            wf.get("synthetic", {}).get("n_trajectories", 0)
        ),
        "synthetic_trajectories_used": int(wf.get("synthetic", {}).get("n_used", 0)),
    }


def print_workload(workload: dict[str, Any]) -> None:
    print("Walk-forward experiment summary")
    print(f"  mode:        {workload['mode']}")
    print(f"  folds:       {workload['n_folds']}")
    print(f"  seeds:       {workload['seeds']}")
    print(f"  algorithms:  {workload['algorithms']}")
    print(f"  variants:    {workload['variants']}")
    print(f"  PPO steps:   {workload['timesteps']['ppo']}")
    print(f"  SAC steps:   {workload['timesteps']['sac']}")
    print(f"  DQN steps:   {workload['timesteps']['dqn']}")
    print(f"  estimated RL timesteps (folds x seeds x variants x steps): "
          f"{workload['estimated_rl_timesteps']}")
    print(
        f"  synthetic trajectories configured/used: "
        f"{workload['synthetic_trajectories_configured']}/"
        f"{workload['synthetic_trajectories_used']}"
    )
