"""Resolve risk-control settings from config without changing defaults silently.

``risk_aware: false`` (default) keeps Phase 1–7 environment behavior:
max_position from environment.max_position_size (1.0), slippage/penalties off.

Each risk subsection is independently configurable. Enabling ``risk_aware``
applies ``risk.max_position``; it does **not** silently turn on slippage or
reward penalties unless those subsections have ``enabled: true``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def is_risk_aware(config: dict[str, Any]) -> bool:
    if config.get("risk_aware") is True:
        return True
    risk = config.get("risk") or {}
    return bool(risk.get("enabled", False))


def resolve_risk_env_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    """Map YAML risk/environment sections onto PortfolioEnv constructor kwargs."""
    env_cfg = config["environment"]
    risk = config.get("risk") or {}
    aware = is_risk_aware(config)

    max_position = float(env_cfg.get("max_position_size", 1.0))
    pos_cfg = risk.get("position_constraint") or {}
    if aware or pos_cfg.get("enabled", False):
        if "max_position" in risk:
            max_position = float(risk["max_position"])
        elif "max_position" in pos_cfg:
            max_position = float(pos_cfg["max_position"])

    slippage_bps = float(env_cfg.get("slippage_bps", 0.0))
    slip_cfg = risk.get("slippage") or {}
    if slip_cfg.get("enabled", False):
        slippage_bps = float(slip_cfg.get("rate", 0.0)) * 10_000.0

    turnover_penalty = float(env_cfg.get("turnover_penalty", 0.0))
    tp_cfg = risk.get("turnover_penalty") or {}
    if tp_cfg.get("enabled", False):
        turnover_penalty = float(tp_cfg.get("coefficient", 0.0))

    drawdown_penalty = float(env_cfg.get("drawdown_penalty", 0.0))
    dd_cfg = risk.get("drawdown") or {}
    if dd_cfg.get("enabled", False):
        drawdown_penalty = float(dd_cfg.get("penalty_coefficient", 0.0))

    cvar_penalty = float(env_cfg.get("cvar_penalty", 0.0))
    cvar_cfg = risk.get("cvar") or {}
    cvar_window = int(cvar_cfg.get("window", 60))
    cvar_confidence = float(
        cvar_cfg.get("confidence_level", config.get("evaluation", {}).get("confidence_level", 0.95))
    )
    if cvar_cfg.get("enabled", False):
        cvar_penalty = float(cvar_cfg.get("penalty_coefficient", 0.0))

    return {
        "initial_portfolio_value": env_cfg["initial_portfolio_value"],
        "lookback_window": env_cfg["lookback_window"],
        "max_position_size": max_position,
        "transaction_cost_bps": env_cfg["transaction_cost_bps"],
        "slippage_bps": slippage_bps,
        "turnover_penalty": turnover_penalty,
        "drawdown_penalty": drawdown_penalty,
        "cvar_penalty": cvar_penalty,
        "cvar_window": cvar_window,
        "cvar_confidence": cvar_confidence,
        "max_turnover": env_cfg.get("max_turnover"),
    }


def overlay_risk_aware(config: dict[str, Any], enabled: bool = True) -> dict[str, Any]:
    """Copy config with risk_aware set (exact YAML is saved with experiments).

    This applies the position cap from ``risk.max_position``. Slippage and
    reward penalties still follow their own ``enabled`` flags so historical
    Phase 1–7 runs are unchanged unless those knobs are turned on.
    """
    cfg = deepcopy(config)
    cfg["risk_aware"] = enabled
    risk = cfg.setdefault("risk", {})
    risk["enabled"] = enabled
    pos = risk.setdefault("position_constraint", {})
    pos["enabled"] = enabled
    return cfg


def apply_risk_variant(
    config: dict[str, Any],
    *,
    position: bool = False,
    slippage: bool = False,
    turnover_penalty: bool = False,
    drawdown: bool = False,
    cvar: bool = False,
    slippage_rate: float | None = None,
    turnover_coefficient: float | None = None,
    drawdown_coefficient: float | None = None,
    cvar_coefficient: float | None = None,
) -> dict[str, Any]:
    """Copy config with selected Phase 8 components enabled independently."""
    cfg = deepcopy(config)
    risk = cfg.setdefault("risk", {})
    cfg["risk_aware"] = bool(position)
    risk["enabled"] = bool(position)
    risk.setdefault("position_constraint", {})["enabled"] = bool(position)

    slip = risk.setdefault("slippage", {})
    slip["enabled"] = slippage
    if slippage and slippage_rate is not None:
        slip["rate"] = float(slippage_rate)

    tp = risk.setdefault("turnover_penalty", {})
    tp["enabled"] = turnover_penalty
    if turnover_penalty and turnover_coefficient is not None:
        tp["coefficient"] = float(turnover_coefficient)

    dd = risk.setdefault("drawdown", {})
    dd["enabled"] = drawdown
    if drawdown and drawdown_coefficient is not None:
        dd["penalty_coefficient"] = float(drawdown_coefficient)

    cv = risk.setdefault("cvar", {})
    cv["enabled"] = cvar
    if cvar and cvar_coefficient is not None:
        cv["penalty_coefficient"] = float(cvar_coefficient)
    return cfg
