"""Regime YAML helpers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def is_regime_enabled(config: dict[str, Any]) -> bool:
    regime = config.get("regime") or {}
    return bool(regime.get("enabled", False))


def regime_encoding_dim(config: dict[str, Any]) -> int:
    """Extra observation dimensions when regime features are on; 0 when off."""
    if not is_regime_enabled(config):
        return 0
    regime = config.get("regime") or {}
    encoding = str(regime.get("encoding", "onehot")).lower()
    n_regimes = int(regime.get("n_regimes", 3))
    if encoding == "onehot":
        return n_regimes
    if encoding == "index":
        return 1
    raise ValueError(f"Unknown regime encoding: {encoding}")


def overlay_regime_enabled(config: dict[str, Any], enabled: bool = True) -> dict[str, Any]:
    cfg = deepcopy(config)
    regime = cfg.setdefault("regime", {})
    regime["enabled"] = enabled
    return cfg
