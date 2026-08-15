"""HMM market-regime detection."""

from src.regime.config import is_regime_enabled, overlay_regime_enabled, regime_encoding_dim
from src.regime.features import (
    build_hmm_features,
    causal_rolling_volatility,
    features_from_asset_returns,
    market_proxy_returns,
)
from src.regime.hmm import (
    MarketRegimeHMM,
    decision_time_onehot,
    hmm_from_config,
    one_hot,
)
from src.regime.interpret import (
    attach_interpretations,
    format_regime_table,
    interpret_regimes,
    regime_statistics,
)
from src.regime.observe import encode_pool, encode_returns, fit_hmm_on_returns, fit_hmm_on_returns_pool

__all__ = [
    "MarketRegimeHMM",
    "attach_interpretations",
    "build_hmm_features",
    "causal_rolling_volatility",
    "decision_time_onehot",
    "encode_pool",
    "encode_returns",
    "features_from_asset_returns",
    "fit_hmm_on_returns",
    "fit_hmm_on_returns_pool",
    "format_regime_table",
    "hmm_from_config",
    "interpret_regimes",
    "is_regime_enabled",
    "market_proxy_returns",
    "one_hot",
    "overlay_regime_enabled",
    "regime_encoding_dim",
    "regime_statistics",
]
