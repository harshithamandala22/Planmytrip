"""Historical Conditional Value-at-Risk (Expected Shortfall).

Sign convention
---------------
Portfolio returns r_t are simple returns (negative = loss).
Losses are defined as L_t = -r_t (positive = loss magnitude).

VaR_alpha = alpha-quantile of the loss sample
CVaR_alpha = mean of losses that are >= VaR_alpha

So CVaR is a **positive loss magnitude**. A 5% CVaR of 0.03 means the average
loss in the worst 5% of days is 3%.

Look-ahead
----------
Callers must pass only returns already realized before the current decision.
Never include the return that the current action is about to earn.
"""

from __future__ import annotations

import numpy as np


def historical_cvar_loss(
    returns: np.ndarray,
    *,
    confidence_level: float = 0.95,
    min_observations: int = 2,
) -> float | None:
    """Historical CVaR as a positive loss magnitude.

    Returns None when there are fewer than ``min_observations`` (caller should
    apply a zero penalty). Empty or all-NaN input also returns None.
    """
    r = np.asarray(returns, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    if len(r) < min_observations:
        return None
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    losses = -r
    var = float(np.quantile(losses, confidence_level, method="linear"))
    tail = losses[losses >= var]
    if len(tail) == 0:
        return float(max(var, 0.0))
    # Clip at 0: a gain-only tail is not a loss, so CVaR is 0 rather than negative.
    return float(max(np.mean(tail), 0.0))


def rolling_cvar_loss(
    returns: np.ndarray,
    *,
    window: int,
    confidence_level: float = 0.95,
    min_observations: int | None = None,
) -> float | None:
    """CVaR using at most the last ``window`` realized returns (no future data)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    r = np.asarray(returns, dtype=np.float64).ravel()
    if len(r) == 0:
        return None
    history = r[-window:]
    min_obs = min_observations if min_observations is not None else 2
    return historical_cvar_loss(
        history, confidence_level=confidence_level, min_observations=min_obs
    )
