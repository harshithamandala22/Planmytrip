"""Portfolio drawdown tracking.

Signed drawdown (wealth relative to the running peak):

    running_max_t = max(V_0, ..., V_t)
    drawdown_t    = V_t / running_max_t - 1     # 0 at a high, negative underwater
    max_drawdown  = min_t drawdown_t            # most negative value

The magnitude used for reward penalties is abs(drawdown_t) when drawdown_t < 0,
and 0 at a new high (no penalty for a drawdown of zero).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DrawdownState:
    running_max: float
    current_drawdown: float
    max_drawdown: float

    @property
    def magnitude(self) -> float:
        """Positive drawdown size; 0 at a peak."""
        if self.current_drawdown >= 0:
            return 0.0
        return float(-self.current_drawdown)


def update_drawdown(
    value: float,
    running_max: float,
    max_drawdown: float,
) -> DrawdownState:
    """Update running peak and signed drawdown after a wealth observation."""
    if value <= 0 or running_max <= 0:
        peak = max(running_max, value)
        return DrawdownState(running_max=peak, current_drawdown=0.0, max_drawdown=max_drawdown)
    peak = max(running_max, value)
    dd = value / peak - 1.0
    worst = min(max_drawdown, dd)
    return DrawdownState(running_max=peak, current_drawdown=dd, max_drawdown=worst)
