"""Human-readable regime summaries from fitted statistics.

HMM state indices are arbitrary. Labels are assigned after fitting from
empirical mean return, volatility, frequency, and duration — never hard-coded
as bull/bear by index.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def average_run_duration(states: np.ndarray, n_regimes: int) -> np.ndarray:
    """Mean consecutive-run length (in steps) for each state."""
    s = np.asarray(states, dtype=int).ravel()
    durations = [[] for _ in range(n_regimes)]
    if len(s) == 0:
        return np.zeros(n_regimes, dtype=np.float64)
    run_len = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            run_len += 1
        else:
            durations[int(s[i - 1])].append(run_len)
            run_len = 1
    durations[int(s[-1])].append(run_len)
    out = np.zeros(n_regimes, dtype=np.float64)
    for k in range(n_regimes):
        out[k] = float(np.mean(durations[k])) if durations[k] else 0.0
    return out


def regime_statistics(
    states: np.ndarray,
    proxy_returns: np.ndarray,
    *,
    n_regimes: int,
    volatilities: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Per-state descriptive stats from a decoded (or filtered) state path.

    ``volatilities`` if provided is the causal rolling-vol feature aligned with
    ``proxy_returns``. Otherwise volatility is the sample std of returns in
    that state.
    """
    s = np.asarray(states, dtype=int).ravel()
    r = np.asarray(proxy_returns, dtype=np.float64).ravel()
    if len(s) != len(r):
        raise ValueError("states and proxy_returns must have the same length")
    if volatilities is not None:
        vol = np.asarray(volatilities, dtype=np.float64).ravel()
        if len(vol) != len(r):
            raise ValueError("volatilities must match proxy_returns length")
    else:
        vol = None
    durations = average_run_duration(s, n_regimes)
    rows: list[dict[str, Any]] = []
    for k in range(n_regimes):
        mask = s == k
        n = int(mask.sum())
        freq = n / len(s) if len(s) else 0.0
        mean_ret = float(r[mask].mean()) if n else 0.0
        if vol is not None and n:
            state_vol = float(vol[mask].mean())
        elif n:
            state_vol = float(np.std(r[mask], ddof=1)) if n > 1 else 0.0
        else:
            state_vol = 0.0
        rows.append(
            {
                "regime": k,
                "mean_return": mean_ret,
                "volatility": state_vol,
                "frequency": freq,
                "count": n,
                "average_duration": float(durations[k]),
            }
        )
    return rows


def interpret_regimes(stats: list[dict[str, Any]]) -> dict[int, str]:
    """Map state index → description using volatility rank (and return as tie-break)."""
    if not stats:
        return {}
    n = len(stats)
    order = sorted(
        range(n),
        key=lambda i: (float(stats[i]["volatility"]), -float(stats[i]["mean_return"])),
    )
    labels: dict[int, str] = {}
    if n == 1:
        labels[stats[0]["regime"]] = "single fitted state"
        return labels
    if n == 2:
        labels[stats[order[0]]["regime"]] = "calm / lower volatility"
        labels[stats[order[1]]["regime"]] = "stressed / higher volatility"
        return labels
    # n >= 3: lowest vol = calm, highest = stressed, middle = normal
    labels[stats[order[0]]["regime"]] = "calm / low volatility"
    labels[stats[order[-1]]["regime"]] = "stressed / high volatility"
    for mid in order[1:-1]:
        labels[stats[mid]["regime"]] = "normal / moderate conditions"
    return labels


def attach_interpretations(stats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy stats rows with an ``interpretation`` field added."""
    labels = interpret_regimes(stats)
    out = []
    for row in stats:
        item = dict(row)
        item["interpretation"] = labels.get(int(row["regime"]), "unlabeled")
        out.append(item)
    return out


def format_regime_table(stats: list[dict[str, Any]]) -> str:
    """Plain-text table for experiment logs."""
    rows = attach_interpretations(stats)
    headers = [
        "Regime",
        "Mean Return",
        "Volatility",
        "Frequency",
        "Avg Duration",
        "Interpretation",
    ]
    lines = [" | ".join(headers), "-|-".join("-" * len(h) for h in headers)]
    for row in rows:
        lines.append(
            " | ".join(
                [
                    str(int(row["regime"])),
                    f"{row['mean_return']:.6f}",
                    f"{row['volatility']:.6f}",
                    f"{row['frequency']:.4f}",
                    f"{row['average_duration']:.2f}",
                    str(row["interpretation"]),
                ]
            )
        )
    return "\n".join(lines)
