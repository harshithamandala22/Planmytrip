"""Out-of-sample walk-forward plots. Wealth uses stitched test returns only."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.backtest import BacktestResult
from src.evaluation.metrics import sharpe_ratio


def _mark_folds(ax, boundaries: Sequence[int]) -> None:
    for x in boundaries:
        ax.axvline(x, color="0.6", linestyle="--", linewidth=0.8, alpha=0.8)


def plot_oos_wealth(
    results: Sequence[BacktestResult],
    *,
    boundaries: Sequence[int] | None = None,
    title: str = "Out-of-sample cumulative wealth",
    save_path: Path | str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    for result in results:
        ax.plot(result.values[1:], label=result.strategy_name, linewidth=1.5)
    if boundaries:
        _mark_folds(ax, boundaries)
    ax.set_title(title)
    ax.set_xlabel("OOS trading day (stitched test windows)")
    ax.set_ylabel("Portfolio value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
    return fig


def plot_oos_drawdown(
    results: Sequence[BacktestResult],
    *,
    boundaries: Sequence[int] | None = None,
    title: str = "Out-of-sample drawdown",
    save_path: Path | str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    for result in results:
        wealth = np.cumprod(1.0 + result.returns)
        peak = np.maximum.accumulate(wealth)
        dd = (peak - wealth) / np.maximum(peak, 1e-12)
        ax.plot(dd, label=result.strategy_name, linewidth=1.2)
    if boundaries:
        _mark_folds(ax, boundaries)
    ax.set_title(title)
    ax.set_xlabel("OOS trading day (stitched test windows)")
    ax.set_ylabel("Drawdown")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
    return fig


def plot_oos_rolling_sharpe(
    result: BacktestResult,
    *,
    window: int = 21,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    boundaries: Sequence[int] | None = None,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    returns = result.returns
    rolling = np.full(len(returns), np.nan)
    w = min(window, max(len(returns), 2))
    for t in range(w, len(returns) + 1):
        rolling[t - 1] = sharpe_ratio(
            returns[t - w : t], risk_free_rate, trading_days_per_year
        )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rolling, linewidth=1.2)
    if boundaries:
        _mark_folds(ax, boundaries)
    ax.set_title(title or f"OOS rolling Sharpe ({w}d) - {result.strategy_name}")
    ax.set_xlabel("OOS trading day")
    ax.set_ylabel("Sharpe")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
    return fig


def plot_oos_weights(
    result: BacktestResult,
    *,
    asset_labels: Sequence[str] | None = None,
    boundaries: Sequence[int] | None = None,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    weights = np.array(result.weights[1:] if len(result.weights) == len(result.returns) + 1 else result.weights)
    n_assets = weights.shape[1]
    labels = list(asset_labels) if asset_labels is not None else [f"Asset {i}" for i in range(n_assets)]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(n_assets):
        ax.plot(weights[:, i], label=labels[i], linewidth=1.0)
    if boundaries:
        _mark_folds(ax, boundaries)
    ax.set_title(title or f"OOS portfolio weights - {result.strategy_name}")
    ax.set_xlabel("OOS trading day")
    ax.set_ylabel("Weight")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
    return fig


def plot_regime_timeline(
    states: np.ndarray,
    *,
    boundaries: Sequence[int] | None = None,
    title: str = "OOS filtered HMM states (labels are not ground truth)",
    save_path: Path | str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.step(np.arange(len(states)), states, where="post", linewidth=1.2)
    if boundaries:
        _mark_folds(ax, boundaries)
    ax.set_title(title)
    ax.set_xlabel("OOS trading day")
    ax.set_ylabel("Filtered state")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
    return fig


def plot_strategy_comparison(
    names: Sequence[str],
    values: Sequence[float],
    metric: str = "sharpe",
    *,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(list(names), [float(v) for v in values])
    ax.set_title(title or f"OOS {metric} comparison")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
    return fig


def representative_seed(seeds: Sequence[int]) -> int:
    """Predetermined representative seed: first configured seed, never best test seed."""
    if not seeds:
        raise ValueError("No seeds configured")
    return int(list(seeds)[0])


def save_standard_plots(
    output_dir: Path,
    baseline_stitched: dict[str, BacktestResult],
    *,
    seed_stitched: dict[tuple[str, int], BacktestResult] | None = None,
    boundaries: Sequence[int],
    asset_labels: Sequence[str] | None = None,
    regime_states: np.ndarray | None = None,
    risk_free_rate: float = 0.02,
    configured_seeds: Sequence[int] | None = None,
    headline_comparison: list[tuple[str, float, float]] | None = None,
) -> dict[str, Any]:
    """Save OOS plots. Multi-seed RL is one curve per seed, never concatenated.

    ``headline_comparison`` items are (label, sharpe, cagr) from baseline
    stitched metrics or seed-mean metrics — not from a mixed-seed path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_stitched = seed_stitched or {}
    series: list[BacktestResult] = list(baseline_stitched.values())
    series.extend(seed_stitched.values())
    plot_labels = [r.strategy_name for r in series]
    plot_oos_wealth(
        series,
        boundaries=boundaries,
        title="Out-of-sample cumulative wealth (one path per baseline; one path per RL seed)",
        save_path=output_dir / "oos_wealth.png",
    )
    plot_oos_drawdown(
        series,
        boundaries=boundaries,
        title="Out-of-sample drawdown (one path per baseline; one path per RL seed)",
        save_path=output_dir / "oos_drawdown.png",
    )

    if headline_comparison:
        names = [row[0] for row in headline_comparison]
        plot_strategy_comparison(
            names,
            [row[1] for row in headline_comparison],
            "sharpe",
            title="OOS Sharpe (baselines: stitched path; RL: mean across seeds, not a trajectory)",
            save_path=output_dir / "strategy_comparison_sharpe.png",
        )
        plot_strategy_comparison(
            names,
            [row[2] for row in headline_comparison],
            "cagr",
            title="OOS CAGR (baselines: stitched path; RL: mean across seeds, not a trajectory)",
            save_path=output_dir / "strategy_comparison_cagr.png",
        )
    elif baseline_stitched:
        bnames = list(baseline_stitched.keys())
        plot_strategy_comparison(
            bnames,
            [float(baseline_stitched[n].metrics.get("sharpe", 0.0)) for n in bnames],
            "sharpe",
            save_path=output_dir / "strategy_comparison_sharpe.png",
        )
        plot_strategy_comparison(
            bnames,
            [float(baseline_stitched[n].metrics.get("cagr", 0.0)) for n in bnames],
            "cagr",
            save_path=output_dir / "strategy_comparison_cagr.png",
        )

    detail = None
    detail_label = None
    if seed_stitched:
        seeds_present = sorted({s for (_, s) in seed_stitched})
        pick = representative_seed(configured_seeds if configured_seeds else seeds_present)
        for key in (
            "ppo_risk_regime",
            "ppo_risk",
            "ppo_base",
            "sac_risk_regime",
            "sac_risk",
            "sac_base",
            "dqn_base",
        ):
            if (key, pick) in seed_stitched:
                detail = seed_stitched[(key, pick)]
                detail_label = (
                    f"{key} seed {pick} (first configured seed, not selected by test performance)"
                )
                break
        if detail is None:
            matches = [k for k in seed_stitched if k[1] == pick]
            key = matches[0] if matches else next(iter(seed_stitched))
            detail = seed_stitched[key]
            detail_label = (
                f"{key[0]} seed {key[1]} (predetermined seed, not selected by test performance)"
            )
    elif baseline_stitched:
        key = next(iter(baseline_stitched))
        for pref in ("markowitz", "equal_weight", "buy_and_hold"):
            if pref in baseline_stitched:
                key = pref
                break
        detail = baseline_stitched[key]
        detail_label = key

    if detail is not None:
        plot_oos_rolling_sharpe(
            detail,
            risk_free_rate=risk_free_rate,
            boundaries=boundaries,
            title=f"OOS rolling Sharpe - {detail_label}",
            save_path=output_dir / "oos_rolling_sharpe.png",
        )
        plot_oos_weights(
            detail,
            asset_labels=asset_labels,
            boundaries=boundaries,
            title=f"OOS portfolio weights - {detail_label}",
            save_path=output_dir / "oos_weights.png",
        )
    if regime_states is not None and len(regime_states):
        plot_regime_timeline(
            regime_states,
            boundaries=boundaries,
            save_path=output_dir / "oos_regime_timeline.png",
        )
    return {
        "wealth_drawdown_series": plot_labels,
        "representative_series": detail_label,
        "representative_rule": "first configured seed; never best test seed",
        "seeds_concatenated": False,
    }

