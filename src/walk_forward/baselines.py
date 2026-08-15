"""Walk-forward baseline adapters. Train-only estimation; test-only evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.baselines.buy_and_hold import buy_and_hold_policy
from src.baselines.equal_weight import equal_weight_policy
from src.baselines.markowitz import estimate_mu_cov, markowitz_weights
from src.evaluation.backtest import BacktestConfig, BacktestResult, BacktestState, run_backtest
from src.walk_forward.folds import WalkForwardFold


class FrozenMarkowitzPolicy:
    """Rebalance to weights computed from frozen train-only mu/Sigma."""

    def __init__(self, target: np.ndarray, rebalance_frequency: int = 21) -> None:
        self.target = np.asarray(target, dtype=np.float64)
        self.rebalance_frequency = int(rebalance_frequency)

    def __call__(self, state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
        if state.step % self.rebalance_frequency == 0:
            return self.target.copy()
        return drifted_weights.copy()


def estimate_markowitz_from_train(
    train_returns: np.ndarray,
    *,
    risk_aversion: float,
    max_position_size: float,
    trading_days_per_year: int = 252,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mu, cov, weights from train data only."""
    mu, cov = estimate_mu_cov(
        train_returns,
        annualize=True,
        trading_days_per_year=trading_days_per_year,
    )
    weights = markowitz_weights(
        mu,
        cov,
        risk_aversion=risk_aversion,
        max_position_size=max_position_size,
    )
    return mu, cov, weights


def select_risk_aversion(
    train_returns: np.ndarray,
    val_returns: np.ndarray,
    candidates: list[float],
    *,
    max_position_size: float,
    bt_config: BacktestConfig,
    rebalance_frequency: int,
    trading_days_per_year: int = 252,
) -> float:
    """Pick lambda by validation Sharpe. mu/Sigma stay train-only."""
    best_lam = candidates[0]
    best_sharpe = -np.inf
    for lam in candidates:
        _, _, w = estimate_markowitz_from_train(
            train_returns,
            risk_aversion=float(lam),
            max_position_size=max_position_size,
            trading_days_per_year=trading_days_per_year,
        )
        result = run_backtest(
            val_returns,
            FrozenMarkowitzPolicy(w, rebalance_frequency),
            strategy_name="markowitz_val",
            config=bt_config,
        )
        sharpe = float(result.metrics.get("sharpe", -np.inf))
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_lam = float(lam)
    return best_lam


def run_equal_weight_test(test_returns: np.ndarray, bt_config: BacktestConfig) -> BacktestResult:
    return run_backtest(
        test_returns,
        equal_weight_policy,
        strategy_name="equal_weight",
        config=bt_config,
    )


def run_buy_and_hold_test(test_returns: np.ndarray, bt_config: BacktestConfig) -> BacktestResult:
    n = test_returns.shape[1]
    initial = np.full(n, 1.0 / n, dtype=np.float64)
    return run_backtest(
        test_returns,
        buy_and_hold_policy,
        strategy_name="buy_and_hold",
        initial_weights=initial,
        config=bt_config,
    )


def run_markowitz_fold(
    returns: np.ndarray,
    fold: WalkForwardFold,
    config: dict[str, Any],
    bt_config: BacktestConfig,
) -> tuple[BacktestResult, dict[str, Any]]:
    """Fit mu/Sigma on train (optionally pick lambda on val); evaluate on test."""
    mk = config.get("baselines", {}).get("markowitz", {})
    max_pos = float(mk.get("max_position_size", 1.0))
    freq = int(mk.get("rebalance_frequency", 21))
    lam = float(mk.get("risk_aversion", 2.0))
    train = returns[fold.train_slice]
    test = returns[fold.test_slice]
    meta: dict[str, Any] = {"risk_aversion": lam, "selected_on_validation": False}
    wf = config.get("walk_forward") or {}
    if fold.val_slice is not None and wf.get("select_on_validation", False):
        candidates = [float(x) for x in wf.get("markowitz_lambda_grid", [1.0, 2.0, 5.0])]
        lam = select_risk_aversion(
            train,
            returns[fold.val_slice],
            candidates,
            max_position_size=max_pos,
            bt_config=bt_config,
            rebalance_frequency=freq,
            trading_days_per_year=bt_config.trading_days_per_year,
        )
        meta["risk_aversion"] = lam
        meta["selected_on_validation"] = True
    mu, cov, weights = estimate_markowitz_from_train(
        train,
        risk_aversion=lam,
        max_position_size=max_pos,
        trading_days_per_year=bt_config.trading_days_per_year,
    )
    meta["train_mu"] = mu.tolist()
    meta["max_position_size"] = max_pos
    result = run_backtest(
        test,
        FrozenMarkowitzPolicy(weights, freq),
        strategy_name="markowitz",
        config=bt_config,
    )
    return result, meta
