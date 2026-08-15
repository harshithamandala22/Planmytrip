# Baselines and Evaluation Framework

Classical portfolio baselines provide essential benchmarks before evaluating
reinforcement-learning agents. Without them, it is impossible to know whether
an RL policy adds value beyond simple rules or mean-variance optimization.

## Strategies

### Equal Weight

Rebalances to `w_i = 1/N` every period. After asset returns, weights drift;
turnover is measured from drifted weights back to equal weight. Transaction
costs apply on each rebalance.

### Buy and Hold

Invests equally at initialization (`w_i = 1/N`) and never rebalances.
Weights evolve naturally with relative asset performance. Turnover is zero
after the starting allocation.

### Markowitz Mean-Variance

Maximizes `w^T mu - lambda * w^T Sigma w` subject to:

- `sum(w) = 1`
- `w_i >= 0` (long-only)
- optional maximum position size

`mu` and `Sigma` are estimated from a trailing window of **past returns only**
(`returns[t-window : t]` at step `t`). Rebalancing occurs every
`rebalance_frequency` days; on other days the portfolio drifts without trading.

## Mu and Sigma Estimation

`estimate_mu_cov()` computes sample mean and covariance from a provided window.
When `annualize=True`, daily estimates are scaled by 252. Never pass full
historical data including the test period — walk-forward splitting (Phase 10)
will enforce this at the experiment level.

## Transaction Costs

Turnover = `sum(|w_new - w_drifted|)`. Cost = `turnover * (bps / 10_000)`.
Portfolio value updates multiplicatively:

`V_new = V * (1 + r_portfolio) * (1 - txn_cost - slippage)`

This matches `PortfolioEnv` accounting.

## Evaluation Metrics

All strategies share the same net daily return series from the backtest engine.

| Metric | Definition |
|--------|------------|
| CAGR | `(prod(1+r))^(252/T) - 1` |
| Volatility | `std(r) * sqrt(252)` |
| Sharpe | `mean(r - rf/252) / std(r - rf/252) * sqrt(252)` |
| Sortino | Sharpe with downside deviation of negative excess returns |
| Max Drawdown | Peak-to-trough decline of cumulative wealth |
| Calmar | CAGR / max drawdown |
| CVaR | Mean of worst (1-confidence) tail of daily returns |

## Architecture

```
Strategy policy -> target weights -> backtest engine -> metrics + plots
```

Future RL agents plug into `run_backtest()` with a custom weight policy.

## Limitations

- Markowitz uses sample mu/Sigma (estimation error).
- No transaction-cost-aware optimization in Markowitz yet.
- Walk-forward testing not yet enforced (Phase 10).
- CVaR is computed but not yet used in rewards (Phase 8).

No strategy superiority claims should be made without running the experiments.
