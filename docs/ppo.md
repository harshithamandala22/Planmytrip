# PPO Portfolio Agent (Phase 5)

PPO (Proximal Policy Optimization) is an on-policy actor-critic method. In this
project it learns a mapping from market observations to portfolio weights.

This is the first RL agent. It is a clean baseline, not a fully risk-aware
system. CVaR penalties, drawdown penalties, HMM regimes, and walk-forward
testing come later.

## What PPO is doing

The policy network outputs 8 continuous values (one per asset). The environment
clips them to `[0, max_position]`, then normalizes so weights sum to 1.
PPO updates the policy with clipped surrogate advantages so each update stays
close to the previous policy.

Continuous actions are appropriate because portfolio weights are a simplex,
not a small discrete menu. (DQN will need a discrete representation in Phase 7.)

## Observation

```
obs = [lookback × 8 recent daily returns] + [8 current portfolio weights]
```

Lookback defaults to 20 and is set in `configs/default.yaml`.

At time `t` the observation uses only returns in `[t - L, t)`. The return that
will be earned this step, `returns[t]`, is **not** in the observation.

## Action

8-dimensional continuous allocation. After environment processing:

- `0 <= w_i <= max_position`
- `sum(w) = 1`
- long-only, no leverage

## Reward (Phase 5)

```
reward = portfolio_return - transaction_cost - slippage
```

Transaction cost = `turnover × (bps / 10_000)` with
`turnover = sum(|new_weights - previous_weights|)`.

No CVaR, drawdown, or turnover penalty terms are active.

## Temporal order

1. Observe information available up to `t` (past returns, current weights).
2. Choose target weights.
3. Earn `returns[t]` on the **previous** holdings.
4. Pay trading costs for the weight change.
5. Update portfolio value and set the new weights.
6. Advance to `t+1`.

## Training / evaluation split

Synthetic training and evaluation use **different RNG seeds**, so they do not
share GBM paths. Real historical evaluation of PPO is deferred; do not train
on the later comparison period.

Multi-seed training is supported (`ppo.seeds: [42, 43, 44]` and
`python experiments/train_ppo.py --seeds 42,43,44`). Phase 5 does not run a
large sweep.

## Hyperparameters

All PPO hyperparameters live under `ppo:` in `configs/default.yaml`
(learning rate, `n_steps`, batch size, gamma, GAE lambda, clip range,
entropy coefficient, network width, timesteps, seeds). Smoke settings are
under `ppo.smoke` and keep training short.

## Evaluation

`evaluate_ppo()` runs the trained policy through the **same backtest engine**
as Equal Weight, Buy & Hold, and Markowitz, with the same capital, costs,
and metrics (CAGR, vol, Sharpe, Sortino, max drawdown, Calmar, CVaR, turnover).

## Limitations of this initial PPO

- Short synthetic training; not optimized for Sharpe.
- No risk-aware reward shaping.
- Sample mean-variance Markowitz and equal weight may beat a lightly trained PPO.
- One smoke seed is not a research result.
- Observation is only lagged returns + weights (no regimes, vol, drawdown).
- No walk-forward real-data claim yet.

If PPO underperforms Equal Weight on the smoke path, that is expected and
should be reported as-is.
