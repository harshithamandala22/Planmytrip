# SAC Portfolio Agent (Phase 6)

Soft Actor-Critic (SAC) is an off-policy actor-critic algorithm that maximizes
expected return plus policy entropy. The extra entropy term encourages
exploration of the continuous allocation simplex.

This phase uses the **same** environment, observation, action, and reward as
PPO so the two algorithms can be compared fairly. No CVaR, drawdown, HMM, or
walk-forward evaluation is included yet.

## Why SAC for portfolio weights

Portfolio weights are continuous and live on a simplex after environment
normalization. SAC is designed for continuous control: a stochastic Gaussian
actor, twin Q-critics, and a replay buffer. That fits 8-dimensional
allocations better than a discrete-action method (DQN is Phase 7).

## PPO vs SAC (high level)

| | PPO | SAC |
|---|---|---|
| Data | On-policy (fresh rollouts) | Off-policy (replay buffer) |
| Update | Clipped policy gradient | Entropy-regularized Q-learning + actor |
| Exploration | Action noise / entropy bonus (optional) | Explicit entropy temperature (`ent_coef: auto`) |
| Sample efficiency | Typically lower | Typically higher, given enough buffer |

Neither algorithm is assumed better here. Ranking requires experiments, not
architecture.

## Observation

Identical to PPO:

```
obs = [lookback × 8 recent daily returns] + [8 current portfolio weights]
```

At time `t`, only returns in `[t - L, t)` are visible. `returns[t]` is realized
after the action.

## Action

8 continuous values. `PortfolioEnv` clips to `[0, max_position]` and
normalizes so `sum(w) = 1`. SAC does not implement accounting itself.

## Reward

```
reward = portfolio_return - transaction_cost - slippage
```

Same Phase 5 definition. Risk-aware penalties are later phases.

## Training configuration

All SAC hyperparameters live under `sac:` in `configs/default.yaml`:

- `learning_rate`, `buffer_size`, `learning_starts`, `batch_size`
- `gamma`, `tau`, `train_freq`, `gradient_steps`
- `ent_coef` (`auto` = automatic temperature)
- `net_arch`, `total_timesteps`, `seeds`

Smoke settings are under `sac.smoke`. Train and eval GBM paths use **different
seeds**.

```powershell
python experiments/train_sac.py --smoke
python experiments/train_sac.py --seeds 42 43 44
```

Checkpoints: `results/sac/seed_<seed>/sac_model.zip` plus `run_config.yaml`
and `episode_rewards.npy`.

## Evaluation

`evaluate_sac()` uses the shared backtest engine (same capital, costs, and
metrics as Equal Weight, Buy & Hold, Markowitz, and PPO).

```powershell
python experiments/compare_rl.py
```

loads existing PPO/SAC smoke checkpoints; it does not retrain.

## Limitations

- Short smoke training is a pipeline check, not a performance result.
- Automatic entropy tuning can produce high turnover early in training.
- No risk-aware reward or regime features yet.
- No walk-forward real-data claim.
- Do not rank SAC vs PPO from a single short seed.
