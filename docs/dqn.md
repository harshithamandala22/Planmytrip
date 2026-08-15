# DQN Portfolio Agent (Phase 7)

DQN (Deep Q-Network) learns a Q-value for each **discrete** action. Portfolio
weights are naturally **continuous** (any point on the simplex). This phase
does **not** pretend DQN can output arbitrary weights.

Instead, each DQN action is an index into a finite table of valid allocations.
The existing `PortfolioEnv` still does accounting; a wrapper only translates
index → weight vector.

This is a comparative algorithm, not the most natural fit for continuous
allocation. PPO and SAC remain the continuous-action methods.

## Why discrete actions

Standard DQN's action space is `Discrete(n)`. A Q-network outputs n values.
There is no principled way to map that to every point on `{w : w_i ≥ 0, Σ w = 1}`.
Using DQN "as if" it produced continuous weights would be incorrect.

## How the allocation table is built

Weights live on a coarse grid:

```
w_i = k_i × granularity
k_i ∈ {0, 1, …},  Σ k_i = 1 / granularity
0 ≤ w_i ≤ max_position_size
```

Example: 8 assets, granularity **0.25** → 4 units to distribute.
Unconstrained count is stars-and-bars `C(4 + 8 - 1, 4) = 330`.

Finer grids explode:

| Granularity | Units | 8-asset count (uncapped) |
|---|---|---|
| 0.50 | 2 | 36 |
| 0.25 | 4 | 330 |
| 0.10 | 10 | 19,448 |

`max_actions` (default 64) deterministically subsamples so training stays
cheap. **Tradeoff:** smaller table → coarser policies and faster DQN; larger
table → finer allocations and a harder Q-learning problem.

Equal weight `1/N` is always action 0, even when it is off-grid (1/8 = 0.125
is not a multiple of 0.25).

## Wrapper

```
Discrete action index
    → predefined weight vector
    → PortfolioEnv.step(weights)
    → same turnover, costs, reward as PPO/SAC
```

`PortfolioEnv` is unchanged (still continuous). Observation is identical:
lookback returns + current weights. Reward is still net return after costs.

## Not an apples-to-apples comparison

| | PPO / SAC | DQN |
|---|---|---|
| Action | Any point on the simplex | One of K predefined vectors |
| Capacity | Continuous rebalancing | Snap to the nearest table row |
| Role | Natural for weights | Included for algorithm comparison |

If DQN underperforms, part of the gap may be the restricted action set, not
just the optimizer.

## Training

```powershell
python experiments/smoke_dqn.py
python experiments/train_dqn.py --seeds 42 43 44
python experiments/compare_rl.py
```

Hyperparameters live under `dqn:` in `configs/default.yaml`. Checkpoints save
`dqn_model.zip` **and** `action_table.npy` (the table must match at eval time).

## Limitations

- Cannot represent allocations off the grid (except the forced equal-weight row).
- Large `K` makes exploration harder; small `K` is a crude policy class.
- Short smoke training is a wiring test, not a ranking vs PPO/SAC.
- No CVaR/drawdown/HMM/walk-forward yet.
