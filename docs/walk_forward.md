# Walk-forward out-of-sample evaluation

Walk-forward testing is how this project reports **honest** out-of-sample
performance. A single train/test split, or training on the same years that
are later used for evaluation, overstates what a live allocator would have
known.

Phase 10 does **not** add new portfolio models. It evaluates existing
baselines and RL agents (PPO, SAC, DQN) under a strict chronology.

Target numbers mentioned in earlier project notes (for example 13% CAGR,
1.5 Sharpe, 1.8 Sortino, 15% max drawdown) are **not** acceptance
criteria. Results are whatever the configured experiment produces.

## Why walk-forward is required

Historical ETF data is one realized path. If you fit an HMM, a covariance
matrix, or an RL policy on 2010-2023 and then "test" on 2019-2023, the
test years already influenced the fit.

Walk-forward instead repeats:

1. Choose a **training** window that ends before the test window.
2. Optionally hold out a **validation** window after train and before test
   (hyperparameter selection only).
3. Fit every statistical component on train (and select on validation if
   configured).
4. Freeze those objects.
5. Allocate through the next **unseen** test window.
6. Step the windows forward and repeat.
7. Score performance on the **concatenated test returns only**.

A toy chronology (calendar mode, 5y / 1y / 1y, sliding):

```
Fold 1: train 2010-2014 | validation 2015 | test 2016
Fold 2: train 2011-2015 | validation 2016 | test 2017
```

Exact dates come from the configured year lengths and the dates present in
the panel. Fold metadata is written under `results/walk_forward/`.

## What may be used at a test date

Only information with timestamp **before** the test window may be used to
fit or select:

- PPO / SAC / DQN training
- HMM fit and feature scaling
- covariance and expected-return estimates (Markowitz)
- CVaR history at a decision
- normalization / scaling
- hyperparameter or model selection (validation window only)

The test window may be used as **causal past** once time has reached that
day (filtered HMM state at t uses features up to t; the RL observation at
decision t still uses returns in `[t-L, t)`, never `returns[t]`). Later
folds' test years are not visible to earlier folds.

## Model refitting

`walk_forward.refit_frequency` (default 1) refits every fold. Each fold
gets its own:

- Markowitz μ and Σ from that fold's train window
- HMM (if `fit_hmm` or a regime-aware variant is on) fit on train features
- RL checkpoint trained on the fold train pool, then **frozen** for test

Validation is not mixed into μ/Σ or HMM EM. If
`select_on_validation: true`, Markowitz's risk-aversion λ is chosen by
validation Sharpe; the test window is never used to pick λ.

## HMM

For each fold the Gaussian HMM is fit on **train** causal features
(market return, trailing volatility). Filtered regimes on validation/test
use the train-fitted parameters and a causal forward filter. State indices
are latent labels, not bull/bear ground truth. Train vs test regime
frequencies are stored for reporting only.

If the feature volatility window needs a warmup, that warmup is part of
the train (or prefix) series; we do not steal test returns to warm up a
train-only fit.

## Risk estimators

CVaR penalties inside `PortfolioEnv` use the episode's **already
realized** net returns (`net_return_history` before earning the current
day). Walk-forward evaluation scores wealth through the shared backtest
engine, which does not apply reward-shaping CVaR to wealth. Automated
tests check that CVaR at step t is unchanged if returns after t are
scrambled.

## RL agents

PPO and SAC output **continuous** long-only weights (clipped and
normalized in the environment). DQN outputs an index into a **discrete**
simplex table built from YAML granularity and the position cap — not from
future returns.

All three see the same fold train/validation/test split, the same
transaction costs, and the same evaluation backtest. Risk-aware variants
change the **training reward** (turnover / drawdown / CVaR penalties) and
the position cap; they do not secretly enable extra economic slippage,
so wealth remains comparable unless you turn slippage on for the whole
experiment.

Training data is the historical train window (one path). Optional extra
correlated GBM paths (`walk_forward.synthetic.n_trajectories`) are
generated from YAML GBM parameters with a fold-tagged seed. They do **not**
use test-period ETF returns. Chunked generation in `src/data/gbm.py`
supports 100K+ paths without holding every trajectory in RAM. **Do not
claim 100K trajectories were used unless `n_generated_trajectories` in
the run record is actually 100000 or more.**

## Multi-seed evaluation and aggregation

Deterministic baselines (Equal Weight, Buy & Hold, frozen Markowitz) are
not seed-averaged. They have **one** chronological stitched OOS path
across temporal folds.

RL can use several seeds (default infrastructure: 42, 43, 44). Each seed
gets its **own** stitched OOS path:

```
PPO seed 42:  test 2016 → 2017 → … → 2026
PPO seed 43:  test 2016 → 2017 → … → 2026
PPO seed 44:  test 2016 → 2017 → … → 2026
```

Then CAGR, Sharpe, … are computed **per seed**, and the headline RL
result is **mean ± std across those seed-level metrics**.

Never concatenate different seeds into one wealth or return series
(that is not a valid portfolio trajectory). An 11-fold × 3-seed run has
11 temporal folds and 3 seeds, not 33 folds.

Fold-level rows keep `fold_id` and `seed` separate. Seed-specific JSON
lives at `fold_00X/<strategy>/seed_<k>/metrics.json`.

Do not publish a single lucky seed as "the" RL result. Wealth plots show
one curve per seed (or a predetermined first configured seed, never the
best test seed).

## Experiment modes

| Mode   | Purpose                         | Default scale                                      |
|--------|---------------------------------|----------------------------------------------------|
| smoke  | Pipeline check                  | synthetic, 2 folds, 1 seed, 256 timesteps          |
| pilot  | Real ETF, small                 | 2 calendar folds, 1 seed, short PPO                |
| final  | Honest full comparison          | gated; requires `--confirm-final`                  |

Scripts:

- `python experiments/walk_forward_smoke.py`
- `python experiments/walk_forward_real.py`
- `python experiments/final_experiment.py` (writes a plan; no large train
  unless `--confirm-final`)

Each run prints fold count, seeds, algorithms, timesteps, and estimated
RL workload **before** training.

The experiment matrix is config-driven (`algorithms`, `variants`).
Default final variants are `base` only. Ablation
(`base` / `risk` / `risk_regime`) is opt-in (`--ablation`) so the
combinatorial explosion is not the default.

## Metrics and plots

Shared metrics (`src/evaluation/metrics.py`) on **OOS test returns**:

CAGR, annualized volatility, Sharpe, Sortino, maximum drawdown, Calmar,
historical CVaR, average turnover, total transaction costs, total
slippage, final wealth.

Plots mark fold boundaries on stitched test-day indices:

- cumulative wealth
- drawdown
- rolling Sharpe
- weights
- filtered regime timeline (not ground truth)
- strategy comparison bars

## Limitations

- One historical ETF path; folds are overlapping in calendar time (sliding
  windows share training years). That is intentional for walk-forward, but
  fold metrics are not independent samples.
- Short smoke/pilot training is a **correctness** check, not a performance
  claim.
- Synthetic GBM is not the equity premium. Extra GBM paths increase
  training diversity; they are not additional real-market tests.
- Discrete DQN cannot represent the same action set as PPO/SAC.
- HMM states are statistical, permutation-invariant labels.
- CVaR inside the training env resets with each episode; it is not a
  multi-year rolling live risk book carried from 2010 into 2016.

## Leakage tests

`tests/test_walk_forward.py` mutates test/future returns and checks that
train features, HMM scaling/emissions, Markowitz μ/Σ, CVaR at t, filtered
state at t, and the first-test-day observation are unchanged.
