# HMM Market Regimes (Phase 9)

This phase adds a Hidden Markov Model that infers **latent statistical
states** from observable market features, and optionally appends those
states to the RL observation. It does **not** claim that the states are
the “true” economy, or that using them improves portfolio performance.

## What an HMM is

An HMM assumes two layers:

1. **Latent states** \(z_t \in \{0,\ldots,K-1\}\) that you do not observe.
   They follow a Markov chain: tomorrow’s state depends on today’s state
   through a transition matrix \(A_{ij} = P(z_{t+1}=j \mid z_t=i)\).
2. **Observations** \(x_t\) that you do see. Given the current state,
   \(x_t\) is drawn from a Gaussian: \(x_t \mid z_t = k \sim \mathcal{N}(\mu_k, \Sigma_k)\).

Fitting estimates \(\mu_k\), \(\Sigma_k\), \(A\), and the starting
distribution from a **training** feature sequence. Prediction infers a
state path (or probabilities) for a sequence you pass in.

## What a “market regime” means here

A regime is one of those latent states. After fitting we **interpret**
states from their statistics (mean return, volatility, frequency,
duration). Typical reading for \(K=3\):

- lowest fitted volatility → calm / low volatility
- highest → stressed / high volatility
- the rest → normal / moderate

Those labels are for reporting only. **State index 0 is not “bull”.**
HMM labels are arbitrary permutations of the same model.

## Observable features

Default \(x_t = (\text{market return}_t,\; \text{rolling vol}_t)\):

- Real data: market return = SPY (configurable ticker).
- Synthetic data: equal-weight average across simulated assets.

Rolling volatility is **causal**. At time \(t\):

\[
\sigma_t = \mathrm{std}(r_{t-W+1},\ldots,r_t)
\]

The window is trailing, not centered. Future returns \(r_{t+1}, r_{t+2},\ldots\)
do not enter \(\sigma_t\). After a short warmup the series has no NaNs.

Features are standardized with **training** mean and standard deviation
before they are fed to the HMM. Evaluation data is transformed with those
same training moments.

## Fitting vs prediction

```
training features  →  fit(HMM)
held-out features  →  filter / predict   (do not refit)
```

Never fit on the evaluation period. Phase 10 will repeat this inside
each walk-forward window.

Two decoders:

- **Filter** (used for RL and the reported experiments):  
  \(P(z_t \mid x_0,\ldots,x_t)\). Causal. Future rows of the sequence
  cannot change past filtered states.
- **Viterbi / smoothed** `predict` / `predict_proba`: use the whole
  **provided** array. Do not pass future rows if you want a causal path.

## Look-ahead prevention

1. Features at \(t\) use returns up to \(t\) only.
2. The HMM is fitted on the training split only.
3. Filtering at \(t\) uses \(x_0,\ldots,x_t\) only.
4. The RL observation at decision time \(t\) uses a **lagged** one-hot:
   the filtered state from \(x_0,\ldots,x_{t-1}\).  
   `returns[t]` is not in the observation (same rule as the return
   lookback window).

One-hot example for \(K=3\):

\[
z=0 \mapsto [1,0,0],\quad z=1 \mapsto [0,1,0],\quad z=2 \mapsto [0,0,1]
\]

When `regime.enabled: false` (default), the observation is unchanged:
`lookback × n_assets` returns + current weights.

## Limitations on stationary GBM

The synthetic generator is correlated geometric Brownian motion with
**constant** drifts and volatilities. There is no designed calm/stress
switch. An HMM can still assign labels — Gaussians can always be
clustered — but those labels are not “recovered regimes.” The synthetic
experiment is a pipeline check, not a recovery test.

Real ETF paths can exhibit volatility clustering that an HMM may
summarize. That is still a statistical description, not proof of a
three-state economy.

## Config

See `configs/default.yaml` → `regime`. Enable observations with
`regime.enabled: true` (or `overlay_regime_enabled`). PPO/SAC/DQN share
the same `PortfolioEnv` observation, so DQN is compatible without a
separate action encoding.

Do not tune the HMM to maximize portfolio returns in this phase.
