# Risk Controls (Phase 8)

This document describes the risk-aware portfolio machinery: position limits,
trading costs, and optional reward shaping. Defaults keep Phases 1–7 behavior
unchanged (`risk_aware: false`, penalties and slippage off).

Risk-aware optimization is preferable to maximizing raw return because a policy
that ignores concentration, trading frictions, drawdowns, and tail losses can
look strong in-sample while producing fragile, expensive, or catastrophic
out-of-sample wealth paths. The environment therefore separates **economic
costs** (which change wealth) from **reward penalties** (which only change what
the agent is trained to maximize).

## Sign conventions

- Portfolio returns \(r_t\) are simple returns (negative means a loss).
- Losses are \(L_t = -r_t\) (positive means a loss magnitude).
- Signed drawdown is \(V_t / \text{running\_max}_t - 1\) (zero at a high,
  negative when underwater).
- Historical CVaR used for penalties is a **non-negative loss magnitude**.

Reporting metrics in `src/evaluation/metrics.py` still describe the worst
return tail as a (typically negative) number. That reporting convention is
unchanged; the penalty CVaR lives in `src/risk/cvar.py`.

## Position constraints

Long-only, fully invested portfolios:

\[
0 \le w_i \le w_{\max}, \qquad \sum_{i=1}^{N} w_i = 1
\]

Default when `risk_aware: true` is \(w_{\max} = 0.25\). If
\(N \cdot w_{\max} < 1\), a feasible book does not exist and the code raises
`ValueError` instead of silently emitting invalid weights.

The same projection is used for PPO and SAC continuous actions. DQN never sees
an invalid discrete allocation: the simplex grid is regenerated under
\(w_{\max}\) and the wrapper rejects any table that violates the cap.

Buy-and-hold is **not** forced through the cap after initialization, because
drift is the point of that baseline. Equal-weight \(1/N\) is feasible whenever
the constraint itself is feasible (\(1/8 = 0.125 \le 0.25\)). Markowitz already
optimizes with a box constraint on weights.

## Turnover

One-way turnover between previous weights \(w_{t-1}\) and the new target
\(w_t\):

\[
\tau_t = \sum_{i=1}^{N} \lvert w_{t,i} - w_{t-1,i} \rvert
\]

## Transaction costs (economic)

Configured in basis points, separate from slippage:

\[
c^{\text{txn}}_t = \tau_t \cdot \frac{b}{10\,000}
\]

This amount is deducted from portfolio wealth.

## Slippage (economic)

Proportional model, **not** folded into the transaction-cost rate:

\[
c^{\text{slip}}_t = \tau_t \cdot s
\]

where \(s\) is a decimal rate (for example \(s = 0.0005\) is 5 bps). Total
trading cost:

\[
c^{\text{trade}}_t = c^{\text{txn}}_t + c^{\text{slip}}_t
\]

Wealth update (unchanged multiplicative accounting):

\[
V_t = V_{t-1}\,(1 + r^{\text{gross}}_t)\,(1 - c^{\text{txn}}_t - c^{\text{slip}}_t)
\]

The additive net return used in the reward is

\[
r^{\text{net}}_t = r^{\text{gross}}_t - c^{\text{txn}}_t - c^{\text{slip}}_t
\]

`info` reports `transaction_cost`, `slippage_cost`, and `total_trading_cost`
separately.

## Drawdown tracking

\[
M_t = \max(V_0,\ldots,V_t)
\]

\[
d_t = \frac{V_t}{M_t} - 1
\]

\[
\text{MDD} = \min_t d_t
\]

`info` exposes `current_drawdown` (signed) and `running_max`. The penalty uses
the magnitude \(\lvert d_t \rvert\) only when \(d_t < 0\). A new high
(\(d_t = 0\)) is not penalized.

## Historical CVaR (penalty utility)

From a rolling window of **already realized** net returns
\(\{r_{t-W},\ldots,r_{t-1}\}\):

\[
\text{VaR}_\alpha = \text{quantile}_\alpha(L)
\]

\[
\text{CVaR}_\alpha = \mathbb{E}\bigl[L \mid L \ge \text{VaR}_\alpha\bigr]
\]

with \(L = -r\). If that expectation is negative (the tail is still a gain),
CVaR is clipped to 0 so it remains a loss magnitude.

If fewer than `min_observations` (default 2) realized returns are available,
CVaR is treated as missing and the penalty is 0.

## Look-ahead prevention

At decision time \(t\):

1. Observation uses returns in \([t-L, t)\), never \(r_t\).
2. CVaR is computed from net returns already stored from previous steps.
   The return that the current action is about to earn is **not** included.
3. After the step, \(r^{\text{net}}_t\) is appended for future CVaR only.

So the CVaR penalty on action \(a_t\) cannot use information from period \(t\).

## Reward shaping vs economic costs

Base economic reward:

\[
R^{\text{econ}}_t = r^{\text{net}}_t
\]

Optional shaping (defaults are 0 / disabled):

\[
R_t = r^{\text{net}}_t
      - \lambda_\tau \tau_t
      - \lambda_d \lvert d_t \rvert_{d_t<0}
      - \lambda_c \,\text{CVaR}_\alpha^{(t-)}
\]

\(\text{CVaR}_\alpha^{(t-)}\) is CVaR from history strictly before \(t\).

Important:

- \(\lambda_\tau, \lambda_d, \lambda_c\) do **not** change \(V_t\).
- Transaction cost and slippage **do** change \(V_t\).
- Reported backtest metrics (CAGR, Sharpe, max drawdown, final value) are
  always computed from wealth after economic costs only.
- Actual transaction cost is not subtracted twice: it is in \(r^{\text{net}}\);
  the turnover penalty is extra shaping.

## Reward decomposition

Every `env.step` `info` dict includes:

| Field | Meaning |
| --- | --- |
| `gross_return` | \(w_{t-1}^\top r_t^{\text{assets}}\) |
| `transaction_cost` | \(c^{\text{txn}}_t\) |
| `slippage_cost` | \(c^{\text{slip}}_t\) |
| `total_trading_cost` | sum of the two costs |
| `net_return` | gross minus both costs |
| `turnover` | \(\tau_t\) |
| `turnover_penalty` | \(\lambda_\tau \tau_t\) |
| `current_drawdown` | signed \(d_t\) |
| `drawdown_penalty` | shaping term |
| `cvar` | positive-loss CVaR from past net returns |
| `cvar_penalty` | \(\lambda_c \times \text{CVaR}\) |
| `reward` | \(R_t\) |

Identity:

\[
R_t = \texttt{net\_return} - \texttt{turnover\_penalty}
        - \texttt{drawdown\_penalty} - \texttt{cvar\_penalty}
\]

## Configuration

See `configs/default.yaml`:

- `environment.transaction_cost_bps` — economic txn cost (always on).
- `risk_aware` / `risk.enabled` — apply `risk.max_position`.
- `risk.slippage`, `risk.turnover_penalty`, `risk.drawdown`, `risk.cvar` —
  independently enabled.

Train PPO/SAC with `--risk-aware` to apply the position cap and save the exact
YAML with the run. Enable individual `risk.*` blocks for reward penalties.
Do not treat smoke/ablation coefficients as tuned production values.

## Why not maximize raw return?

A raw-return objective treats a 20% gain and a 20% loss symmetrically except
through the arithmetic of returns, ignores trading frictions beyond a single
cost number, and has no reason to avoid a 100% bet on one name. Position caps
limit concentration. Slippage makes turnover expensive in wealth. Drawdown and
CVaR penalties teach the policy that path risk and tail losses matter even when
they are not already captured by one-step expected return.
