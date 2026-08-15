"""Correlated multi-asset Geometric Brownian Motion (GBM) simulator.

Why synthetic data?
    RL agents need large amounts of diverse market paths for training. Historical
    data is limited to a single realized path; synthetic GBM generates unlimited
    scenarios under controlled assumptions.

Why correlated GBM?
    Independent GBM ignores cross-asset dependence (e.g., equities moving
    together, bonds hedging equities). Correlated shocks produce more realistic
    portfolio dynamics and diversification behavior.

Model
-----
    dS_i / S_i = mu_i dt + sigma_i dW_i

    where Brownian increments share correlation structure rho_ij = Cor(dW_i, dW_j).

    We draw independent standard normals Z ~ N(0, I) and apply the Cholesky
    factor L of the correlation matrix:

        epsilon = L @ Z,    Cov(epsilon) = Correlation matrix

    Daily log-return discretization (dt = 1/252):

        log(1 + r_i) = (mu_i - 0.5 sigma_i^2) dt + sigma_i sqrt(dt) epsilon_i

Parameters
----------
    mu (expected_returns): Annualized drift of each asset (decimal, e.g. 0.08 = 8%).
    sigma (volatilities):  Annualized volatility of each asset (decimal).
    correlation_matrix:    Asset return-shock correlations; must be symmetric,
                           unit diagonal, and positive definite for Cholesky.
    initial_prices:        Starting price S_0 for each asset.

Reproducibility
---------------
    Pass an explicit ``numpy.random.Generator`` (created with a fixed seed).
    Identical seed + configuration yields identical paths; different seeds
    produce different paths. Do not rely on global NumPy RNG state.

Memory safety
-------------
    ``generate_trajectories(..., chunk_size=k)`` yields chunks of at most k
    trajectories instead of allocating (n_trajectories, T, n_assets) at once.
    Use chunk_size for 100K+ trajectory generation in experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generator, Iterator

import numpy as np

from src.regime.features import features_from_asset_returns
from src.regime.hmm import MarketRegimeHMM, hmm_from_config


@dataclass
class GBMParameters:
    """Validated GBM simulation parameters."""

    expected_returns: np.ndarray
    volatilities: np.ndarray
    correlation_matrix: np.ndarray | None
    initial_prices: np.ndarray
    trajectory_length: int
    dt: float
    n_assets: int
    cholesky_factor: np.ndarray | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any], seed: int | None = None) -> GBMParameters:
        """Build parameters from a config dict (expects ``gbm`` section)."""
        gbm = config.get("gbm", config)
        n_assets = gbm.get("n_assets", len(gbm["expected_returns"]))
        mu = np.array(gbm["expected_returns"], dtype=np.float64)
        sigma = np.array(gbm["volatilities"], dtype=np.float64)
        initial = gbm.get("initial_prices")
        initial_prices = (
            np.full(n_assets, float(initial), dtype=np.float64)
            if isinstance(initial, (int, float))
            else np.array(initial, dtype=np.float64)
        )
        corr_raw = gbm.get("correlation_matrix")
        correlation = None if corr_raw is None else np.array(corr_raw, dtype=np.float64)
        return cls(
            expected_returns=mu,
            volatilities=sigma,
            correlation_matrix=correlation,
            initial_prices=initial_prices,
            trajectory_length=int(gbm["trajectory_length"]),
            dt=float(gbm["dt"]),
            n_assets=n_assets,
        ).validate()

    def validate(self) -> GBMParameters:
        """Validate parameters and precompute Cholesky factor if needed."""
        validate_gbm_params(self.expected_returns, self.volatilities, self.n_assets)
        if len(self.initial_prices) != self.n_assets:
            raise ValueError(
                f"initial_prices length {len(self.initial_prices)} != n_assets {self.n_assets}"
            )
        if np.any(self.initial_prices <= 0):
            raise ValueError("All initial prices must be positive")
        if self.correlation_matrix is None:
            self.cholesky_factor = None
        else:
            corr = validate_correlation_matrix(self.correlation_matrix, self.n_assets)
            self.correlation_matrix = corr
            self.cholesky_factor = cholesky_factor(corr)
        return self


def validate_gbm_params(
    expected_returns: np.ndarray,
    volatilities: np.ndarray,
    n_assets: int,
) -> None:
    """Validate GBM drift and volatility arrays."""
    if len(expected_returns) != n_assets:
        raise ValueError(
            f"expected_returns length {len(expected_returns)} != n_assets {n_assets}"
        )
    if len(volatilities) != n_assets:
        raise ValueError(
            f"volatilities length {len(volatilities)} != n_assets {n_assets}"
        )
    if np.any(volatilities <= 0):
        raise ValueError("All volatilities must be positive")


def validate_correlation_matrix(corr: np.ndarray, n_assets: int) -> np.ndarray:
    """Validate a correlation matrix for simulation.

    Requirements: square, symmetric, unit diagonal, entries in [-1, 1],
    positive definite (Cholesky must succeed).
    """
    corr = np.asarray(corr, dtype=np.float64)
    if corr.shape != (n_assets, n_assets):
        raise ValueError(
            f"correlation_matrix shape {corr.shape} != ({n_assets}, {n_assets})"
        )
    if not np.allclose(corr, corr.T, atol=1e-8):
        raise ValueError("Correlation matrix must be symmetric")
    if not np.allclose(np.diag(corr), 1.0, atol=1e-8):
        raise ValueError("Correlation matrix diagonal must equal 1")
    if np.any((corr < -1.0) | (corr > 1.0)):
        raise ValueError("Correlation entries must lie in [-1, 1]")
    try:
        np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        min_eig = float(np.min(np.linalg.eigvalsh(corr)))
        raise ValueError(
            "Correlation matrix is not positive definite "
            f"(minimum eigenvalue {min_eig:.6f}); Cholesky decomposition failed"
        ) from None
    return corr


def cholesky_factor(corr: np.ndarray) -> np.ndarray:
    """Return lower-triangular Cholesky factor L with L @ L.T = corr."""
    corr = validate_correlation_matrix(corr, corr.shape[0])
    return np.linalg.cholesky(corr)


def _correlated_shocks(
    n_assets: int,
    chol: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one vector of correlated standard-normal shocks."""
    z = rng.standard_normal(n_assets)
    if chol is None:
        return z
    return chol @ z


def gbm_daily_returns(
    mu: np.ndarray,
    sigma: np.ndarray,
    dt: float,
    rng: np.random.Generator,
    *,
    chol: np.ndarray | None = None,
) -> np.ndarray:
    """Generate one day of simple returns for n_assets under GBM.

    With ``chol=None``, shocks are independent (Phase 1 backward compatibility).
    With ``chol=L`` (Cholesky of correlation matrix), shocks are correlated.
    """
    n_assets = len(mu)
    epsilon = _correlated_shocks(n_assets, chol, rng)
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * epsilon
    log_returns = drift + diffusion
    return np.exp(log_returns) - 1.0


def generate_trajectory(
    expected_returns: np.ndarray,
    volatilities: np.ndarray,
    trajectory_length: int,
    dt: float,
    rng: np.random.Generator,
    *,
    correlation_matrix: np.ndarray | None = None,
    chol: np.ndarray | None = None,
) -> np.ndarray:
    """Generate a single trajectory of daily simple returns.

    Returns
    -------
    ndarray of shape (trajectory_length, n_assets)
    """
    n_assets = len(expected_returns)
    validate_gbm_params(expected_returns, volatilities, n_assets)

    if chol is None and correlation_matrix is not None:
        chol = cholesky_factor(correlation_matrix)
    elif correlation_matrix is not None and chol is not None:
        validate_correlation_matrix(correlation_matrix, n_assets)

    returns = np.empty((trajectory_length, n_assets), dtype=np.float64)
    for t in range(trajectory_length):
        returns[t] = gbm_daily_returns(
            expected_returns, volatilities, dt, rng, chol=chol
        )
    return returns


def generate_trajectories(
    expected_returns: np.ndarray,
    volatilities: np.ndarray,
    n_trajectories: int,
    trajectory_length: int,
    dt: float,
    rng: np.random.Generator,
    chunk_size: int | None = None,
    *,
    correlation_matrix: np.ndarray | None = None,
    chol: np.ndarray | None = None,
) -> np.ndarray | Generator[np.ndarray, None, None]:
    """Generate multiple GBM return trajectories.

    If ``chunk_size`` is None, returns dense array
    (n_trajectories, trajectory_length, n_assets).

    Otherwise yields chunks of shape (chunk_size, trajectory_length, n_assets).
    """
    n_assets = len(expected_returns)
    validate_gbm_params(expected_returns, volatilities, n_assets)

    if chol is None and correlation_matrix is not None:
        chol = cholesky_factor(correlation_matrix)

    def _one_trajectory() -> np.ndarray:
        return generate_trajectory(
            expected_returns,
            volatilities,
            trajectory_length,
            dt,
            rng,
            chol=chol,
        )

    if chunk_size is None:
        trajectories = np.empty(
            (n_trajectories, trajectory_length, n_assets), dtype=np.float64
        )
        for i in range(n_trajectories):
            trajectories[i] = _one_trajectory()
        return trajectories

    def _chunked() -> Iterator[np.ndarray]:
        remaining = n_trajectories
        while remaining > 0:
            current_chunk = min(chunk_size, remaining)
            chunk = np.empty(
                (current_chunk, trajectory_length, n_assets), dtype=np.float64
            )
            for i in range(current_chunk):
                chunk[i] = _one_trajectory()
            remaining -= current_chunk
            yield chunk

    return _chunked()


@dataclass
class RegimeAwareSimulator:
    """Train-only regime-conditioned synthetic return simulator."""

    n_regimes: int
    transition_matrix: np.ndarray
    regime_means: np.ndarray
    regime_volatilities: np.ndarray
    regime_covariances: np.ndarray
    startprob: np.ndarray
    regime_labels: list[str]
    n_assets: int
    metadata: dict[str, Any]

    def validate(self) -> "RegimeAwareSimulator":
        if self.transition_matrix.shape != (self.n_regimes, self.n_regimes):
            raise ValueError("transition_matrix must have shape (n_regimes, n_regimes)")
        if self.regime_means.shape[0] != self.n_regimes:
            raise ValueError("regime_means must have one row per regime")
        if self.regime_covariances.shape[0] != self.n_regimes:
            raise ValueError("regime_covariances must have one matrix per regime")
        if self.n_assets != self.regime_means.shape[1]:
            raise ValueError("regime_means width must match n_assets")
        if self.startprob.shape != (self.n_regimes,):
            raise ValueError("startprob must have length n_regimes")
        trans = np.asarray(self.transition_matrix, dtype=np.float64)
        if not np.allclose(trans.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("Each transition row must sum to 1")
        cov = np.asarray(self.regime_covariances, dtype=np.float64)
        for i in range(self.n_regimes):
            mat = np.asarray(cov[i], dtype=np.float64)
            if mat.shape != (self.n_assets, self.n_assets):
                raise ValueError(f"regime {i} covariance has shape {mat.shape}, expected ({self.n_assets}, {self.n_assets})")
            if not np.all(np.isfinite(mat)):
                raise ValueError(f"regime {i} covariance contains NaN/Inf")
            sym = 0.5 * (mat + mat.T)
            eigmin = float(np.min(np.linalg.eigvalsh(sym)))
            if eigmin <= 0.0:
                eps = 1e-8
                while True:
                    padded = sym + eps * np.eye(self.n_assets, dtype=np.float64)
                    eigmin = float(np.min(np.linalg.eigvalsh(padded)))
                    if eigmin > 0.0:
                        self.regime_covariances[i] = padded
                        break
                    eps *= 10.0
                    if eps > 1e-2:
                        raise ValueError(f"regime {i} covariance is not positive definite")
            else:
                self.regime_covariances[i] = sym
        return self

    def sample_trajectory(
        self,
        trajectory_length: int,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample a single regime-conditioned trajectory of asset returns."""
        if trajectory_length <= 0:
            raise ValueError("trajectory_length must be positive")
        out = np.empty((trajectory_length, self.n_assets), dtype=np.float64)
        current = int(rng.choice(self.n_regimes, p=self.startprob))
        for t in range(trajectory_length):
            mean = np.asarray(self.regime_means[current], dtype=np.float64)
            cov = np.asarray(self.regime_covariances[current], dtype=np.float64)
            cov = 0.5 * (cov + cov.T)
            cov = cov + 1e-8 * np.eye(self.n_assets, dtype=np.float64)
            out[t] = rng.multivariate_normal(mean, cov)
            if t < trajectory_length - 1:
                current = int(rng.choice(self.n_regimes, p=self.transition_matrix[current]))
        return out


def _safe_regime_matrix(regime_returns: np.ndarray, *, fallback: np.ndarray) -> np.ndarray:
    r = np.asarray(regime_returns, dtype=np.float64)
    if r.size == 0:
        return np.asarray(fallback, dtype=np.float64).copy()
    if r.ndim == 1:
        r = r.reshape(1, -1)
    if r.shape[0] == 1:
        cov = np.cov(r.T, ddof=0)
        cov = np.asarray(cov, dtype=np.float64)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        return np.atleast_2d(cov) + 1e-6 * np.eye(r.shape[1], dtype=np.float64)
    cov = np.cov(r.T, ddof=1)
    if np.asarray(cov).ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    if not np.all(np.isfinite(cov)):
        return np.asarray(fallback, dtype=np.float64).copy()
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        cov = cov + 1e-6 * np.eye(cov.shape[0], dtype=np.float64)
    return cov


def fit_regime_aware_simulator(
    returns: np.ndarray,
    config: dict[str, Any],
    *,
    tickers: list[str] | None = None,
    seed: int | None = None,
) -> RegimeAwareSimulator:
    """Fit a train-only regime-aware simulator from a single return panel."""
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError("returns must have shape (T, n_assets)")
    regime_cfg = config.get("regime") or {}
    n_regimes = int(regime_cfg.get("n_regimes", 3))
    proxy = str(regime_cfg.get("proxy", "equal_weight"))
    vol_window = int(regime_cfg.get("vol_window", 21))
    hmm = hmm_from_config(config)
    if seed is not None:
        hmm.random_state = int(seed)
    _, feats = features_from_asset_returns(r, vol_window=vol_window, proxy=proxy, tickers=tickers)
    if len(feats) < max(2, n_regimes + 2):
        raise ValueError("Not enough observations to fit the regime-aware simulator")
    hmm.fit(feats)
    states = np.asarray(hmm.filter(feats), dtype=int)
    n_assets = r.shape[1]
    trans = np.full((n_regimes, n_regimes), 1e-8, dtype=np.float64)
    for i in range(len(states) - 1):
        trans[states[i], states[i + 1]] += 1.0
    trans = trans / trans.sum(axis=1, keepdims=True)
    startprob = np.clip(hmm.startprob(), 1e-8, None)
    startprob = startprob / startprob.sum()

    global_mean = r.mean(axis=0)
    global_cov = np.cov(r.T, ddof=1) if len(r) > 1 else np.eye(n_assets, dtype=np.float64)
    if np.asarray(global_cov).ndim == 0:
        global_cov = np.eye(n_assets, dtype=np.float64) * float(global_cov)
    global_cov = np.asarray(global_cov, dtype=np.float64)
    global_cov = np.atleast_2d(global_cov)
    if global_cov.shape != (n_assets, n_assets):
        global_cov = np.eye(n_assets, dtype=np.float64)
    regime_means = np.empty((n_regimes, n_assets), dtype=np.float64)
    regime_vols = np.empty((n_regimes, n_assets), dtype=np.float64)
    regime_covs = np.empty((n_regimes, n_assets, n_assets), dtype=np.float64)
    for k in range(n_regimes):
        idx = np.where(states == k)[0]
        if idx.size == 0:
            regime_means[k] = global_mean
            regime_vols[k] = np.maximum(np.std(r, axis=0, ddof=1), 1e-6)
            regime_covs[k] = global_cov + 1e-6 * np.eye(n_assets, dtype=np.float64)
            continue
        subset = r[idx]
        regime_means[k] = subset.mean(axis=0)
        regime_vols[k] = np.maximum(subset.std(axis=0, ddof=1), 1e-6)
        cov = _safe_regime_matrix(subset, fallback=global_cov)
        regime_covs[k] = cov

    simulator = RegimeAwareSimulator(
        n_regimes=n_regimes,
        transition_matrix=trans,
        regime_means=regime_means,
        regime_volatilities=regime_vols,
        regime_covariances=regime_covs,
        startprob=startprob,
        regime_labels=["calm", "normal", "stressed"][:n_regimes],
        n_assets=n_assets,
        metadata={
            "simulator_type": "regime_aware_hmm_gbm",
            "training_length": int(r.shape[0]),
            "n_assets": int(n_assets),
            "seed": int(seed) if seed is not None else None,
            "regime_count": int(n_regimes),
            "proxy": proxy,
            "vol_window": int(vol_window),
            "transition_matrix": trans.copy(),
            "regime_means": regime_means.copy(),
            "regime_volatilities": regime_vols.copy(),
            "regime_covariances": regime_covs.copy(),
        },
    )
    return simulator.validate()


def generate_regime_aware_trajectories(
    simulator: RegimeAwareSimulator,
    *,
    n_trajectories: int,
    trajectory_length: int,
    rng: np.random.Generator | None = None,
    chunk_size: int | None = None,
) -> np.ndarray | Generator[np.ndarray, None, None]:
    """Generate regime-conditioned synthetic return trajectories.

    If ``chunk_size`` is provided, a generator of chunks is returned. Otherwise a
    dense array of shape ``(n_trajectories, trajectory_length, n_assets)`` is
    created.
    """
    n_trajectories = int(n_trajectories)
    trajectory_length = int(trajectory_length)
    if n_trajectories <= 0:
        raise ValueError("n_trajectories must be positive")
    if trajectory_length <= 0:
        raise ValueError("trajectory_length must be positive")
    rng = np.random.default_rng() if rng is None else rng

    def _one_trajectory() -> np.ndarray:
        return simulator.sample_trajectory(trajectory_length, rng=rng)

    if chunk_size is None:
        out = np.empty((n_trajectories, trajectory_length, simulator.n_assets), dtype=np.float64)
        for i in range(n_trajectories):
            out[i] = _one_trajectory()
        return out

    def _chunked() -> Iterator[np.ndarray]:
        remaining = n_trajectories
        while remaining > 0:
            current = min(int(chunk_size), remaining)
            chunk = np.empty((current, trajectory_length, simulator.n_assets), dtype=np.float64)
            for i in range(current):
                chunk[i] = _one_trajectory()
            remaining -= current
            yield chunk

    return _chunked()


def generate_price_trajectory(
    params: GBMParameters,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate price paths of shape (trajectory_length, n_assets)."""
    returns = generate_trajectory(
        params.expected_returns,
        params.volatilities,
        params.trajectory_length,
        params.dt,
        rng,
        chol=params.cholesky_factor,
    )
    return compute_price_paths(returns, params.initial_prices)


def compute_price_paths(
    returns: np.ndarray,
    initial_prices: float | np.ndarray = 100.0,
) -> np.ndarray:
    """Convert return paths to price paths.

    Parameters
    ----------
    returns : ndarray of shape (T, n_assets) or (n_traj, T, n_assets)
    initial_prices : scalar or per-asset vector of length n_assets
    """
    init = np.asarray(initial_prices, dtype=np.float64)
    if returns.ndim == 2:
        cumulative = np.cumprod(1.0 + returns, axis=0)
        if init.ndim == 0:
            return float(init) * cumulative
        return init * cumulative
    cumulative = np.cumprod(1.0 + returns, axis=1)
    if init.ndim == 0:
        return float(init) * cumulative
    return init * cumulative


def empirical_log_return_correlation(returns: np.ndarray) -> np.ndarray:
    """Estimate correlation matrix from simulated simple daily returns."""
    if returns.ndim == 3:
        flat = returns.reshape(-1, returns.shape[-1])
    else:
        flat = returns
    log_ret = np.log1p(flat)
    return np.corrcoef(log_ret, rowvar=False)


def compare_correlation_matrices(
    empirical: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    """Summary statistics comparing empirical vs configured correlations."""
    mask = ~np.eye(empirical.shape[0], dtype=bool)
    diff = empirical - target
    off_diag = diff[mask]
    return {
        "max_abs_error": float(np.max(np.abs(off_diag))),
        "mean_abs_error": float(np.mean(np.abs(off_diag))),
        "frobenius_error": float(np.linalg.norm(diff, ord="fro")),
    }
