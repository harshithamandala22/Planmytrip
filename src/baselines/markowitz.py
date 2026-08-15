"""Mean-variance estimation and optimization utilities.

Mu and covariance are estimated only from explicitly provided historical
return windows. Never pass future data into these functions.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.environment.accounting import normalize_weights


def validate_covariance(cov: np.ndarray, n_assets: int) -> np.ndarray:
    """Validate a covariance matrix for Markowitz optimization."""
    cov = np.asarray(cov, dtype=np.float64)
    if cov.shape != (n_assets, n_assets):
        raise ValueError(f"covariance shape {cov.shape} != ({n_assets}, {n_assets})")
    if not np.allclose(cov, cov.T, atol=1e-10):
        raise ValueError("Covariance matrix must be symmetric")
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    if min_eig < -1e-8:
        raise ValueError(
            f"Covariance matrix is not positive semidefinite (min eigenvalue {min_eig:.2e})"
        )
    return cov


def estimate_mu_cov(
    returns: np.ndarray,
    *,
    annualize: bool = True,
    trading_days_per_year: int = 252,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate mean return vector and covariance from a return history window.

    Parameters
    ----------
    returns : ndarray of shape (T, n_assets)
        Only past/training-window observations — never include future test data.
    """
    if returns.ndim != 2 or returns.shape[0] < 2:
        raise ValueError("Need at least 2 observations to estimate mu and covariance")

    mu = returns.mean(axis=0)
    cov = np.cov(returns, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)

    if annualize:
        mu = mu * trading_days_per_year
        cov = cov * trading_days_per_year

    return mu.astype(np.float64), validate_covariance(cov, returns.shape[1])


def markowitz_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    *,
    risk_aversion: float = 2.0,
    max_position_size: float = 1.0,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Solve long-only mean-variance optimization.

    maximize  w^T mu - lambda * w^T Sigma w
    subject to  sum(w) = 1,  0 <= w_i <= max_position_size

    Parameters
    ----------
    expected_returns : annualized mean return vector mu
    covariance : annualized covariance matrix Sigma
    risk_aversion : lambda (higher = more risk-averse)
    """
    mu = np.asarray(expected_returns, dtype=np.float64)
    n_assets = len(mu)
    cov = validate_covariance(covariance, n_assets)
    cov_reg = cov + ridge * np.eye(n_assets)

    def objective(w: np.ndarray) -> float:
        return float(-(w @ mu - risk_aversion * w @ cov_reg @ w))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, max_position_size) for _ in range(n_assets)]
    x0 = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        return normalize_weights(x0, max_position_size)
    return normalize_weights(result.x, max_position_size)
