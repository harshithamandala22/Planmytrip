"""Gaussian HMM market-regime detector.

Fits only on the feature matrix the caller provides. Never fit on a held-out
evaluation period. Decoding:

- ``predict`` / ``predict_proba``: hmmlearn Viterbi / forward-backward on the
  *provided* sequence only (do not pass future rows).
- ``filter_proba`` / ``filter``: causal forward filtering. State at t uses
  features[0:t] inclusive, never features after t.

RL observations use a further lag so decision time t does not see return[t]
(see ``decision_time_onehot``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

from src.regime.interpret import attach_interpretations, regime_statistics


def _logsumexp_rows(a: np.ndarray) -> np.ndarray:
    return logsumexp(a, axis=1, keepdims=True)


@dataclass
class MarketRegimeHMM:
    """Replaceable Gaussian HMM wrapper around hmmlearn."""

    n_regimes: int = 3
    covariance_type: str = "diag"
    n_iter: int = 100
    random_state: int = 42
    min_covar: float = 1e-6
    model: GaussianHMM | None = field(default=None, init=False, repr=False)
    feat_mean_: np.ndarray | None = field(default=None, init=False)
    feat_std_: np.ndarray | None = field(default=None, init=False)
    fitted_: bool = field(default=False, init=False)

    def _require_fitted(self) -> GaussianHMM:
        if not self.fitted_ or self.model is None:
            raise RuntimeError("HMM must be fit() before predict/filter")
        return self.model

    def _transform(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("features must have shape (T, n_features)")
        if self.feat_mean_ is None or self.feat_std_ is None:
            raise RuntimeError("HMM scaler missing; call fit() first")
        return (x - self.feat_mean_) / self.feat_std_

    def fit(
        self,
        features: np.ndarray,
        *,
        lengths: list[int] | np.ndarray | None = None,
    ) -> "MarketRegimeHMM":
        """Fit on training features only. ``lengths`` concatenates sequences."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < self.n_regimes + 2:
            raise ValueError(
                f"Need a 2-D feature matrix with enough rows to fit "
                f"{self.n_regimes} states, got shape {x.shape}"
            )
        if not np.isfinite(x).all():
            raise ValueError("features contain NaN/Inf")
        self.feat_mean_ = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        self.feat_std_ = np.maximum(std, 1e-8)
        z = (x - self.feat_mean_) / self.feat_std_
        self.model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
            min_covar=self.min_covar,
            verbose=False,
        )
        fit_kwargs: dict[str, Any] = {}
        if lengths is not None:
            fit_kwargs["lengths"] = np.asarray(lengths, dtype=int)
        self.model.fit(z, **fit_kwargs)
        self.fitted_ = True
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Viterbi state path on the provided sequence only."""
        model = self._require_fitted()
        return model.predict(self._transform(features)).astype(int)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Smoothed P(state_t | whole provided sequence). Rows sum to 1."""
        model = self._require_fitted()
        proba = model.predict_proba(self._transform(features))
        return np.asarray(proba, dtype=np.float64)

    def _log_emissions(self, z: np.ndarray) -> np.ndarray:
        """Log p(x_t | state) under the fitted Gaussian emissions."""
        model = self._require_fitted()
        means = np.asarray(model.means_, dtype=np.float64)
        n_states, n_feat = means.shape
        t_len = z.shape[0]
        log_emit = np.empty((t_len, n_states), dtype=np.float64)
        covars = np.asarray(model.covars_, dtype=np.float64)
        log_2pi = np.log(2.0 * np.pi)
        if self.covariance_type == "diag":
            if covars.ndim == 3:
                var = np.diagonal(covars, axis1=1, axis2=2)
            else:
                var = covars.reshape(n_states, n_feat)
            var = np.maximum(var, self.min_covar)
            log_det = np.sum(np.log(var), axis=1)
            for k in range(n_states):
                diff = z - means[k]
                quad = np.sum(diff * diff / var[k], axis=1)
                log_emit[:, k] = -0.5 * (n_feat * log_2pi + log_det[k] + quad)
        elif self.covariance_type == "full":
            for k in range(n_states):
                cov = covars[k]
                cov = cov + self.min_covar * np.eye(n_feat)
                sign, logdet = np.linalg.slogdet(cov)
                if sign <= 0:
                    logdet = np.log(self.min_covar) * n_feat
                diff = z - means[k]
                try:
                    sol = np.linalg.solve(cov, diff.T).T
                except np.linalg.LinAlgError:
                    sol = diff / np.maximum(np.diag(cov), self.min_covar)
                quad = np.sum(diff * sol, axis=1)
                log_emit[:, k] = -0.5 * (n_feat * log_2pi + logdet + quad)
        else:
            # Fall back to hmmlearn private likelihood if cov type is spherical/tied
            log_emit = np.asarray(model._compute_log_likelihood(z), dtype=np.float64)
        return log_emit

    def filter_proba(self, features: np.ndarray) -> np.ndarray:
        """Causal filtered posterior P(state_t | features[0], ..., features[t])."""
        model = self._require_fitted()
        z = self._transform(features)
        log_emit = self._log_emissions(z)
        start = np.clip(np.asarray(model.startprob_, dtype=np.float64), 1e-16, 1.0)
        trans = np.clip(np.asarray(model.transmat_, dtype=np.float64), 1e-16, 1.0)
        log_start = np.log(start)
        log_trans = np.log(trans)
        t_len, n_states = log_emit.shape
        log_alpha = np.empty((t_len, n_states), dtype=np.float64)
        log_alpha[0] = log_start + log_emit[0]
        for t in range(1, t_len):
            log_alpha[t] = log_emit[t] + logsumexp(
                log_alpha[t - 1][:, None] + log_trans, axis=0
            )
        log_alpha -= _logsumexp_rows(log_alpha)
        return np.exp(log_alpha)

    def filter(self, features: np.ndarray) -> np.ndarray:
        """Argmax of the causal filtered posterior."""
        return self.filter_proba(features).argmax(axis=1).astype(int)

    def startprob(self) -> np.ndarray:
        model = self._require_fitted()
        p = np.asarray(model.startprob_, dtype=np.float64)
        p = np.clip(p, 0.0, 1.0)
        s = p.sum()
        return p / s if s > 0 else np.full(self.n_regimes, 1.0 / self.n_regimes)

    def statistics(
        self,
        states: np.ndarray,
        proxy_returns: np.ndarray,
        *,
        volatilities: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Regime stats + interpretations from a state path."""
        rows = regime_statistics(
            states,
            proxy_returns,
            n_regimes=self.n_regimes,
            volatilities=volatilities,
        )
        return attach_interpretations(rows)


def one_hot(states: np.ndarray, n_regimes: int) -> np.ndarray:
    """(T,) integer states → (T, n_regimes) one-hot."""
    s = np.asarray(states, dtype=int).ravel()
    if np.any(s < 0) or np.any(s >= n_regimes):
        raise ValueError(f"state index outside [0, {n_regimes})")
    out = np.zeros((len(s), n_regimes), dtype=np.float64)
    if len(s):
        out[np.arange(len(s)), s] = 1.0
    return out


def decision_time_onehot(hmm: MarketRegimeHMM, features: np.ndarray) -> np.ndarray:
    """One-hot regime vector aligned with RL decision time t.

    ``out[t]`` uses filtered state from features[0:t] (last index t-1), so
    ``features[t]`` / return[t] is not included. ``out[0]`` is the HMM start
    distribution (argmax).
    """
    t_len = len(features)
    k = hmm.n_regimes
    out = np.zeros((t_len, k), dtype=np.float64)
    start = hmm.startprob()
    out[0, int(np.argmax(start))] = 1.0
    if t_len == 1:
        return out
    filtered = hmm.filter(features)
    out[1:] = one_hot(filtered[:-1], k)
    return out


def hmm_from_config(config: dict[str, Any]) -> MarketRegimeHMM:
    """Instantiate an unfitted HMM from the ``regime`` YAML section."""
    cfg = config.get("regime") or {}
    return MarketRegimeHMM(
        n_regimes=int(cfg.get("n_regimes", 3)),
        covariance_type=str(cfg.get("covariance_type", "diag")),
        n_iter=int(cfg.get("n_iter", 100)),
        random_state=int(cfg.get("random_state", config.get("seed", 42))),
        min_covar=float(cfg.get("min_covar", 1e-6)),
    )
