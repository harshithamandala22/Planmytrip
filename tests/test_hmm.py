"""Tests for HMM regime detection, causal features, and regime observations."""

from __future__ import annotations

import numpy as np
import pytest

from src.agents.discrete_actions import generate_discrete_allocations
from src.environment.discrete_portfolio_env import DiscretePortfolioEnv
from src.environment.portfolio_env import PortfolioEnv, build_observation
from src.regime.config import overlay_regime_enabled, regime_encoding_dim
from src.regime.features import (
    build_hmm_features,
    causal_rolling_volatility,
    features_from_asset_returns,
    market_proxy_returns,
)
from src.regime.hmm import MarketRegimeHMM, decision_time_onehot, one_hot
from src.regime.interpret import interpret_regimes, regime_statistics
from src.regime.observe import encode_returns, fit_hmm_on_returns
from src.utils.config import get_project_root, load_config


def _switching_vol_returns(n: int = 240, seed: int = 0) -> np.ndarray:
    """Two-block series: low then high volatility (not used as a ground-truth claim)."""
    rng = np.random.default_rng(seed)
    low = rng.normal(0.0004, 0.004, size=n // 2)
    high = rng.normal(-0.0002, 0.025, size=n - n // 2)
    return np.concatenate([low, high])


class TestFeatureConstruction:
    def test_dimensions(self):
        r = np.linspace(-0.01, 0.01, 50)
        feats = build_hmm_features(r, vol_window=10)
        assert feats.shape == (50, 2)
        np.testing.assert_allclose(feats[:, 0], r)

    def test_causal_rolling_volatility_matches_trailing_window(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0, 0.01, size=40)
        window = 8
        vol = causal_rolling_volatility(r, window)
        for t in range(window - 1, len(r)):
            expected = float(np.std(r[t - window + 1 : t + 1], ddof=1))
            assert vol[t] == pytest.approx(expected)

    def test_no_nans_after_warmup(self):
        r = np.random.default_rng(2).normal(0, 0.01, size=30)
        vol = causal_rolling_volatility(r, window=10)
        assert np.isfinite(vol).all()
        assert np.isfinite(vol[10 - 1 :]).all()
        feats = build_hmm_features(r, vol_window=10)
        assert np.isfinite(feats).all()

    def test_future_returns_do_not_affect_past_features(self):
        r = np.random.default_rng(3).normal(0, 0.01, size=40)
        feats_a = build_hmm_features(r, vol_window=10)
        r2 = r.copy()
        r2[-5:] += 0.5
        feats_b = build_hmm_features(r2, vol_window=10)
        np.testing.assert_allclose(feats_a[:-5], feats_b[:-5])

    def test_equal_weight_proxy_shape(self):
        rets = np.random.default_rng(0).normal(0, 0.01, size=(20, 8))
        proxy = market_proxy_returns(rets, proxy="equal_weight")
        assert proxy.shape == (20,)
        np.testing.assert_allclose(proxy, rets.mean(axis=1))


class TestHMM:
    def test_fit_predict_n_states_and_proba(self):
        r = _switching_vol_returns()
        feats = build_hmm_features(r, vol_window=10)
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=50).fit(feats)
        states = hmm.predict(feats)
        proba = hmm.predict_proba(feats)
        assert hmm.n_regimes == 3
        assert states.shape == (len(r),)
        assert set(np.unique(states)).issubset(set(range(3)))
        assert proba.shape == (len(r), 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_filter_proba_sums_to_one(self):
        r = _switching_vol_returns(seed=1)
        feats = build_hmm_features(r, vol_window=8)
        hmm = MarketRegimeHMM(n_regimes=3, random_state=1, n_iter=40).fit(feats)
        filt = hmm.filter_proba(feats)
        np.testing.assert_allclose(filt.sum(axis=1), 1.0, atol=1e-6)
        assert np.all(filt >= -1e-12)

    def test_reproducibility(self):
        r = _switching_vol_returns(seed=2)
        feats = build_hmm_features(r, vol_window=10)
        a = MarketRegimeHMM(n_regimes=3, random_state=7, n_iter=40).fit(feats).predict(feats)
        b = MarketRegimeHMM(n_regimes=3, random_state=7, n_iter=40).fit(feats).predict(feats)
        np.testing.assert_array_equal(a, b)

    def test_regime_statistics(self):
        r = _switching_vol_returns()
        feats = build_hmm_features(r, vol_window=10)
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=40).fit(feats)
        states = hmm.filter(feats)
        stats = hmm.statistics(states, r, volatilities=feats[:, 1])
        assert len(stats) == 3
        freq_sum = sum(row["frequency"] for row in stats)
        assert freq_sum == pytest.approx(1.0)
        labels = interpret_regimes(stats)
        assert len(labels) == 3
        vols = {row["regime"]: row["volatility"] for row in stats}
        calm = min(labels, key=lambda k: 0 if "calm" in labels[k] else 1)
        stressed = min(labels, key=lambda k: 0 if "stressed" in labels[k] else 1)
        assert vols[stressed] >= vols[calm] - 1e-12

    def test_eval_not_used_for_fitting(self):
        r = _switching_vol_returns(n=300)
        feats = build_hmm_features(r, vol_window=10)
        train, eval_f = feats[:180], feats[180:]
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=40).fit(train)
        np.testing.assert_allclose(hmm.feat_mean_, train.mean(axis=0))
        # Scaler must ignore eval statistics
        assert not np.allclose(hmm.feat_mean_, eval_f.mean(axis=0))
        # Transform uses train moments only
        z_eval = hmm._transform(eval_f)
        expected = (eval_f - train.mean(axis=0)) / np.maximum(train.std(axis=0, ddof=0), 1e-8)
        np.testing.assert_allclose(z_eval, expected)

    def test_filter_is_causal(self):
        r = _switching_vol_returns(n=160, seed=4)
        feats = build_hmm_features(r, vol_window=8)
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=40).fit(feats[:100])
        t = 40
        full = hmm.filter_proba(feats)
        pref = hmm.filter_proba(feats[: t + 1])
        np.testing.assert_allclose(full[: t + 1], pref, atol=1e-8)
        mutated = feats.copy()
        mutated[t + 1 :] += 1.0
        mut = hmm.filter_proba(mutated)
        np.testing.assert_allclose(full[: t + 1], mut[: t + 1], atol=1e-8)


class TestDecisionTimeEncoding:
    def test_one_hot_valid(self):
        r = _switching_vol_returns(n=120)
        feats = build_hmm_features(r, vol_window=8)
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=30).fit(feats)
        enc = decision_time_onehot(hmm, feats)
        assert enc.shape == (len(r), 3)
        np.testing.assert_allclose(enc.sum(axis=1), 1.0)
        assert np.all((enc == 0) | (enc == 1))

    def test_does_not_use_feature_t(self):
        r = _switching_vol_returns(n=120, seed=5)
        feats = build_hmm_features(r, vol_window=8)
        hmm = MarketRegimeHMM(n_regimes=3, random_state=1, n_iter=30).fit(feats)
        t = 50
        enc_a = decision_time_onehot(hmm, feats)
        feats2 = feats.copy()
        feats2[t] += np.array([5.0, 5.0])
        enc_b = decision_time_onehot(hmm, feats2)
        np.testing.assert_array_equal(enc_a[: t + 1], enc_b[: t + 1])


class TestRegimeObservation:
    def test_disabled_preserves_old_shape(self):
        returns = np.random.default_rng(0).normal(0, 0.01, size=(40, 8))
        env = PortfolioEnv(returns, lookback_window=5)
        obs, _ = env.reset()
        assert obs.shape == (5 * 8 + 8,)
        assert env.observation_space.shape == (48,)

    def test_enabled_adds_onehot_dims(self):
        returns = np.random.default_rng(1).normal(0, 0.01, size=(80, 8))
        _, feats = features_from_asset_returns(returns, vol_window=8, proxy="equal_weight")
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=25).fit(feats)
        enc = decision_time_onehot(hmm, feats)
        env = PortfolioEnv(
            returns,
            lookback_window=5,
            regime_enabled=True,
            n_regimes=3,
            regime_encoding="onehot",
            regime_features=enc,
        )
        obs, info = env.reset()
        assert obs.shape == (5 * 8 + 8 + 3,)
        assert env.observation_space.shape == obs.shape
        onehot = obs[-3:]
        assert onehot.sum() == pytest.approx(1.0)
        assert info["regime_index"] in (0, 1, 2)
        assert int(np.argmax(onehot)) == info["regime_index"]

    def test_index_encoding_adds_one_dim(self):
        returns = np.random.default_rng(2).normal(0, 0.01, size=(60, 4))
        cfg = overlay_regime_enabled(load_config(get_project_root() / "configs" / "default.yaml"))
        cfg["regime"]["encoding"] = "index"
        cfg["regime"]["n_regimes"] = 3
        cfg["regime"]["proxy"] = "equal_weight"
        cfg["regime"]["vol_window"] = 8
        hmm, _, _ = fit_hmm_on_returns(returns, cfg)
        enc = encode_returns(returns, hmm, cfg)[0]
        assert enc.shape == (len(returns), 1)
        env = PortfolioEnv(
            returns,
            lookback_window=5,
            regime_enabled=True,
            n_regimes=3,
            regime_encoding="index",
            regime_features=enc,
        )
        obs, info = env.reset()
        assert obs.shape == (5 * 4 + 4 + 1,)
        assert 0 <= info["regime_index"] <= 2

    def test_build_observation_optional_regime(self):
        returns = np.arange(30 * 8, dtype=np.float64).reshape(30, 8) / 1e4
        w = np.full(8, 0.125)
        base = build_observation(returns, 10, 5, w)
        extra = np.array([0.0, 1.0, 0.0])
        with_r = build_observation(returns, 10, 5, w, regime_vec=extra)
        np.testing.assert_array_equal(with_r[:-3], base)
        np.testing.assert_array_equal(with_r[-3:], extra.astype(np.float32))

    def test_dqn_wrapper_compatible(self):
        returns = np.random.default_rng(3).normal(0, 0.01, size=(50, 8))
        _, feats = features_from_asset_returns(returns, vol_window=8, proxy="equal_weight")
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=20).fit(feats)
        enc = decision_time_onehot(hmm, feats)
        inner = PortfolioEnv(
            returns,
            lookback_window=5,
            regime_enabled=True,
            n_regimes=3,
            regime_features=enc,
        )
        table = generate_discrete_allocations(8, granularity=0.25, max_actions=8)
        wrapped = DiscretePortfolioEnv(inner, table)
        obs, _ = wrapped.reset()
        assert obs.shape == (5 * 8 + 8 + 3,)
        obs2, reward, _, _, info = wrapped.step(0)
        assert np.isfinite(obs2).all()
        assert np.isfinite(reward)
        assert info["regime_index"] in (0, 1, 2)

    def test_config_default_adds_zero_dims(self):
        cfg = load_config(get_project_root() / "configs" / "default.yaml")
        assert cfg["regime"]["enabled"] is False
        assert regime_encoding_dim(cfg) == 0
        assert regime_encoding_dim(overlay_regime_enabled(cfg)) == 3
