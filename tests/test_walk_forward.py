"""Phase 10 walk-forward folds, reporting, and look-ahead leakage tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.environment.portfolio_env import build_observation
from src.evaluation.backtest import backtest_config_from_app_config
from src.regime.features import features_from_asset_returns
from src.regime.hmm import MarketRegimeHMM
from src.utils.config import get_project_root, load_config
from src.walk_forward.baselines import estimate_markowitz_from_train, run_markowitz_fold
from src.walk_forward.config import apply_variant, resolve_mode_config
from src.walk_forward.engine import run_walk_forward
from src.walk_forward.folds import (
    folds_from_config,
    generate_calendar_folds,
    generate_index_folds,
)
from src.walk_forward.leakage import (
    cvar_at_decision,
    fitting_snapshot,
    mutate_from,
    train_feature_matrix,
)
from src.walk_forward.rl import observation_at_test_start, training_returns
from src.walk_forward.reporting import stitch_results


def _gbm_path(n: int = 200, n_assets: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0004, 0.01, size=(n, n_assets))


def _hmm_cfg() -> dict:
    cfg = load_config(get_project_root() / "configs" / "default.yaml")
    cfg["environment"]["lookback_window"] = 5
    cfg["regime"]["vol_window"] = 8
    cfg["regime"]["n_iter"] = 20
    cfg["regime"]["proxy"] = "equal_weight"
    cfg["regime"]["random_state"] = 0
    cfg["walk_forward"]["calendar"] = False
    cfg["walk_forward"]["train_obs"] = 80
    cfg["walk_forward"]["val_obs"] = 20
    cfg["walk_forward"]["test_obs"] = 25
    cfg["walk_forward"]["step_obs"] = 25
    cfg["walk_forward"]["max_folds"] = 2
    cfg["walk_forward"]["min_train_observations"] = 40
    cfg["walk_forward"]["algorithms"] = ["equal_weight", "buy_and_hold", "markowitz"]
    cfg["walk_forward"]["variants"] = ["base"]
    cfg["walk_forward"]["seeds"] = [42]
    cfg["walk_forward"]["fit_hmm"] = True
    cfg["walk_forward"]["select_on_validation"] = True
    return cfg


class TestFoldGeneration:
    def test_index_folds_are_chronological(self):
        folds = generate_index_folds(
            200, train_obs=80, val_obs=20, test_obs=25, step_obs=25, max_folds=3
        )
        assert len(folds) >= 2
        for fold in folds:
            fold.assert_no_overlap()
            assert fold.train_end <= fold.val_start <= fold.val_end <= fold.test_start

    def test_calendar_example_years(self):
        dates = pd.bdate_range("2010-01-01", "2018-12-31")
        folds = generate_calendar_folds(
            dates,
            train_years=5,
            validation_years=1,
            test_years=1,
            step_years=1,
            min_train_observations=100,
            max_folds=2,
        )
        assert len(folds) == 2
        assert folds[0].train_start_label.startswith("2010")
        assert folds[0].val_start_label.startswith("2015")
        assert folds[0].test_start_label.startswith("2016")
        assert folds[1].train_start_label.startswith("2011")
        assert folds[1].test_start_label.startswith("2017")

    def test_no_train_test_overlap(self):
        dates = pd.bdate_range("2010-01-01", "2020-12-31")
        folds = generate_calendar_folds(
            dates, train_years=5, validation_years=1, test_years=1, step_years=1
        )
        for fold in folds:
            assert fold.train_end <= fold.test_start
            if fold.val_end is not None:
                assert fold.val_end <= fold.test_start


class TestWalkForwardLeakage:
    def test_a_future_mutation_leaves_train_features_and_hmm_fit_unchanged(self):
        cfg = _hmm_cfg()
        returns = _gbm_path()
        fold = folds_from_config(cfg, len(returns))[0]
        snap = fitting_snapshot(returns, fold, cfg)
        feats = train_feature_matrix(returns, fold, cfg)
        mutated = mutate_from(returns, fold.test_start, seed=1)
        snap2 = fitting_snapshot(mutated, fold, cfg)
        feats2 = train_feature_matrix(mutated, fold, cfg)
        np.testing.assert_allclose(feats, feats2)
        np.testing.assert_allclose(snap["hmm_feat_mean"], snap2["hmm_feat_mean"])
        np.testing.assert_allclose(snap["hmm_feat_std"], snap2["hmm_feat_std"])
        np.testing.assert_allclose(snap["hmm_means"], snap2["hmm_means"])
        np.testing.assert_allclose(snap["train_mean"], snap2["train_mean"])

    def test_b_test_returns_do_not_change_training_fit(self):
        cfg = _hmm_cfg()
        returns = _gbm_path()
        fold = folds_from_config(cfg, len(returns))[0]
        snap = fitting_snapshot(returns, fold, cfg)
        mutated = returns.copy()
        mutated[fold.test_slice] *= -1.0
        snap2 = fitting_snapshot(mutated, fold, cfg)
        np.testing.assert_allclose(snap["mu"], snap2["mu"])
        np.testing.assert_allclose(snap["cov"], snap2["cov"])
        np.testing.assert_allclose(snap["hmm_feat_mean"], snap2["hmm_feat_mean"])
        np.testing.assert_array_equal(
            training_returns(returns, fold), training_returns(mutated, fold)
        )

    def test_c_markowitz_mu_cov_exclude_test(self):
        cfg = _hmm_cfg()
        returns = _gbm_path()
        fold = folds_from_config(cfg, len(returns))[0]
        train = returns[fold.train_slice]
        mu, cov, _ = estimate_markowitz_from_train(
            train, risk_aversion=2.0, max_position_size=1.0
        )
        mu_all, cov_all, _ = estimate_markowitz_from_train(
            returns[: fold.test_end], risk_aversion=2.0, max_position_size=1.0
        )
        assert not np.allclose(mu, mu_all) or not np.allclose(cov, cov_all)
        mutated = mutate_from(returns, fold.test_start, seed=3)
        mu2, cov2, _ = estimate_markowitz_from_train(
            mutated[fold.train_slice], risk_aversion=2.0, max_position_size=1.0
        )
        np.testing.assert_allclose(mu, mu2)
        np.testing.assert_allclose(cov, cov2)
        bt = backtest_config_from_app_config(cfg)
        _, meta = run_markowitz_fold(returns, fold, cfg, bt)
        _, meta2 = run_markowitz_fold(mutated, fold, cfg, bt)
        np.testing.assert_allclose(meta["train_mu"], meta2["train_mu"])

    def test_d_cvar_history_excludes_future_returns(self):
        rng = np.random.default_rng(0)
        net = rng.normal(0, 0.01, size=80)
        t = 40
        a = cvar_at_decision(net, step=t, window=20)
        mutated = net.copy()
        mutated[t:] = 0.5
        b = cvar_at_decision(mutated, step=t, window=20)
        assert a == pytest.approx(b)
        # Including the current/future step must be able to change CVaR.
        leaked = cvar_at_decision(mutated, step=len(mutated), window=20)
        assert leaked != a

    def test_e_hmm_filter_at_t_ignores_returns_after_t(self):
        cfg = _hmm_cfg()
        returns = _gbm_path(n=160)
        fold = folds_from_config(cfg, len(returns))[0]
        train_feats = train_feature_matrix(returns, fold, cfg)
        hmm = MarketRegimeHMM(n_regimes=3, random_state=0, n_iter=20).fit(train_feats)
        _, feats = features_from_asset_returns(
            returns[: fold.test_end], vol_window=8, proxy="equal_weight"
        )
        t = fold.test_start + 5
        full = hmm.filter_proba(feats)
        pref = hmm.filter_proba(feats[: t + 1])
        np.testing.assert_allclose(full[: t + 1], pref, atol=1e-8)
        mutated_r = returns.copy()
        mutated_r[t + 1 :] += 0.2
        _, feats_m = features_from_asset_returns(
            mutated_r[: fold.test_end], vol_window=8, proxy="equal_weight"
        )
        mut = hmm.filter_proba(feats_m)
        np.testing.assert_allclose(full[: t + 1], mut[: t + 1], atol=1e-8)

    def test_observation_at_test_start_excludes_test_return(self):
        cfg = _hmm_cfg()
        returns = _gbm_path()
        fold = folds_from_config(cfg, len(returns))[0]
        n = returns.shape[1]
        w = np.full(n, 1.0 / n)
        obs = observation_at_test_start(returns, fold, cfg, w)
        mutated = returns.copy()
        mutated[fold.test_start] = 0.9
        obs2 = observation_at_test_start(mutated, fold, cfg, w)
        np.testing.assert_allclose(obs, obs2)
        lookback = cfg["environment"]["lookback_window"]
        expected = build_observation(returns[: fold.test_end], fold.test_start, lookback, w)
        np.testing.assert_allclose(obs, expected)


class TestWalkForwardEngine:
    def test_baselines_oos_only(self, tmp_path):
        cfg = _hmm_cfg()
        returns = _gbm_path(n=180)
        result = run_walk_forward(returns, cfg, output_dir=tmp_path / "wf")
        assert len(result["folds"]) == 2
        for name in ("equal_weight", "buy_and_hold", "markowitz"):
            st = result["stitched"][name]
            expected_len = sum(f.test_end - f.test_start for f in result["folds"])
            assert len(st.returns) == expected_len
        assert (tmp_path / "wf" / "aggregate_results.csv").exists()
        assert (tmp_path / "wf" / "fold_metrics.csv").exists()
        assert (tmp_path / "wf" / "plots" / "oos_wealth.png").exists()

    def test_stitched_metrics_ignore_train_returns(self, tmp_path):
        cfg = _hmm_cfg()
        returns = _gbm_path(n=180, seed=2)
        a = run_walk_forward(returns, cfg, output_dir=tmp_path / "a")
        mutated = returns.copy()
        mutated[:80] += 0.05
        # Train-period mutation must not change Equal Weight test-window returns.
        b = run_walk_forward(mutated, cfg, output_dir=tmp_path / "b")
        # Fold 1 train is 0:80; EW on test should match if test data unchanged.
        np.testing.assert_allclose(
            a["stitched"]["equal_weight"].returns,
            b["stitched"]["equal_weight"].returns,
        )

    def test_smoke_mode_config_is_small(self):
        cfg = resolve_mode_config(
            load_config(get_project_root() / "configs" / "default.yaml"), "smoke"
        )
        wf = cfg["walk_forward"]
        assert wf["max_folds"] == 2
        assert cfg["ppo"]["total_timesteps"] == 256
        assert cfg["environment"]["lookback_window"] == 5

    def test_risk_variant_does_not_enable_economic_slippage_by_default(self):
        cfg = load_config(get_project_root() / "configs" / "default.yaml")
        risk = apply_variant(cfg, "risk")
        assert risk["risk_aware"] is True
        assert risk["risk"]["turnover_penalty"]["enabled"] is True
        assert risk["risk"]["slippage"]["enabled"] is False
        regime = apply_variant(cfg, "risk_regime")
        assert regime["regime"]["enabled"] is True


class TestStitch:
    def test_stitch_concatenates_test_returns(self):
        from src.evaluation.backtest import BacktestResult

        r1 = BacktestResult(
            strategy_name="x",
            returns=np.array([0.01, 0.02]),
            values=np.array([100.0, 101.0, 103.02]),
            weights=[np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([0.5, 0.5])],
            turnovers=np.array([0.0, 0.0]),
            transaction_costs=np.array([0.0, 0.0]),
            slippage_costs=np.array([0.0, 0.0]),
            metrics={},
        )
        r2 = BacktestResult(
            strategy_name="x",
            returns=np.array([-0.01]),
            values=np.array([100.0, 99.0]),
            weights=[np.array([0.5, 0.5]), np.array([0.5, 0.5])],
            turnovers=np.array([0.0]),
            transaction_costs=np.array([0.0]),
            slippage_costs=np.array([0.0]),
            metrics={},
        )
        st = stitch_results([r1, r2], strategy_name="x", initial_value=100.0)
        np.testing.assert_allclose(st.returns, np.array([0.01, 0.02, -0.01]))
