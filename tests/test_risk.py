"""Phase 8 risk-control tests: constraints, costs, penalties, CVaR, look-ahead."""

from __future__ import annotations

import numpy as np
import pytest

from src.agents.discrete_actions import allocations_from_config, generate_discrete_allocations
from src.environment.accounting import normalize_weights
from src.environment.discrete_portfolio_env import DiscretePortfolioEnv
from src.environment.portfolio_env import PortfolioEnv
from src.risk.config import apply_risk_variant, overlay_risk_aware, resolve_risk_env_kwargs
from src.risk.cvar import historical_cvar_loss, rolling_cvar_loss
from src.risk.drawdown import update_drawdown
from src.utils.config import get_project_root, load_config


DECOMPOSITION_KEYS = (
    "gross_return",
    "transaction_cost",
    "slippage_cost",
    "total_trading_cost",
    "net_return",
    "turnover",
    "turnover_penalty",
    "current_drawdown",
    "drawdown_penalty",
    "cvar",
    "cvar_penalty",
    "reward",
)


def _equal(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n, dtype=np.float64)


def _constant_path(n_steps: int, n_assets: int, daily_r: float) -> np.ndarray:
    return np.full((n_steps, n_assets), daily_r, dtype=np.float64)


def _default_config():
    return load_config(get_project_root() / "configs" / "default.yaml")


class TestDefaultRiskConfig:
    def test_default_preserves_phase7_env_kwargs(self):
        cfg = _default_config()
        kwargs = resolve_risk_env_kwargs(cfg)
        assert cfg["risk_aware"] is False
        assert kwargs["max_position_size"] == pytest.approx(1.0)
        assert kwargs["slippage_bps"] == pytest.approx(0.0)
        assert kwargs["turnover_penalty"] == pytest.approx(0.0)
        assert kwargs["drawdown_penalty"] == pytest.approx(0.0)
        assert kwargs["cvar_penalty"] == pytest.approx(0.0)

    def test_risk_aware_applies_position_cap_only(self):
        cfg = overlay_risk_aware(_default_config(), enabled=True)
        kwargs = resolve_risk_env_kwargs(cfg)
        assert kwargs["max_position_size"] == pytest.approx(0.25)
        assert kwargs["slippage_bps"] == pytest.approx(0.0)
        assert kwargs["turnover_penalty"] == pytest.approx(0.0)
        assert kwargs["cvar_penalty"] == pytest.approx(0.0)


class TestPositionConstraints:
    def test_env_respects_max_weight_and_sum(self):
        returns = _constant_path(30, 8, 0.0)
        env = PortfolioEnv(returns, lookback_window=2, max_position_size=0.25, transaction_cost_bps=0)
        env.reset()
        _, _, _, _, info = env.step(np.array([1.0, 0, 0, 0, 0, 0, 0, 0]))
        w = info["weights"]
        assert np.all(w >= -1e-12)
        assert np.all(w <= 0.25 + 1e-8)
        assert w.sum() == pytest.approx(1.0)

    def test_infeasible_env_fails_clearly(self):
        returns = _constant_path(20, 8, 0.0)
        with pytest.raises(ValueError, match="Infeasible"):
            PortfolioEnv(returns, lookback_window=2, max_position_size=0.1)

    def test_projection_does_not_exceed_cap(self):
        w = normalize_weights(np.array([5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.25)
        assert np.all(w <= 0.25 + 1e-8)
        assert w.sum() == pytest.approx(1.0)


class TestSlippage:
    def test_zero_slippage_zero_cost(self):
        returns = _constant_path(20, 8, 0.01)
        env = PortfolioEnv(
            returns, lookback_window=2, transaction_cost_bps=10.0, slippage_bps=0.0
        )
        env.reset()
        action = np.zeros(8)
        action[0] = 1.0
        _, _, _, _, info = env.step(action)
        assert info["slippage_cost"] == pytest.approx(0.0)
        assert info["total_trading_cost"] == pytest.approx(info["transaction_cost"])

    def test_positive_slippage_reduces_net_return_and_is_separate(self):
        returns = _constant_path(20, 8, 0.01)
        kwargs = dict(lookback_window=2, transaction_cost_bps=10.0)
        env0 = PortfolioEnv(returns, slippage_bps=0.0, **kwargs)
        env1 = PortfolioEnv(returns, slippage_bps=20.0, **kwargs)
        env0.reset()
        env1.reset()
        action = np.zeros(8)
        action[0] = 1.0
        _, r0, _, _, i0 = env0.step(action)
        _, r1, _, _, i1 = env1.step(action)
        assert i1["slippage_cost"] > 0
        assert i0["slippage_cost"] == pytest.approx(0.0)
        assert i1["transaction_cost"] == pytest.approx(i0["transaction_cost"])
        assert i1["net_return"] < i0["net_return"]
        assert r1 < r0
        assert env1.portfolio_value < env0.portfolio_value
        assert i1["total_trading_cost"] == pytest.approx(
            i1["transaction_cost"] + i1["slippage_cost"]
        )


class TestTurnoverPenalty:
    def test_disabled_penalty_is_zero(self):
        returns = _constant_path(20, 8, 0.0)
        env = PortfolioEnv(returns, lookback_window=2, turnover_penalty=0.0)
        env.reset()
        action = np.zeros(8)
        action[0] = 1.0
        _, _, _, _, info = env.step(action)
        assert info["turnover"] > 0
        assert info["turnover_penalty"] == pytest.approx(0.0)
        assert info["reward"] == pytest.approx(info["net_return"])

    def test_penalty_increases_with_turnover_without_changing_wealth(self):
        returns = _constant_path(20, 8, 0.0)
        env0 = PortfolioEnv(returns, lookback_window=2, turnover_penalty=0.0, transaction_cost_bps=10)
        env1 = PortfolioEnv(returns, lookback_window=2, turnover_penalty=0.5, transaction_cost_bps=10)
        env0.reset()
        env1.reset()
        action = np.zeros(8)
        action[0] = 1.0
        _, r0, _, _, i0 = env0.step(action)
        _, r1, _, _, i1 = env1.step(action)
        assert i1["turnover_penalty"] == pytest.approx(0.5 * i1["turnover"])
        assert i1["turnover_penalty"] > 0
        assert r1 < r0
        assert env0.portfolio_value == pytest.approx(env1.portfolio_value)
        assert i0["net_return"] == pytest.approx(i1["net_return"])


class TestDrawdown:
    def test_running_max_current_and_max_drawdown(self):
        # Identical asset returns so portfolio return equals the common daily return.
        path = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.10, 0.10],
                [-0.20, -0.20],
                [0.00, 0.00],
                [0.50, 0.50],
            ],
            dtype=np.float64,
        )
        env = PortfolioEnv(
            path,
            lookback_window=2,
            transaction_cost_bps=0.0,
            slippage_bps=0.0,
            initial_portfolio_value=100_000.0,
        )
        env.reset()
        infos = []
        done = False
        while not done:
            _, _, term, trunc, info = env.step(_equal(2))
            infos.append(info)
            done = term or trunc

        v1, v2, v3, v4 = [i["portfolio_value"] for i in infos]
        assert v1 == pytest.approx(110_000.0)
        assert v2 == pytest.approx(88_000.0)
        assert v3 == pytest.approx(88_000.0)
        assert v4 == pytest.approx(132_000.0)

        assert infos[0]["running_max"] == pytest.approx(110_000.0)
        assert infos[0]["current_drawdown"] == pytest.approx(0.0)
        assert infos[1]["running_max"] == pytest.approx(110_000.0)
        assert infos[1]["current_drawdown"] == pytest.approx(88_000.0 / 110_000.0 - 1.0)
        assert infos[1]["max_drawdown"] == pytest.approx(88_000.0 / 110_000.0 - 1.0)
        assert infos[3]["current_drawdown"] == pytest.approx(0.0)
        assert infos[3]["running_max"] == pytest.approx(132_000.0)
        assert infos[3]["max_drawdown"] == pytest.approx(88_000.0 / 110_000.0 - 1.0)

    def test_no_penalty_at_new_high(self):
        path = np.array([[0.0, 0.0], [0.0, 0.0], [0.05, 0.05], [0.05, 0.05]], dtype=np.float64)
        env = PortfolioEnv(
            path,
            lookback_window=2,
            transaction_cost_bps=0.0,
            drawdown_penalty=2.0,
        )
        env.reset()
        _, reward, _, _, info = env.step(_equal(2))
        assert info["current_drawdown"] == pytest.approx(0.0)
        assert info["drawdown_penalty"] == pytest.approx(0.0)
        assert reward == pytest.approx(info["net_return"])

    def test_drawdown_penalty_only_when_underwater(self):
        path = np.array(
            [[0.0, 0.0], [0.0, 0.0], [0.10, 0.10], [-0.20, -0.20]],
            dtype=np.float64,
        )
        env0 = PortfolioEnv(path, lookback_window=2, transaction_cost_bps=0.0, drawdown_penalty=0.0)
        env1 = PortfolioEnv(path, lookback_window=2, transaction_cost_bps=0.0, drawdown_penalty=1.0)
        for env in (env0, env1):
            env.reset()
            env.step(_equal(2))
        _, r0, _, _, i0 = env0.step(_equal(2))
        _, r1, _, _, i1 = env1.step(_equal(2))
        assert i1["current_drawdown"] < 0
        assert i1["drawdown_penalty"] == pytest.approx(abs(i1["current_drawdown"]))
        assert r1 == pytest.approx(i1["net_return"] - i1["drawdown_penalty"])
        assert r1 < r0
        assert env0.portfolio_value == pytest.approx(env1.portfolio_value)


class TestCVaRUtility:
    def test_known_sequence_positive_loss_cvar(self):
        # returns -> losses L = -r
        # r = [-0.08, -0.02, 0.01, 0.03]
        # L = [ 0.08,  0.02, -0.01, -0.03]
        # sorted L = [-0.03, -0.01, 0.02, 0.08]
        # alpha=0.75, quantile index 0.75*3=2.25 -> VaR = 0.02 + 0.25*(0.08-0.02)=0.035
        # tail L >= 0.035 -> {0.08}; CVaR = 0.08
        returns = np.array([-0.08, -0.02, 0.01, 0.03])
        cvar = historical_cvar_loss(returns, confidence_level=0.75, min_observations=2)
        assert cvar == pytest.approx(0.08)
        assert cvar > 0

    def test_matches_quantile_definition(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0, 0.02, size=40)
        alpha = 0.9
        losses = -returns
        var = float(np.quantile(losses, alpha, method="linear"))
        tail = losses[losses >= var]
        expected = float(max(np.mean(tail), 0.0))
        got = historical_cvar_loss(returns, confidence_level=alpha)
        assert got == pytest.approx(expected)

    def test_insufficient_history_returns_none(self):
        assert historical_cvar_loss(np.array([0.01]), min_observations=2) is None
        assert rolling_cvar_loss(np.array([]), window=10) is None

    def test_confidence_level_respected(self):
        returns = np.array([-0.10, -0.05, -0.02, 0.0, 0.01, 0.02, 0.03, 0.04])
        low = historical_cvar_loss(returns, confidence_level=0.5)
        high = historical_cvar_loss(returns, confidence_level=0.9)
        assert low is not None and high is not None
        assert high >= low - 1e-12

    def test_gain_only_sample_is_zero_loss(self):
        cvar = historical_cvar_loss(np.array([0.01, 0.02, 0.03, 0.04]), confidence_level=0.95)
        assert cvar == pytest.approx(0.0)

    def test_rolling_uses_only_last_window(self):
        # A large early loss must not affect a window that starts after it.
        returns = np.array([-0.90, 0.01, 0.01, 0.01])
        cvar_all = historical_cvar_loss(returns, confidence_level=0.8)
        cvar_roll = rolling_cvar_loss(returns, window=3, confidence_level=0.8)
        assert cvar_roll == pytest.approx(
            historical_cvar_loss(returns[-3:], confidence_level=0.8)
        )
        assert cvar_all > 0
        assert cvar_roll == pytest.approx(0.0)


class TestCVaRLookahead:
    def test_cvar_excludes_current_period_return(self):
        n_assets = 2
        lookback = 2
        returns = np.zeros((16, n_assets), dtype=np.float64)
        crash_t = 10
        returns[crash_t] = -0.50
        env = PortfolioEnv(
            returns,
            lookback_window=lookback,
            transaction_cost_bps=0.0,
            slippage_bps=0.0,
            cvar_penalty=1.0,
            cvar_window=8,
            cvar_confidence=0.95,
        )
        env.reset()
        info = None
        while env.current_step < crash_t:
            _, _, _, _, info = env.step(_equal(n_assets))
        assert env.current_step == crash_t
        assert info is not None
        # History so far is zeros; CVaR at the crash step must not include returns[crash_t].
        _, _, _, _, crash_info = env.step(_equal(n_assets))
        assert crash_info["net_return"] == pytest.approx(-0.50)
        assert crash_info["cvar"] == pytest.approx(0.0)
        assert crash_info["cvar_penalty"] == pytest.approx(0.0)
        # Next step may use the crash, which is now realized history.
        _, _, _, _, next_info = env.step(_equal(n_assets))
        assert next_info["cvar"] > 0.2
        expected = rolling_cvar_loss(
            np.array(env.net_return_history[:-1]),
            window=8,
            confidence_level=0.95,
            min_observations=2,
        )
        assert next_info["cvar"] == pytest.approx(expected)

    def test_reported_cvar_matches_history_excluding_current(self):
        rng = np.random.default_rng(7)
        returns = rng.normal(0.0, 0.01, size=(40, 4))
        env = PortfolioEnv(
            returns,
            lookback_window=5,
            transaction_cost_bps=0.0,
            cvar_window=10,
            cvar_confidence=0.9,
            cvar_penalty=0.5,
        )
        env.reset()
        done = False
        while not done:
            history_before = list(env.net_return_history)
            _, _, term, trunc, info = env.step(_equal(4))
            expected = rolling_cvar_loss(
                np.array(history_before, dtype=np.float64),
                window=10,
                confidence_level=0.9,
                min_observations=2,
            )
            if expected is None:
                assert info["cvar"] == pytest.approx(0.0)
                assert info["cvar_penalty"] == pytest.approx(0.0)
            else:
                assert info["cvar"] == pytest.approx(expected)
                assert info["cvar_penalty"] == pytest.approx(0.5 * expected)
            done = term or trunc


class TestRewardDecomposition:
    def test_components_add_up(self):
        rng = np.random.default_rng(3)
        returns = rng.normal(0.0, 0.015, size=(50, 8))
        env = PortfolioEnv(
            returns,
            lookback_window=5,
            transaction_cost_bps=10.0,
            slippage_bps=5.0,
            turnover_penalty=0.2,
            drawdown_penalty=0.5,
            cvar_penalty=0.3,
            cvar_window=8,
            max_position_size=0.25,
        )
        env.reset()
        done = False
        while not done:
            action = env.action_space.sample()
            _, reward, term, trunc, info = env.step(action)
            for key in DECOMPOSITION_KEYS:
                assert key in info, key
            assert info["total_trading_cost"] == pytest.approx(
                info["transaction_cost"] + info["slippage_cost"]
            )
            assert info["net_return"] == pytest.approx(
                info["gross_return"] - info["transaction_cost"] - info["slippage_cost"]
            )
            assert reward == pytest.approx(
                info["net_return"]
                - info["turnover_penalty"]
                - info["drawdown_penalty"]
                - info["cvar_penalty"]
            )
            assert info["reward"] == pytest.approx(reward)
            done = term or trunc


class TestDQNPositionConstraints:
    def test_every_discrete_action_respects_max_position(self):
        table = generate_discrete_allocations(
            8, granularity=0.25, max_position_size=0.25, max_actions=None
        )
        assert len(table) >= 2
        assert np.all(table >= -1e-12)
        assert np.all(table <= 0.25 + 1e-8)
        np.testing.assert_allclose(table.sum(axis=1), 1.0, atol=1e-10)

    def test_wrapper_rejects_invalid_table(self):
        returns = np.zeros((20, 8))
        env = PortfolioEnv(returns, lookback_window=2, max_position_size=0.25)
        bad = np.array([[1.0, 0, 0, 0, 0, 0, 0, 0], _equal(8)])
        with pytest.raises(ValueError, match="max_position"):
            DiscretePortfolioEnv(env, bad)

    def test_infeasible_grid_fails(self):
        with pytest.raises(ValueError):
            generate_discrete_allocations(8, granularity=0.25, max_position_size=0.1)

    def test_allocations_from_config_use_risk_cap(self):
        cfg = overlay_risk_aware(_default_config(), enabled=True)
        cfg["dqn"]["action_space"]["max_actions"] = 32
        table = allocations_from_config(cfg, n_assets=8)
        assert np.all(table <= 0.25 + 1e-8)
        np.testing.assert_allclose(table.sum(axis=1), 1.0, atol=1e-10)


class TestDrawdownHelper:
    def test_update_drawdown_matches_definition(self):
        peak = 100.0
        max_dd = 0.0
        state = update_drawdown(110.0, peak, max_dd)
        assert state.running_max == pytest.approx(110.0)
        assert state.current_drawdown == pytest.approx(0.0)
        assert state.magnitude == pytest.approx(0.0)
        state = update_drawdown(88.0, state.running_max, state.max_drawdown)
        assert state.current_drawdown == pytest.approx(88.0 / 110.0 - 1.0)
        assert state.max_drawdown == pytest.approx(88.0 / 110.0 - 1.0)
        assert state.magnitude == pytest.approx(abs(state.current_drawdown))


class TestApplyRiskVariant:
    def test_independent_toggles(self):
        base = _default_config()
        only_slip = apply_risk_variant(base, slippage=True, slippage_rate=0.0005)
        kwargs = resolve_risk_env_kwargs(only_slip)
        assert kwargs["max_position_size"] == pytest.approx(1.0)
        assert kwargs["slippage_bps"] == pytest.approx(5.0)
        assert kwargs["cvar_penalty"] == pytest.approx(0.0)
