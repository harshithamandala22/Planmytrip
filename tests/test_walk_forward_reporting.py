"""Regression tests: multi-seed walk-forward reporting must not mix seeds."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import BacktestResult
from src.evaluation.metrics import cagr, sharpe_ratio
from src.walk_forward.folds import WalkForwardFold
from src.walk_forward.plots import representative_seed, save_standard_plots
from src.walk_forward.reporting import (
    build_headline_rows,
    fold_dimension_summary,
    fold_row,
    metrics_json_path,
    save_tables,
    seed_aggregate,
    seed_row_from_stitched,
    stitch_per_seed,
    stitch_results,
    write_json,
)


def _result(returns: np.ndarray, name: str = "ppo_base") -> BacktestResult:
    r = np.asarray(returns, dtype=np.float64)
    wealth = 100_000.0 * np.cumprod(1.0 + r)
    values = np.concatenate([[100_000.0], wealth])
    n = len(r)
    w = np.array([0.5, 0.5], dtype=np.float64)
    return BacktestResult(
        strategy_name=name,
        returns=r,
        values=values,
        weights=[w.copy() for _ in range(n + 1)],
        turnovers=np.zeros(n),
        transaction_costs=np.zeros(n),
        slippage_costs=np.zeros(n),
        metrics={},
    )


def _fold(fold_id: int) -> WalkForwardFold:
    return WalkForwardFold(
        fold_id=fold_id,
        train_start=0,
        train_end=10,
        val_start=10,
        val_end=12,
        test_start=12,
        test_end=15,
        train_start_label="2010-01-01",
        train_end_label="2014-12-31",
        val_start_label="2015-01-02",
        val_end_label="2015-12-31",
        test_start_label=f"201{5 + fold_id}-01-02",
        test_end_label=f"201{5 + fold_id}-12-31",
    )


class TestMultiSeedStitching:
    def test_1_two_seeds_produce_separate_stitched_paths(self):
        s42_f1 = _result([0.01, 0.02], "ppo_base")
        s42_f2 = _result([0.03], "ppo_base")
        s43_f1 = _result([0.10, 0.20], "ppo_base")
        s43_f2 = _result([0.30], "ppo_base")
        grouped = {
            ("ppo_base", 42): [s42_f1, s42_f2],
            ("ppo_base", 43): [s43_f1, s43_f2],
        }
        stitched = stitch_per_seed(grouped, initial_value=100_000.0)
        np.testing.assert_allclose(stitched[("ppo_base", 42)].returns, [0.01, 0.02, 0.03])
        np.testing.assert_allclose(stitched[("ppo_base", 43)].returns, [0.10, 0.20, 0.30])
        assert len(stitched) == 2

    def test_2_combined_output_is_not_interleaved_seeds(self):
        s42_f1 = _result([0.01, 0.02])
        s42_f2 = _result([0.03])
        s43_f1 = _result([0.10, 0.20])
        s43_f2 = _result([0.30])
        buggy = stitch_results(
            [s42_f1, s43_f1, s42_f2, s43_f2],
            strategy_name="ppo_base",
            initial_value=100_000.0,
        )
        stitched = stitch_per_seed(
            {
                ("ppo_base", 42): [s42_f1, s42_f2],
                ("ppo_base", 43): [s43_f1, s43_f2],
            },
            initial_value=100_000.0,
        )
        interleaved = np.array([0.01, 0.02, 0.10, 0.20, 0.03, 0.30])
        np.testing.assert_allclose(buggy.returns, interleaved)
        for path in stitched.values():
            assert len(path.returns) != len(interleaved)
            assert list(path.returns) != list(interleaved)

    def test_3_seed_level_metrics_are_independent(self):
        stitched = stitch_per_seed(
            {
                ("ppo_base", 42): [_result([0.01, 0.02, 0.03])],
                ("ppo_base", 43): [_result([-0.01, -0.02, -0.03])],
            },
            initial_value=100_000.0,
        )
        m42 = stitched[("ppo_base", 42)].metrics
        m43 = stitched[("ppo_base", 43)].metrics
        assert m42["cagr"] == pytest.approx(cagr(stitched[("ppo_base", 42)].returns))
        assert m42["sharpe"] == pytest.approx(
            sharpe_ratio(stitched[("ppo_base", 42)].returns)
        )
        assert m42["cagr"] > 0
        assert m43["cagr"] < 0
        assert m42["cagr"] != pytest.approx(m43["cagr"])

    def test_4_seed_aggregation_is_mean_std_of_seed_metrics(self):
        stitched = stitch_per_seed(
            {
                ("ppo_base", 42): [_result([0.01, 0.00, 0.01])],
                ("ppo_base", 43): [_result([0.02, 0.00, 0.02])],
                ("ppo_base", 44): [_result([0.00, 0.00, 0.00])],
            },
            initial_value=100_000.0,
        )
        rows = [
            seed_row_from_stitched(st, strategy="ppo_base", seed=seed, n_folds=2)
            for (_name, seed), st in stitched.items()
        ]
        agg = seed_aggregate(pd.DataFrame(rows))
        cagrs = [r["cagr"] for r in rows]
        sharpes = [r["sharpe"] for r in rows]
        row = agg.iloc[0]
        assert row["n_seeds"] == 3
        assert row["cagr_mean"] == pytest.approx(float(np.mean(cagrs)))
        assert row["cagr_std"] == pytest.approx(float(np.std(cagrs, ddof=1)))
        assert row["sharpe_mean"] == pytest.approx(float(np.mean(sharpes)))
        assert row["aggregation"] == "mean_std_across_seeds"
        for col in (
            "volatility",
            "sortino",
            "max_drawdown",
            "calmar",
            "cvar",
            "avg_turnover",
            "total_transaction_costs",
            "total_slippage",
            "final_value",
        ):
            assert f"{col}_mean" in row
            assert f"{col}_std" in row

    def test_5_changing_seed_43_does_not_change_seed_42(self):
        s42 = [_result([0.01, 0.02]), _result([0.03])]
        s43_a = [_result([0.10, 0.20]), _result([0.30])]
        s43_b = [_result([0.99, 0.99]), _result([0.99])]
        a = stitch_per_seed(
            {("ppo_base", 42): s42, ("ppo_base", 43): s43_a},
            initial_value=100_000.0,
        )
        b = stitch_per_seed(
            {("ppo_base", 42): s42, ("ppo_base", 43): s43_b},
            initial_value=100_000.0,
        )
        np.testing.assert_allclose(a[("ppo_base", 42)].returns, b[("ppo_base", 42)].returns)
        assert a[("ppo_base", 42)].metrics["cagr"] == pytest.approx(
            b[("ppo_base", 42)].metrics["cagr"]
        )
        assert not np.allclose(a[("ppo_base", 43)].returns, b[("ppo_base", 43)].returns)


class TestNoOverwriteAndDimensions:
    def test_6_seed_specific_json_is_not_overwritten(self, tmp_path):
        fdir = tmp_path / "fold_001"
        p42 = metrics_json_path(fdir, "ppo_base", 42)
        p43 = metrics_json_path(fdir, "ppo_base", 43)
        write_json(p42, {"seed": 42, "cagr": 0.11})
        write_json(p43, {"seed": 43, "cagr": 0.22})
        assert p42.exists() and p43.exists()
        assert p42 != p43
        with open(p42, encoding="utf-8") as f:
            assert json.load(f)["cagr"] == 0.11
        with open(p43, encoding="utf-8") as f:
            assert json.load(f)["cagr"] == 0.22

    def test_7_eleven_folds_three_seeds_not_thirty_three_folds(self, tmp_path):
        fold_rows = []
        seed_groups: dict[tuple[str, int], list[BacktestResult]] = {
            ("ppo_base", 42): [],
            ("ppo_base", 43): [],
            ("ppo_base", 44): [],
        }
        rng = np.random.default_rng(0)
        for fold_id in range(1, 12):
            fold = _fold(fold_id)
            for seed in (42, 43, 44):
                ret = rng.normal(0.0004, 0.01, size=5)
                result = _result(ret)
                fold_rows.append(fold_row(fold, "ppo_base", result, seed=seed, variant="base"))
                seed_groups[("ppo_base", seed)].append(result)
        dims = fold_dimension_summary(fold_rows, "ppo_base")
        assert dims["n_folds"] == 11
        assert dims["n_seeds"] == 3
        assert len(fold_rows) == 33

        stitched = stitch_per_seed(seed_groups, initial_value=100_000.0)
        seed_rows = [
            seed_row_from_stitched(st, strategy="ppo_base", seed=seed, n_folds=11)
            for (_name, seed), st in stitched.items()
        ]
        headline = build_headline_rows(
            n_folds=11,
            baseline_stitched_rows=[],
            seed_rows=seed_rows,
            test_period="2016 to 2026",
            training_timesteps={"ppo": 20000},
        )
        assert len(headline) == 1
        assert int(headline[0]["n_folds"]) == 11
        assert int(headline[0]["n_seeds"]) == 3
        assert int(headline[0]["n_folds"]) != 33
        paths = save_tables(
            tmp_path / "out",
            fold_rows,
            n_folds=11,
            seed_rows=seed_rows,
            test_period="2016 to 2026",
            training_timesteps={"ppo": 20000},
        )
        agg = pd.read_csv(paths["aggregate_results"])
        assert int(agg.iloc[0]["n_folds"]) == 11
        assert int(agg.iloc[0]["n_seeds"]) == 3

    def test_8_multi_seed_plots_are_per_seed_or_labeled_representative(self, tmp_path):
        stitched = stitch_per_seed(
            {
                ("ppo_base", 42): [_result([0.01, 0.02, 0.01])],
                ("ppo_base", 43): [_result([0.02, 0.01, 0.02])],
            },
            initial_value=100_000.0,
        )
        baselines = {"equal_weight": _result([0.00, 0.00, 0.00], "equal_weight")}
        manifest = save_standard_plots(
            tmp_path / "plots",
            baselines,
            seed_stitched=stitched,
            boundaries=[1],
            configured_seeds=[42, 43],
            headline_comparison=[
                ("equal_weight", 0.0, 0.0),
                ("ppo_base (mean of 2 seeds)", 0.1, 0.05),
            ],
        )
        labels = manifest["wealth_drawdown_series"]
        assert any("seed 42" in x for x in labels)
        assert any("seed 43" in x for x in labels)
        assert manifest["seeds_concatenated"] is False
        assert "first configured seed" in (manifest["representative_series"] or "")
        assert "42" in (manifest["representative_series"] or "")
        assert representative_seed([42, 43, 44]) == 42


class TestFoldRowIdentity:
    def test_fold_row_keeps_fold_and_seed_separate(self):
        row = fold_row(_fold(2), "ppo_base", _result([0.01]), seed=43, variant="base")
        assert row["fold_id"] == 2
        assert row["seed"] == 43
        assert row["train_start"]
        assert row["test_end"]
        assert row["strategy"] == "ppo_base"
