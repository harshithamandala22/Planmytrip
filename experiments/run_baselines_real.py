"""Phase 4: baseline comparison on real historical ETF data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

from src.data.real_data import load_cached_dataset
from src.evaluation.backtest import BacktestConfig, print_comparison_table
from src.evaluation.plots import save_all_baseline_plots
from src.evaluation.run_baselines import run_all_baselines
from src.utils.config import get_project_root, load_config


def main() -> None:
    config = load_config(get_project_root() / "configs" / "default.yaml")
    env_cfg = config["environment"]
    eval_cfg = config["evaluation"]
    baseline_cfg = config["baselines"]
    period = baseline_cfg["evaluation"]["real_data"]

    print("=" * 70)
    print("Phase 4 — Real Historical Baseline Evaluation")
    print("=" * 70)

    dataset = load_cached_dataset(
        config["data"]["cache_path"],
        config["data"]["metadata_path"],
    )
    returns_df = dataset["returns_df"]
    mask = (returns_df.index >= period["start_date"]) & (
        returns_df.index <= period["end_date"]
    )
    slice_df = returns_df.loc[mask]
    if slice_df.empty:
        raise ValueError(
            f"No data in period {period['start_date']} to {period['end_date']}. "
            "Download data first via experiments/smoke_real_data.py"
        )

    returns_data = slice_df.to_numpy()
    print(f"\nEvaluation period: {slice_df.index[0].date()} -> {slice_df.index[-1].date()}")
    print(f"Observations: {len(slice_df)}")
    print(f"Tickers: {list(slice_df.columns)}")

    bt_config = BacktestConfig(
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        slippage_bps=env_cfg.get("slippage_bps", 0.0),
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
        confidence_level=eval_cfg["confidence_level"],
    )

    results = run_all_baselines(
        returns_data,
        bt_config,
        markowitz_kwargs=baseline_cfg["markowitz"],
    )

    print("\nStrategy Comparison:")
    print_comparison_table(results)

    out_dir = get_project_root() / "results" / "baselines_real"
    save_all_baseline_plots(
        results,
        out_dir,
        asset_labels=list(slice_df.columns),
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
    )
    plt.close("all")
    print(f"\nPlots saved to: {out_dir}")
    print("\nReal baseline evaluation completed.")


if __name__ == "__main__":
    main()
