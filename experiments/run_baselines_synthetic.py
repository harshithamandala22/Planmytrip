"""Phase 4: baseline comparison on correlated synthetic GBM data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.data.gbm import GBMParameters, generate_trajectory
from src.evaluation.backtest import BacktestConfig, print_comparison_table
from src.evaluation.plots import save_all_baseline_plots
from src.evaluation.run_baselines import run_all_baselines
from src.utils.config import get_project_root, load_config


def main() -> None:
    config = load_config(get_project_root() / "configs" / "default.yaml")
    env_cfg = config["environment"]
    eval_cfg = config["evaluation"]
    baseline_cfg = config["baselines"]
    syn_cfg = baseline_cfg["evaluation"]["synthetic"]

    print("=" * 70)
    print("Phase 4 — Synthetic GBM Baseline Evaluation")
    print("=" * 70)

    params = GBMParameters.from_config(config)
    traj_len = int(syn_cfg.get("trajectory_length", 504))
    seed = int(syn_cfg.get("seed", config["seed"]))
    rng = np.random.default_rng(seed)

    returns_data = generate_trajectory(
        params.expected_returns,
        params.volatilities,
        traj_len,
        params.dt,
        rng,
        chol=params.cholesky_factor,
    )

    print(f"\nSynthetic path length: {traj_len} days")
    print(f"Seed: {seed}")
    print(f"Asset names: {config['gbm']['asset_names']}")

    bt_config = BacktestConfig(
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        slippage_bps=env_cfg.get("slippage_bps", 0.0),
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
        confidence_level=eval_cfg["confidence_level"],
    )

    markowitz_kw = baseline_cfg["markowitz"].copy()
    markowitz_kw["estimation_window"] = min(
        markowitz_kw["estimation_window"], traj_len // 2
    )

    results = run_all_baselines(
        returns_data,
        bt_config,
        markowitz_kwargs=markowitz_kw,
    )

    print("\nStrategy Comparison:")
    print_comparison_table(results)

    out_dir = get_project_root() / "results" / "baselines_synthetic"
    save_all_baseline_plots(
        results,
        out_dir,
        asset_labels=config["gbm"]["asset_names"],
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
    )
    plt.close("all")
    print(f"\nPlots saved to: {out_dir}")
    print("\nSynthetic baseline evaluation completed.")


if __name__ == "__main__":
    main()
