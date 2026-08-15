"""Compare PPO with Equal Weight, Buy & Hold, and Markowitz on one dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.ppo import evaluate_ppo, load_ppo
from src.agents.ppo_data import generate_train_eval_returns
from src.evaluation.backtest import BacktestConfig, print_comparison_table
from src.evaluation.plots import save_all_baseline_plots
from src.evaluation.run_baselines import run_all_baselines
from src.utils.config import get_project_root, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PPO vs classical baselines")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--eval-seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(
        Path(args.config) if args.config else get_project_root() / "configs" / "default.yaml"
    )
    ppo_cfg = config["ppo"]
    eval_cfg = ppo_cfg["eval"]
    train_cfg = ppo_cfg["train"]
    env_cfg = config["environment"]
    ev = config["evaluation"]

    eval_seed = args.eval_seed if args.eval_seed is not None else int(eval_cfg["seed"])
    _, eval_returns = generate_train_eval_returns(
        config,
        n_train=1,
        train_length=int(eval_cfg["trajectory_length"]),
        train_seed=int(train_cfg.get("seed", 42)),
        eval_seed=eval_seed,
        eval_length=int(eval_cfg["trajectory_length"]),
    )

    bt_config = BacktestConfig(
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        slippage_bps=env_cfg.get("slippage_bps", 0.0),
        risk_free_rate=ev["risk_free_rate"],
        trading_days_per_year=ev["trading_days_per_year"],
        confidence_level=ev.get("confidence_level", 0.95),
    )
    markowitz_kw = config["baselines"]["markowitz"].copy()
    markowitz_kw["estimation_window"] = min(
        markowitz_kw["estimation_window"], len(eval_returns) // 2
    )

    model = load_ppo(args.checkpoint)
    ppo_result = evaluate_ppo(model, eval_returns, config)
    results = run_all_baselines(eval_returns, bt_config, markowitz_kwargs=markowitz_kw)
    results.append(ppo_result)

    print("=" * 60)
    print("PPO vs Baselines (same synthetic eval path, same costs)")
    print("=" * 60)
    print(f"Eval seed: {eval_seed}  Days: {len(eval_returns)}")
    print_comparison_table(results)

    out_dir = get_project_root() / "results" / "ppo" / "comparison"
    save_all_baseline_plots(
        results,
        out_dir,
        asset_labels=config["gbm"]["asset_names"],
        risk_free_rate=ev["risk_free_rate"],
        trading_days_per_year=ev["trading_days_per_year"],
    )
    print(f"\nPlots saved to {out_dir}")


if __name__ == "__main__":
    main()
