"""Evaluate a saved PPO model without further training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.ppo import evaluate_ppo, load_ppo
from src.agents.ppo_data import generate_train_eval_returns
from src.evaluation.backtest import print_comparison_table
from src.evaluation.run_baselines import run_all_baselines
from src.utils.config import get_project_root, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO agent")
    parser.add_argument("--checkpoint", required=True, help="Path to ppo_model.zip")
    parser.add_argument("--config", default=None)
    parser.add_argument("--compare", action="store_true", help="Compare with classical baselines")
    parser.add_argument("--eval-seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config) if args.config else get_project_root() / "configs" / "default.yaml"
    config = load_config(config_path)
    ppo_cfg = config["ppo"]
    eval_cfg = ppo_cfg["eval"]
    train_cfg = ppo_cfg["train"]

    eval_seed = args.eval_seed if args.eval_seed is not None else int(eval_cfg["seed"])
    train_seed = int(train_cfg.get("seed", ppo_cfg["smoke"]["train_seed"]))
    _, eval_returns = generate_train_eval_returns(
        config,
        n_train=1,
        train_length=int(eval_cfg["trajectory_length"]),
        train_seed=train_seed,
        eval_seed=eval_seed,
        eval_length=int(eval_cfg["trajectory_length"]),
    )

    model = load_ppo(args.checkpoint)
    ppo_result = evaluate_ppo(model, eval_returns, config)

    print("=" * 60)
    print("PPO Evaluation (held-out synthetic path)")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Eval seed:  {eval_seed}")
    for k, v in ppo_result.metrics.items():
        print(f"  {k}: {v:.6f}")

    if args.compare:
        from src.evaluation.backtest import BacktestConfig

        env_cfg = config["environment"]
        ev = config["evaluation"]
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
        results = run_all_baselines(eval_returns, bt_config, markowitz_kwargs=markowitz_kw)
        results.append(ppo_result)
        print("\nComparison on the same evaluation path:")
        print_comparison_table(results)

    out_dir = Path(args.checkpoint).resolve().parent
    metrics_path = out_dir / "eval_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(ppo_result.metrics, f, indent=2)
    print(f"\nSaved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
