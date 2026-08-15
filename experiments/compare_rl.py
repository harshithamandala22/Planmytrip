"""Compare PPO, SAC, and classical baselines on one held-out path.

Loads already-trained checkpoints. Does not retrain.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.dqn import evaluate_dqn, load_dqn
from src.agents.ppo import evaluate_ppo, load_ppo
from src.agents.ppo_data import generate_train_eval_returns
from src.agents.sac import evaluate_sac, load_sac
from src.evaluation.backtest import BacktestConfig, print_comparison_table
from src.evaluation.plots import save_all_baseline_plots
from src.evaluation.run_baselines import run_all_baselines
from src.utils.config import get_project_root, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PPO, SAC, and baselines")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--ppo-checkpoint",
        default=None,
        help="Path to PPO zip (default: results/ppo/smoke/ppo_model.zip)",
    )
    parser.add_argument(
        "--sac-checkpoint",
        default=None,
        help="Path to SAC zip (default: results/sac/smoke/sac_model.zip)",
    )
    parser.add_argument(
        "--dqn-checkpoint",
        default=None,
        help="Path to DQN zip (default: results/dqn/smoke/dqn_model.zip)",
    )
    parser.add_argument("--eval-seed", type=int, default=None)
    return parser.parse_args()


def _resolve_checkpoint(path: str | None, default_rel: str) -> Path | None:
    candidate = Path(path) if path else get_project_root() / default_rel
    if candidate.exists():
        return candidate
    zip_path = Path(str(candidate) + ".zip")
    if zip_path.exists():
        return zip_path
    return None


def main() -> None:
    args = parse_args()
    config = load_config(
        Path(args.config) if args.config else get_project_root() / "configs" / "default.yaml"
    )
    env_cfg = config["environment"]
    ev = config["evaluation"]
    eval_cfg = config["ppo"]["eval"]
    train_cfg = config["ppo"]["train"]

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

    results = run_all_baselines(eval_returns, bt_config, markowitz_kwargs=markowitz_kw)

    ppo_path = _resolve_checkpoint(args.ppo_checkpoint, "results/ppo/smoke/ppo_model.zip")
    sac_path = _resolve_checkpoint(args.sac_checkpoint, "results/sac/smoke/sac_model.zip")

    if ppo_path is not None:
        ppo_model = load_ppo(ppo_path)
        results.append(evaluate_ppo(ppo_model, eval_returns, config))
        print(f"Loaded PPO: {ppo_path}")
    else:
        print("PPO checkpoint not found — skipping PPO (run experiments/smoke_ppo.py first).")

    if sac_path is not None:
        sac_model = load_sac(sac_path)
        results.append(evaluate_sac(sac_model, eval_returns, config))
        print(f"Loaded SAC: {sac_path}")
    else:
        print("SAC checkpoint not found — skipping SAC (run experiments/smoke_sac.py first).")

    dqn_path = _resolve_checkpoint(args.dqn_checkpoint, "results/dqn/smoke/dqn_model.zip")
    if dqn_path is not None:
        dqn_model, dqn_table = load_dqn(dqn_path)
        results.append(evaluate_dqn(dqn_model, dqn_table, eval_returns, config))
        print(f"Loaded DQN: {dqn_path}  (n_actions={len(dqn_table)})")
    else:
        print("DQN checkpoint not found — skipping DQN (run experiments/smoke_dqn.py first).")

    print("=" * 60)
    print("PPO vs SAC vs DQN vs Baselines (same eval path, same costs)")
    print("=" * 60)
    print(f"Eval seed: {eval_seed}  Days: {len(eval_returns)}")
    print_comparison_table(results)
    print(
        "\nSmoke-trained RL agents are not a research ranking. "
        "DQN uses a discrete allocation set; PPO/SAC use continuous weights."
    )

    out_dir = get_project_root() / "results" / "rl_comparison"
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
