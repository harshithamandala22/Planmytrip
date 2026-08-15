"""Phase 5 PPO smoke test: short train, save/load, evaluate, compare Equal Weight."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.agents.ppo import evaluate_ppo, load_ppo, rollout_env, train_ppo
from src.agents.ppo_data import generate_train_eval_returns, overlay_ppo_smoke_config
from src.baselines.equal_weight import run_equal_weight
from src.evaluation.backtest import print_comparison_table
from src.evaluation.run_baselines import run_all_baselines
from src.utils.config import get_project_root, load_config
from src.evaluation.backtest import BacktestConfig


def _assert_finite(name: str, arr: np.ndarray) -> None:
    if not np.isfinite(arr).all():
        raise RuntimeError(f"Non-finite values in {name}")


def main() -> None:
    config = overlay_ppo_smoke_config(load_config(get_project_root() / "configs" / "default.yaml"))
    ppo_cfg = config["ppo"]
    smoke = ppo_cfg["smoke"]
    env_cfg = config["environment"]
    eval_cfg = config["evaluation"]

    train_seed = int(smoke["train_seed"])
    eval_seed = int(smoke["eval_seed"])
    n_train = int(smoke["n_trajectories"])
    traj_len = int(smoke["trajectory_length"])
    timesteps = int(smoke["total_timesteps"])

    print("=" * 60)
    print("Phase 5 PPO Smoke Test")
    print("=" * 60)
    print(f"Train seed: {train_seed}  Eval seed: {eval_seed}")
    print(f"Train trajectories: {n_train} x {traj_len}")
    print(f"Lookback: {env_cfg['lookback_window']}")
    print(f"Timesteps: {timesteps}")

    train_paths, eval_returns = generate_train_eval_returns(
        config,
        n_train=n_train,
        train_length=traj_len,
        train_seed=train_seed,
        eval_seed=eval_seed,
        eval_length=traj_len,
    )

    output_dir = get_project_root() / "results" / "ppo" / "smoke"
    train_result = train_ppo(
        train_paths,
        config,
        seed=train_seed,
        total_timesteps=timesteps,
        output_dir=output_dir,
    )
    print(f"\nCheckpoint saved: {train_result['checkpoint_path']}")
    print(f"Episode rewards recorded: {len(train_result['episode_rewards'])}")

    loaded = load_ppo(train_result["checkpoint_path"])
    print("Checkpoint reload: OK")

    env_rollout = rollout_env(loaded, eval_returns, config, seed=eval_seed, deterministic=True)
    _assert_finite("env rewards", env_rollout["rewards"])
    _assert_finite("env returns", env_rollout["returns"])
    _assert_finite("env values", env_rollout["values"])
    print("Env rollout: all rewards/returns/values finite")

    ppo_bt = evaluate_ppo(loaded, eval_returns, config, deterministic=True)
    _assert_finite("backtest returns", ppo_bt.returns)
    _assert_finite("backtest values", ppo_bt.values)

    metrics = ppo_bt.metrics
    print("\nPPO backtest metrics (held-out synthetic path):")
    print(f"  total timesteps:     {timesteps}")
    print(f"  final portfolio value: ${metrics['final_value']:,.2f}")
    print(f"  CAGR:                {metrics['cagr']:.6f}")
    print(f"  Sharpe:              {metrics['sharpe']:.6f}")
    print(f"  max drawdown:        {metrics['max_drawdown']:.6f}")
    print(f"  avg turnover:        {metrics['avg_turnover']:.6f}")

    ew = run_equal_weight(
        eval_returns,
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        slippage_bps=env_cfg.get("slippage_bps", 0.0),
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
    )
    print("\nEqual Weight on the SAME evaluation path:")
    print(f"  final portfolio value: ${ew['metrics']['final_value']:,.2f}")
    print(f"  CAGR:                {ew['metrics']['cagr']:.6f}")
    print(f"  Sharpe:              {ew['metrics']['sharpe']:.6f}")
    print(f"  max drawdown:        {ew['metrics']['max_drawdown']:.6f}")
    print(f"  avg turnover:        {ew['metrics']['avg_turnover']:.6f}")

    bt_config = BacktestConfig(
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        slippage_bps=env_cfg.get("slippage_bps", 0.0),
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
        confidence_level=eval_cfg.get("confidence_level", 0.95),
    )
    markowitz_kw = config["baselines"]["markowitz"].copy()
    markowitz_kw["estimation_window"] = min(markowitz_kw["estimation_window"], traj_len // 2)
    results = run_all_baselines(eval_returns, bt_config, markowitz_kwargs=markowitz_kw)
    results.append(ppo_bt)
    print("\nAll strategies on the same held-out synthetic path:")
    print_comparison_table(results)
    print(
        "\nThis smoke run is a pipeline check only. "
        "Do not treat short-training PPO vs Equal Weight as a research result."
    )

    summary = {
        "timesteps": timesteps,
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "checkpoint": train_result["checkpoint_path"],
        "reload_ok": True,
        "ppo_metrics": ppo_bt.metrics,
        "equal_weight_metrics": ew["metrics"],
    }
    with open(output_dir / "smoke_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nSaved summary to {output_dir / 'smoke_summary.json'}")
    print("PPO smoke test completed successfully.")


if __name__ == "__main__":
    main()
