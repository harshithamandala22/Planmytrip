"""Phase 7 DQN smoke test: discrete actions, short train, save/load, evaluate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.agents.discrete_actions import allocations_from_config, describe_action_space
from src.agents.dqn import (
    evaluate_dqn,
    load_dqn,
    overlay_dqn_smoke_config,
    rollout_dqn,
    train_dqn,
)
from src.agents.ppo_data import generate_train_eval_returns
from src.utils.config import get_project_root, load_config


def _assert_finite(name: str, arr: np.ndarray) -> None:
    if not np.isfinite(arr).all():
        raise RuntimeError(f"Non-finite values in {name}")


def main() -> None:
    config = overlay_dqn_smoke_config(load_config(get_project_root() / "configs" / "default.yaml"))
    dqn_cfg = config["dqn"]
    smoke = dqn_cfg["smoke"]
    gran = float(dqn_cfg["action_space"]["granularity"])

    train_seed = int(smoke["train_seed"])
    eval_seed = int(smoke["eval_seed"])
    n_train = int(smoke["n_trajectories"])
    traj_len = int(smoke["trajectory_length"])
    timesteps = int(smoke["total_timesteps"])
    n_assets = int(config["gbm"]["n_assets"])

    table = allocations_from_config(config, n_assets)
    info = describe_action_space(table, gran)

    print("=" * 60)
    print("Phase 7 DQN Smoke Test")
    print("=" * 60)
    print(f"Train seed: {train_seed}  Eval seed: {eval_seed}")
    print(f"Granularity: {gran}")
    print(f"Number of discrete actions: {info['n_actions']}")
    print("Sample action index -> weights:")
    for idx in [0, 1, min(5, len(table) - 1), len(table) - 1]:
        print(f"  {idx:3d}: {np.round(table[idx], 4)}")

    train_paths, eval_returns = generate_train_eval_returns(
        config,
        n_train=n_train,
        train_length=traj_len,
        train_seed=train_seed,
        eval_seed=eval_seed,
        eval_length=traj_len,
    )

    output_dir = get_project_root() / "results" / "dqn" / "smoke"
    train_result = train_dqn(
        train_paths,
        config,
        seed=train_seed,
        total_timesteps=timesteps,
        output_dir=output_dir,
        action_table=table,
    )
    print(f"\nCheckpoint saved: {train_result['checkpoint_path']}")

    loaded, loaded_table = load_dqn(train_result["checkpoint_path"])
    np.testing.assert_allclose(loaded_table, table)
    print("Checkpoint reload: OK")

    env_rollout = rollout_dqn(
        loaded, loaded_table, eval_returns, config, seed=eval_seed, deterministic=True
    )
    _assert_finite("env rewards", env_rollout["rewards"])
    _assert_finite("env returns", env_rollout["returns"])
    _assert_finite("env values", env_rollout["values"])
    print("Env rollout: all rewards/returns/values finite")

    dqn_bt = evaluate_dqn(loaded, loaded_table, eval_returns, config, deterministic=True)
    _assert_finite("backtest returns", dqn_bt.returns)
    _assert_finite("backtest values", dqn_bt.values)
    metrics = dqn_bt.metrics

    print("\nDQN backtest metrics (held-out synthetic path):")
    print(f"  n_actions:             {len(table)}")
    print(f"  total timesteps:       {timesteps}")
    print(f"  final portfolio value: ${metrics['final_value']:,.2f}")
    print(f"  CAGR:                  {metrics['cagr']:.6f}")
    print(f"  Sharpe:                {metrics['sharpe']:.6f}")
    print(f"  max drawdown:          {metrics['max_drawdown']:.6f}")
    print(f"  avg turnover:          {metrics['avg_turnover']:.6f}")
    print(
        "\nThis smoke run is a pipeline check only. "
        "DQN uses a discrete action set and is not comparable 1:1 with PPO/SAC."
    )

    summary = {
        "n_actions": int(len(table)),
        "granularity": gran,
        "timesteps": timesteps,
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "checkpoint": train_result["checkpoint_path"],
        "reload_ok": True,
        "dqn_metrics": metrics,
    }
    with open(output_dir / "smoke_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nSaved summary to {output_dir / 'smoke_summary.json'}")
    print("DQN smoke test completed successfully.")


if __name__ == "__main__":
    main()
