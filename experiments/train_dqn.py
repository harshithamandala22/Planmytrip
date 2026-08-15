"""Train a DQN portfolio agent from configs/default.yaml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.discrete_actions import allocations_from_config
from src.agents.dqn import overlay_dqn_smoke_config, train_dqn
from src.agents.ppo_data import generate_train_eval_returns
from src.utils.config import get_project_root, load_config


def _parse_seeds(args: argparse.Namespace, config: dict, smoke: bool) -> list[int]:
    if args.seeds:
        seeds: list[int] = []
        for item in args.seeds:
            seeds.extend(int(s.strip()) for s in str(item).split(",") if s.strip())
        return seeds
    if args.seed is not None:
        return [args.seed]
    dqn_cfg = config["dqn"]
    if smoke:
        return [int(dqn_cfg["smoke"].get("train_seed", 42))]
    return list(dqn_cfg.get("seeds", [config["seed"]]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DQN portfolio agent")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seeds", nargs="*", default=None, help="e.g. --seeds 42 43 44")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config) if args.config else get_project_root() / "configs" / "default.yaml"
    config = load_config(config_path)
    if args.smoke:
        config = overlay_dqn_smoke_config(config)

    dqn_cfg = config["dqn"]
    train_cfg = dqn_cfg["smoke"] if args.smoke else dqn_cfg["train"]
    eval_cfg = dqn_cfg["eval"]
    seeds = _parse_seeds(args, config, args.smoke)

    n_train = int(train_cfg["n_trajectories"])
    train_len = int(train_cfg["trajectory_length"])
    eval_seed = int(eval_cfg.get("seed", dqn_cfg["smoke"]["eval_seed"]))
    eval_len = int(eval_cfg.get("trajectory_length", train_len))
    n_assets = int(config["gbm"]["n_assets"])
    table = allocations_from_config(config, n_assets)

    print("=" * 60)
    print("DQN Training (discrete allocations)")
    print("=" * 60)
    print(f"Seeds: {seeds}")
    print(f"Discrete actions: {len(table)}")
    print(f"Granularity: {dqn_cfg['action_space']['granularity']}")
    print(f"Train trajectories: {n_train} x {train_len} days")
    print(f"Eval seed (unused during training): {eval_seed}")

    for seed in seeds:
        train_paths, _ = generate_train_eval_returns(
            config,
            n_train=n_train,
            train_length=train_len,
            train_seed=seed,
            eval_seed=eval_seed,
            eval_length=eval_len,
        )
        output_dir = get_project_root() / dqn_cfg["checkpoint_path"] / f"seed_{seed}"
        result = train_dqn(
            train_paths,
            config,
            seed=seed,
            total_timesteps=args.timesteps,
            output_dir=output_dir,
            action_table=table,
        )
        print(f"\nSeed {seed}:")
        print(f"  timesteps:  {result['total_timesteps']}")
        print(f"  checkpoint: {result['checkpoint_path']}")
        print(f"  n_actions:  {result['n_actions']}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
