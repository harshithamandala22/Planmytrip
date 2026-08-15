"""Train a PPO portfolio agent from configs/default.yaml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.ppo import train_ppo
from src.agents.ppo_data import generate_train_eval_returns, overlay_ppo_smoke_config
from src.risk.config import overlay_risk_aware, resolve_risk_env_kwargs
from src.utils.config import get_project_root, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO portfolio agent")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="Override training seed")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total timesteps")
    parser.add_argument("--smoke", action="store_true", help="Use small smoke-test settings")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated seeds for multi-seed training (e.g. 42,43,44)",
    )
    parser.add_argument(
        "--risk-aware",
        action="store_true",
        help="Apply risk.max_position. Other risk.* enabled flags still control penalties.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config) if args.config else get_project_root() / "configs" / "default.yaml"
    config = load_config(config_path)
    if args.smoke:
        config = overlay_ppo_smoke_config(config)
    if args.risk_aware:
        config = overlay_risk_aware(config, enabled=True)

    ppo_cfg = config["ppo"]
    train_cfg = ppo_cfg["train"] if not args.smoke else ppo_cfg["smoke"]
    eval_cfg = ppo_cfg["eval"]

    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = list(ppo_cfg.get("seeds", [config["seed"]]))
        if args.smoke:
            seeds = [int(train_cfg.get("train_seed", seeds[0]))]

    n_train = int(train_cfg["n_trajectories"])
    train_len = int(train_cfg["trajectory_length"])
    eval_seed = int(eval_cfg.get("seed", ppo_cfg["smoke"]["eval_seed"]))
    eval_len = int(eval_cfg.get("trajectory_length", train_len))

    print("=" * 60)
    print("PPO Training")
    print("=" * 60)
    env_kwargs = resolve_risk_env_kwargs(config)
    print(f"Seeds: {seeds}")
    print(f"Train trajectories: {n_train} x {train_len} days")
    print(f"Eval seed (unused during training): {eval_seed}")
    print(f"risk_aware: {bool(config.get('risk_aware', False))}")
    print(f"max_position: {env_kwargs['max_position_size']}")
    print(f"slippage_bps: {env_kwargs['slippage_bps']}")
    print(
        "penalties: "
        f"turnover={env_kwargs['turnover_penalty']}, "
        f"drawdown={env_kwargs['drawdown_penalty']}, "
        f"cvar={env_kwargs['cvar_penalty']}"
    )

    for seed in seeds:
        train_paths, _ = generate_train_eval_returns(
            config,
            n_train=n_train,
            train_length=train_len,
            train_seed=seed,
            eval_seed=eval_seed,
            eval_length=eval_len,
        )
        output_dir = get_project_root() / ppo_cfg["checkpoint_path"] / f"seed_{seed}"
        result = train_ppo(
            train_paths,
            config,
            seed=seed,
            total_timesteps=args.timesteps,
            output_dir=output_dir,
        )
        print(f"\nSeed {seed}:")
        print(f"  timesteps:  {result['total_timesteps']}")
        print(f"  checkpoint: {result['checkpoint_path']}")
        print(f"  episodes:   {len(result['episode_rewards'])}")
        if len(result["episode_rewards"]) > 0:
            print(f"  last ep reward: {result['episode_rewards'][-1]:.6f}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
