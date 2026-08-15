"""Train a SAC portfolio agent from configs/default.yaml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.ppo_data import generate_train_eval_returns
from src.agents.sac import overlay_sac_smoke_config, train_sac
from src.risk.config import overlay_risk_aware, resolve_risk_env_kwargs
from src.utils.config import get_project_root, load_config


def _parse_seeds(args: argparse.Namespace, config: dict, smoke: bool) -> list[int]:
    if args.seeds:
        seeds: list[int] = []
        for item in args.seeds:
            seeds.extend(int(s.strip()) for s in str(item).split(",") if s.strip())
        return seeds
    if args.seed is not None:
        return [args.seed]
    sac_cfg = config["sac"]
    if smoke:
        return [int(sac_cfg["smoke"].get("train_seed", 42))]
    return list(sac_cfg.get("seeds", [config["seed"]]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAC portfolio agent")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="Override training seed")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total timesteps")
    parser.add_argument("--smoke", action="store_true", help="Use small smoke-test settings")
    parser.add_argument(
        "--seeds",
        nargs="*",
        default=None,
        help="Training seeds, e.g. --seeds 42 43 44",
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
        config = overlay_sac_smoke_config(config)
    if args.risk_aware:
        config = overlay_risk_aware(config, enabled=True)

    sac_cfg = config["sac"]
    train_cfg = sac_cfg["smoke"] if args.smoke else sac_cfg["train"]
    eval_cfg = sac_cfg["eval"]
    seeds = _parse_seeds(args, config, args.smoke)

    n_train = int(train_cfg["n_trajectories"])
    train_len = int(train_cfg["trajectory_length"])
    eval_seed = int(eval_cfg.get("seed", sac_cfg["smoke"]["eval_seed"]))
    eval_len = int(eval_cfg.get("trajectory_length", train_len))

    print("=" * 60)
    print("SAC Training")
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
        output_dir = get_project_root() / sac_cfg["checkpoint_path"] / f"seed_{seed}"
        result = train_sac(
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
