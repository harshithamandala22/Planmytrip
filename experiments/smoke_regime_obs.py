"""Smoke: base vs regime-aware observations for PPO and SAC.

Verifies observation shapes, finite rewards, and causal regime features.
Does **not** claim that regime-aware policies perform better.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.agents.ppo import make_env, rollout_env, train_ppo
from src.agents.ppo_data import generate_train_eval_returns, overlay_ppo_smoke_config
from src.agents.sac import overlay_sac_smoke_config, train_sac
from src.regime.config import overlay_regime_enabled, regime_encoding_dim
from src.regime.observe import encode_returns
from src.utils.config import get_project_root, load_config


def _tiny(config: dict, algo: str) -> dict:
    cfg = overlay_ppo_smoke_config(config) if algo == "ppo" else overlay_sac_smoke_config(config)
    cfg["environment"]["lookback_window"] = 5
    cfg["regime"]["proxy"] = "equal_weight"
    cfg["regime"]["vol_window"] = 8
    cfg["regime"]["n_iter"] = 30
    if algo == "ppo":
        cfg["ppo"]["total_timesteps"] = 256
        cfg["ppo"]["n_steps"] = 64
        cfg["ppo"]["batch_size"] = 32
        cfg["ppo"]["n_epochs"] = 1
    else:
        cfg["sac"]["total_timesteps"] = 256
        cfg["sac"]["learning_starts"] = 64
        cfg["sac"]["buffer_size"] = 2000
    return cfg


def _check_obs_and_rollout(name: str, train, eval_path, cfg, result) -> None:
    lookback = cfg["environment"]["lookback_window"]
    n_assets = train.shape[-1]
    extra = regime_encoding_dim(cfg)
    expected = lookback * n_assets + n_assets + extra
    regime_features = None
    if extra:
        regime_features = encode_returns(eval_path, result["hmm"], cfg)[0]
    env = make_env(eval_path, cfg, seed=0, regime_features=regime_features)
    obs, info = env.reset(seed=0)
    assert obs.shape == (expected,), f"{name}: obs {obs.shape} != {(expected,)}"
    assert np.isfinite(obs).all()
    if extra:
        assert info["regime_index"] in range(cfg["regime"]["n_regimes"])
        if cfg["regime"].get("encoding", "onehot") == "onehot":
            assert obs[-extra:].sum() == np.float32(1.0)
    env.close()

    roll = rollout_env(
        result["model"],
        eval_path,
        cfg,
        seed=1,
        hmm=result.get("hmm"),
    )
    assert np.isfinite(roll["rewards"]).all(), f"{name}: non-finite rewards"
    print(f"  {name}: obs_dim={expected}  extra={extra}  finite rewards OK")


def main() -> None:
    root_cfg = load_config(get_project_root() / "configs" / "default.yaml")
    print("=" * 72)
    print("Phase 9 regime-aware observation smoke (PPO / SAC)")
    print("Not a performance comparison.")
    print("=" * 72)

    for algo in ("ppo", "sac"):
        base_cfg = _tiny(root_cfg, algo)
        train, eval_path = generate_train_eval_returns(
            base_cfg,
            n_train=2,
            train_length=80,
            train_seed=42,
            eval_seed=999,
            eval_length=80,
        )
        out = get_project_root() / "results" / "regime_obs_smoke" / algo

        print(f"\n{algo.upper()} base observation")
        if algo == "ppo":
            base_res = train_ppo(train, base_cfg, seed=0, total_timesteps=256, output_dir=out / "base")
        else:
            base_res = train_sac(train, base_cfg, seed=0, total_timesteps=256, output_dir=out / "base")
        _check_obs_and_rollout(f"{algo}-base", train, eval_path, base_cfg, base_res)

        print(f"{algo.upper()} regime-aware observation")
        reg_cfg = overlay_regime_enabled(base_cfg, True)
        reg_cfg["regime"]["proxy"] = "equal_weight"
        if algo == "ppo":
            reg_res = train_ppo(train, reg_cfg, seed=0, total_timesteps=256, output_dir=out / "regime")
        else:
            reg_res = train_sac(train, reg_cfg, seed=0, total_timesteps=256, output_dir=out / "regime")
        _check_obs_and_rollout(f"{algo}-regime", train, eval_path, reg_cfg, reg_res)

    print("\nSmoke passed: dimensions, training, finite rewards. No performance claim.")


if __name__ == "__main__":
    main()
