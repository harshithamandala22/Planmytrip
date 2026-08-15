"""Phase 8 risk-control ablation (smoke, not a performance study).

Compares independently enabled components on a short synthetic path:

1. Base
2. + Position Constraint
3. + Slippage
4. + Turnover Penalty
5. + Drawdown Penalty
6. + CVaR Penalty
7. Full Risk-Aware

Coefficients are arbitrary mechanism checks. They are not tuned.
Financial metrics use wealth after economic costs only; reward penalties
must not change final portfolio value unless they coincide with slippage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.agents.ppo import train_ppo
from src.agents.ppo_data import generate_train_eval_returns, overlay_ppo_smoke_config
from src.environment.portfolio_env import PortfolioEnv
from src.risk.config import apply_risk_variant, resolve_risk_env_kwargs
from src.utils.config import get_project_root, load_config

# Smoke coefficients: visible effects, not optimized.
SLIPPAGE_RATE = 0.0005  # 5 bps
TURNOVER_COEF = 0.05
DRAWDOWN_COEF = 1.0
CVAR_COEF = 1.0


def _variant_config(base: dict, name: str) -> dict:
    flags = {
        "base": {},
        "position": {"position": True},
        "slippage": {"slippage": True, "slippage_rate": SLIPPAGE_RATE},
        "turnover_penalty": {
            "turnover_penalty": True,
            "turnover_coefficient": TURNOVER_COEF,
        },
        "drawdown_penalty": {
            "drawdown": True,
            "drawdown_coefficient": DRAWDOWN_COEF,
        },
        "cvar_penalty": {"cvar": True, "cvar_coefficient": CVAR_COEF},
        "full": {
            "position": True,
            "slippage": True,
            "slippage_rate": SLIPPAGE_RATE,
            "turnover_penalty": True,
            "turnover_coefficient": TURNOVER_COEF,
            "drawdown": True,
            "drawdown_coefficient": DRAWDOWN_COEF,
            "cvar": True,
            "cvar_coefficient": CVAR_COEF,
        },
    }
    cfg = apply_risk_variant(base, **flags[name])
    cfg["risk"]["cvar"]["window"] = 10
    cfg["environment"]["lookback_window"] = 5
    return cfg


def _concentrated_action(n_assets: int, step: int) -> np.ndarray:
    action = np.zeros(n_assets, dtype=np.float64)
    action[step % n_assets] = 1.0
    return action


def rollout_dummy(returns: np.ndarray, config: dict) -> dict:
    kwargs = resolve_risk_env_kwargs(config)
    env = PortfolioEnv(returns, **kwargs)
    obs, info0 = env.reset(seed=0)
    del obs, info0
    infos = []
    rewards = []
    max_weights = []
    terminated = truncated = False
    step = 0
    while not (terminated or truncated):
        action = _concentrated_action(env.n_assets, step)
        _, reward, terminated, truncated, info = env.step(action)
        infos.append(info)
        rewards.append(float(reward))
        max_weights.append(float(np.max(info["weights"])))
        step += 1
    example = infos[min(3, len(infos) - 1)]
    return {
        "final_value": float(env.portfolio_value),
        "mean_reward": float(np.mean(rewards)),
        "mean_net_return": float(np.mean([i["net_return"] for i in infos])),
        "max_weight": float(np.max(max_weights)),
        "mean_turnover": float(np.mean([i["turnover"] for i in infos])),
        "mean_slippage": float(np.mean([i["slippage_cost"] for i in infos])),
        "mean_txn": float(np.mean([i["transaction_cost"] for i in infos])),
        "mean_turnover_penalty": float(np.mean([i["turnover_penalty"] for i in infos])),
        "mean_drawdown_penalty": float(np.mean([i["drawdown_penalty"] for i in infos])),
        "mean_cvar_penalty": float(np.mean([i["cvar_penalty"] for i in infos])),
        "last_cvar": float(infos[-1]["cvar"]),
        "example_decomposition": {
            key: float(example[key]) if np.isscalar(example[key]) else example[key]
            for key in (
                "gross_return",
                "transaction_cost",
                "slippage_cost",
                "total_trading_cost",
                "net_return",
                "turnover",
                "turnover_penalty",
                "current_drawdown",
                "drawdown_penalty",
                "cvar",
                "cvar_penalty",
                "reward",
            )
        },
        "env_kwargs": {k: (None if v is None else float(v) if isinstance(v, (int, float)) else v) for k, v in kwargs.items()},
    }


def _print_table(rows: list[dict]) -> None:
    cols = [
        "variant",
        "final_value",
        "mean_reward",
        "max_weight",
        "mean_slippage",
        "mean_turnover_penalty",
        "mean_drawdown_penalty",
        "mean_cvar_penalty",
    ]
    widths = {c: max(len(c), *(len(f"{r[c]:.6f}") if isinstance(r[c], float) else len(str(r[c])) for r in rows)) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-|-".join("-" * widths[c] for c in cols))
    for row in rows:
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.6f}".ljust(widths[c]))
            else:
                cells.append(str(val).ljust(widths[c]))
        print(" | ".join(cells))


def main() -> None:
    config = overlay_ppo_smoke_config(load_config(get_project_root() / "configs" / "default.yaml"))
    config["environment"]["lookback_window"] = 5
    config["risk"]["cvar"]["window"] = 10

    train_paths, eval_returns = generate_train_eval_returns(
        config,
        n_train=2,
        train_length=80,
        train_seed=42,
        eval_seed=999,
        eval_length=80,
    )
    path = eval_returns

    names = [
        "base",
        "position",
        "slippage",
        "turnover_penalty",
        "drawdown_penalty",
        "cvar_penalty",
        "full",
    ]
    print("=" * 72)
    print("Phase 8 risk ablation (synthetic smoke)")
    print("=" * 72)
    print("Dummy agent: rotating one-hot targets (projected if capped).")
    print("Penalties reshape reward only; slippage is an economic cost.")
    print()

    results = []
    for name in names:
        cfg = _variant_config(config, name)
        stats = rollout_dummy(path, cfg)
        row = {"variant": name, **stats}
        results.append(row)

    table_rows = [{k: r[k] for k in (
        "variant",
        "final_value",
        "mean_reward",
        "max_weight",
        "mean_slippage",
        "mean_turnover_penalty",
        "mean_drawdown_penalty",
        "mean_cvar_penalty",
    )} for r in results]
    _print_table(table_rows)

    base = next(r for r in results if r["variant"] == "base")
    checks = {
        "position_caps_max_weight": next(r for r in results if r["variant"] == "position")["max_weight"]
        <= 0.25 + 1e-8
        < base["max_weight"],
        "slippage_lowers_wealth": next(r for r in results if r["variant"] == "slippage")["final_value"]
        < base["final_value"],
        "turnover_penalty_same_wealth": abs(
            next(r for r in results if r["variant"] == "turnover_penalty")["final_value"]
            - base["final_value"]
        )
        < 1e-6,
        "turnover_penalty_lower_reward": next(r for r in results if r["variant"] == "turnover_penalty")[
            "mean_reward"
        ]
        < base["mean_reward"],
        "drawdown_penalty_same_wealth": abs(
            next(r for r in results if r["variant"] == "drawdown_penalty")["final_value"]
            - base["final_value"]
        )
        < 1e-6,
        "cvar_penalty_same_wealth": abs(
            next(r for r in results if r["variant"] == "cvar_penalty")["final_value"]
            - base["final_value"]
        )
        < 1e-6,
    }
    print("\nMechanism checks:")
    for key, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}: {key}")

    print("\nExample reward decomposition (base, step ~3):")
    for k, v in base["example_decomposition"].items():
        print(f"  {k}: {v}")

    print("\nTiny PPO train on base vs full (256 steps, not a ranking)...")
    ppo_cfg = overlay_ppo_smoke_config(config)
    ppo_cfg["ppo"]["total_timesteps"] = 256
    ppo_cfg["ppo"]["n_steps"] = 64
    ppo_cfg["ppo"]["batch_size"] = 32
    ppo_cfg["ppo"]["n_epochs"] = 1
    ppo_cfg["environment"]["lookback_window"] = 5
    out_root = get_project_root() / "results" / "risk_ablation"
    ppo_summaries = {}
    for name in ("base", "full"):
        cfg = _variant_config(ppo_cfg, name)
        cfg["ppo"]["total_timesteps"] = 256
        result = train_ppo(
            train_paths,
            cfg,
            seed=0,
            total_timesteps=256,
            output_dir=out_root / f"ppo_{name}",
        )
        ppo_summaries[name] = {
            "checkpoint": result["checkpoint_path"],
            "timesteps": result["total_timesteps"],
            "n_episodes": int(len(result["episode_rewards"])),
            "risk_aware": bool(cfg.get("risk_aware", False)),
            "env_kwargs": resolve_risk_env_kwargs(cfg),
        }
        print(f"  PPO {name}: saved {result['checkpoint_path']}")

    payload = {
        "dummy_rollouts": results,
        "mechanism_checks": checks,
        "ppo_smoke": ppo_summaries,
        "coefficients": {
            "slippage_rate": SLIPPAGE_RATE,
            "turnover_coefficient": TURNOVER_COEF,
            "drawdown_coefficient": DRAWDOWN_COEF,
            "cvar_coefficient": CVAR_COEF,
            "note": "Not tuned. Mechanism verification only.",
        },
    }
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / "ablation_summary.json"

    def _jsonify(obj):
        if isinstance(obj, dict):
            return {str(k): _jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonify(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if obj is None or isinstance(obj, (str, bool)):
            return obj
        return str(obj)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_jsonify(payload), f, indent=2)
    print(f"\nWrote {out_path}")
    if not all(checks.values()):
        raise SystemExit("One or more mechanism checks failed.")
    print("All mechanism checks passed.")


if __name__ == "__main__":
    main()
