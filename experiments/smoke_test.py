"""Phase 1 smoke test: GBM -> Env -> Random agent + Equal-weight baseline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.baselines.equal_weight import run_equal_weight
from src.data.gbm import generate_trajectory
from src.environment.portfolio_env import PortfolioEnv
from src.evaluation.metrics import compute_all_metrics
from src.utils.config import get_project_root, load_config
from src.utils.reproducibility import set_seed


def main() -> None:
    config_path = get_project_root() / "configs" / "default.yaml"
    config = load_config(config_path)

    seed = config["seed"]
    rng = set_seed(seed)

    gbm_cfg = config["gbm"]
    env_cfg = config["environment"]
    eval_cfg = config["evaluation"]

    mu = np.array(gbm_cfg["expected_returns"], dtype=np.float64)
    sigma = np.array(gbm_cfg["volatilities"], dtype=np.float64)
    dt = gbm_cfg["dt"]
    traj_len = gbm_cfg["trajectory_length"]

    print("=" * 60)
    print("Phase 1 Smoke Test")
    print("=" * 60)

    # 1. Generate one GBM trajectory
    returns_data = generate_trajectory(mu, sigma, traj_len, dt, rng)
    print(f"\nGBM trajectory shape: {returns_data.shape}")
    print(f"  Mean daily return (asset 0): {returns_data[:, 0].mean():.6f}")
    print(f"  Std daily return (asset 0):  {returns_data[:, 0].std():.6f}")

    # 2. Random agent in PortfolioEnv
    env = PortfolioEnv(
        returns_data,
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        lookback_window=env_cfg["lookback_window"],
        max_position_size=env_cfg["max_position_size"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)
    rng_agent = np.random.default_rng(seed + 1)
    turnovers = []
    while True:
        action = rng_agent.uniform(0, 1, size=env.n_assets)
        obs, reward, terminated, truncated, info = env.step(action)
        turnovers.append(info.get("turnover", 0))
        if terminated or truncated:
            break

    random_returns = np.array(env.return_history)
    random_metrics = compute_all_metrics(
        random_returns,
        np.array(turnovers),
        eval_cfg["risk_free_rate"],
        eval_cfg["trading_days_per_year"],
    )
    print("\nRandom Agent Metrics:")
    for k, v in random_metrics.items():
        print(f"  {k}: {v:.6f}")

    # 3. Equal-weight baseline
    ew_result = run_equal_weight(
        returns_data,
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
    )
    print("\nEqual-Weight Baseline Metrics:")
    for k, v in ew_result["metrics"].items():
        print(f"  {k}: {v:.6f}")

    print("\nFinal portfolio values:")
    print(f"  Random agent:  ${env.portfolio_value:,.2f}")
    print(f"  Equal weight:  ${ew_result['values'][-1]:,.2f}")
    print("\nSmoke test completed successfully.")


if __name__ == "__main__":
    main()
