"""Phase 3 smoke test: correlated heterogeneous GBM validation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.data.gbm import (
    GBMParameters,
    compare_correlation_matrices,
    compute_price_paths,
    empirical_log_return_correlation,
    generate_price_trajectory,
    generate_trajectories,
)
from src.utils.config import get_project_root, load_config


def main() -> None:
    config_path = get_project_root() / "configs" / "default.yaml"
    config = load_config(config_path)
    gbm_cfg = config["gbm"]

    seed = gbm_cfg.get("seed", config["seed"])
    rng = np.random.default_rng(seed)
    params = GBMParameters.from_config(config)

    n_traj = min(gbm_cfg.get("n_trajectories", 100), 200)
    chunk_size = gbm_cfg.get("chunk_size", 50)

    print("=" * 60)
    print("Phase 3 Correlated GBM Smoke Test")
    print("=" * 60)

    print("\nConfigured annualized mu:")
    for name, mu in zip(gbm_cfg["asset_names"], params.expected_returns):
        print(f"  {name:16s}: {mu:.4f} ({mu*100:.1f}%)")

    print("\nConfigured annualized sigma:")
    for name, sig in zip(gbm_cfg["asset_names"], params.volatilities):
        print(f"  {name:16s}: {sig:.4f} ({sig*100:.1f}%)")

    print("\nConfigured correlation matrix:")
    np.set_printoptions(precision=2, suppress=True)
    print(params.correlation_matrix)

    trajs = generate_trajectories(
        params.expected_returns,
        params.volatilities,
        n_trajectories=n_traj,
        trajectory_length=params.trajectory_length,
        dt=params.dt,
        rng=rng,
        chunk_size=chunk_size,
        chol=params.cholesky_factor,
    )
    if hasattr(trajs, "__iter__") and not isinstance(trajs, np.ndarray):
        trajs = np.concatenate(list(trajs), axis=0)

    emp_corr = empirical_log_return_correlation(trajs)
    stats = compare_correlation_matrices(emp_corr, params.correlation_matrix)

    print(f"\nEmpirical vs configured correlation ({n_traj} trajectories):")
    print(f"  Max abs error:  {stats['max_abs_error']:.4f}")
    print(f"  Mean abs error: {stats['mean_abs_error']:.4f}")
    print(f"  Frobenius err:  {stats['frobenius_error']:.4f}")
    print(
        "\nNote: empirical correlations differ from configured values due to "
        "finite-sample noise. Errors shrink as trajectories x path length increase."
    )

    print("\nEmpirical correlation matrix:")
    print(emp_corr)

    rng_path = np.random.default_rng(seed + 1)
    prices = generate_price_trajectory(params, rng_path)
    assert np.all(prices > 0), "Prices must remain strictly positive"
    print(f"\nPrice path shape: {prices.shape}")
    print(f"  All prices positive: {np.all(prices > 0)}")
    print(f"  Final prices: {prices[-1]}")

    plot_dir = get_project_root() / "results"
    plot_dir.mkdir(exist_ok=True)
    plot_path = plot_dir / "gbm_correlated_sample_paths.png"

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, name in enumerate(gbm_cfg["asset_names"]):
        ax.plot(prices[:, i], label=name, linewidth=1.2)
    ax.set_title("Correlated GBM — One Sample Price Path per Synthetic Asset")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved sample path plot to: {plot_path}")
    print("\nCorrelated GBM smoke test completed successfully.")


if __name__ == "__main__":
    main()
