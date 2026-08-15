"""Phase 10 walk-forward smoke: short synthetic run, few folds, one seed."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.data.gbm import GBMParameters, generate_trajectory
from src.utils.config import get_project_root, load_config
from src.walk_forward.engine import prepare_config, run_walk_forward


def main() -> None:
    root = get_project_root()
    config = prepare_config(
        load_config(root / "configs" / "default.yaml"),
        "smoke",
    )
    params = GBMParameters.from_config(config)
    n_days = 180
    rng = np.random.default_rng(config.get("seed", 42))
    returns = generate_trajectory(
        params.expected_returns,
        params.volatilities,
        n_days,
        params.dt,
        rng,
        chol=params.cholesky_factor,
    )
    labels = list(config.get("gbm", {}).get("asset_names") or [f"A{i}" for i in range(returns.shape[1])])
    print("=" * 60)
    print("Phase 10 walk-forward smoke")
    print("=" * 60)
    print(f"Synthetic path: {returns.shape[0]} days x {returns.shape[1]} assets")
    print("Sampling: one correlated GBM path, split into chronological folds.")
    print("RL trains on the fold train window only (no extra GBM).")
    print("DQN: discrete allocations; PPO/SAC: continuous weights.")

    result = run_walk_forward(
        returns,
        config,
        output_dir=root / "results" / "walk_forward" / "smoke",
        tickers=labels,
        asset_labels=labels,
    )
    print(f"\nFolds: {len(result['folds'])}")
    for fold in result["folds"]:
        print(
            f"  Fold {fold.fold_id}: train {fold.train_start_label}-{fold.train_end_label} "
            f"test {fold.test_start_label}-{fold.test_end_label}"
        )
    print("\nStitched OOS (test windows only):")
    for row in result["stitched_rows"]:
        print(
            f"  {row['strategy']}: CAGR={row['cagr']:.4f} Sharpe={row['sharpe']:.4f} "
            f"MaxDD={row['max_drawdown']:.4f}"
        )
    print(f"\nArtifacts: {result['output_dir']}")
    print("Smoke walk-forward: OK")


if __name__ == "__main__":
    main()
