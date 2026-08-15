"""Phase 2 smoke test: real historical ETF data + equal-weight baseline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.baselines.equal_weight import run_equal_weight
from src.data.real_data import load_or_download
from src.utils.config import get_project_root, load_config


def main() -> None:
    config_path = get_project_root() / "configs" / "default.yaml"
    config = load_config(config_path)
    data_cfg = config["data"]
    env_cfg = config["environment"]
    eval_cfg = config["evaluation"]

    print("=" * 60)
    print("Phase 2 Real Data Smoke Test")
    print("=" * 60)

    dataset = load_or_download(config)
    metadata = dataset["metadata"]
    returns_df = dataset["returns_df"]

    print("\nDataset summary:")
    print(f"  Source:        {metadata['data_source']}")
    print(f"  Tickers:       {metadata['tickers']}")
    print(f"  Date range:    {metadata['start_date']} -> {metadata['end_date']}")
    print(f"  Observations:  {metadata['n_observations']}")
    print(f"  Rows dropped (alignment): {metadata['rows_dropped_alignment']}")
    print(f"  Rows dropped (returns):   {metadata['rows_dropped_returns']}")
    print(f"  Cache:         {metadata['cache_path']}")

    print("\nFull-sample return statistics (daily):")
    for ticker in returns_df.columns:
        col = returns_df[ticker]
        print(
            f"  {ticker}: mean={col.mean():.6f}, std={col.std():.6f}, "
            f"min={col.min():.6f}, max={col.max():.6f}"
        )

    smoke_days = data_cfg.get("smoke_test_days", 252)
    slice_df = returns_df.iloc[-smoke_days:]
    returns_slice = slice_df.to_numpy(dtype=np.float64)

    print(f"\nEqual-weight baseline on trailing {len(slice_df)} trading days:")
    print(f"  Slice: {slice_df.index[0].date()} -> {slice_df.index[-1].date()}")

    ew_result = run_equal_weight(
        returns_slice,
        initial_portfolio_value=env_cfg["initial_portfolio_value"],
        transaction_cost_bps=env_cfg["transaction_cost_bps"],
        slippage_bps=env_cfg.get("slippage_bps", 0.0),
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
    )

    for k, v in ew_result["metrics"].items():
        print(f"  {k}: {v:.6f}")

    print(f"\nFinal equal-weight portfolio value: ${ew_result['values'][-1]:,.2f}")
    print("\nReal data smoke test completed successfully.")


if __name__ == "__main__":
    main()
