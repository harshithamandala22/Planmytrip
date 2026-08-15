"""Phase 10 real-data walk-forward pilot (few historical folds, short training).

Uses the cached ETF panel and a fixed configuration. Dates are not chosen
after seeing results.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.real_data import load_or_download
from src.utils.config import get_project_root, load_config
from src.walk_forward.engine import prepare_config, run_walk_forward


def main() -> None:
    root = get_project_root()
    config = prepare_config(
        load_config(root / "configs" / "default.yaml"),
        "pilot",
    )
    dataset = load_or_download(config)
    returns = dataset["returns"]
    dates = dataset["dates"]
    tickers = list(dataset["tickers"])
    print("=" * 60)
    print("Phase 10 walk-forward real-data pilot")
    print("=" * 60)
    print(f"Universe: {tickers}")
    print(f"Panel: {dates[0].date()} to {dates[-1].date()} ({len(returns)} days)")
    print("RL trains on each fold's historical train window only.")
    print("Markowitz mu/Sigma: train window only; lambda may use validation.")
    print("HMM (if enabled): fit on train features only.")

    result = run_walk_forward(
        returns,
        config,
        output_dir=root / "results" / "walk_forward" / "pilot",
        dates=dates,
        tickers=tickers,
        asset_labels=tickers,
    )
    print(f"\nFolds: {len(result['folds'])}")
    for fold in result["folds"]:
        print(
            f"  Fold {fold.fold_id}: train {fold.train_start_label} - {fold.train_end_label} | "
            f"val {fold.val_start_label} - {fold.val_end_label} | "
            f"test {fold.test_start_label} - {fold.test_end_label}"
        )
    print("\nStitched OOS (test windows only):")
    for row in result["stitched_rows"]:
        print(
            f"  {row['strategy']}: CAGR={row['cagr']:.4f} Sharpe={row['sharpe']:.4f} "
            f"Sortino={row['sortino']:.4f} MaxDD={row['max_drawdown']:.4f} "
            f"Turnover={row['avg_turnover']:.4f}"
        )
    print(f"\nArtifacts: {result['output_dir']}")
    print("Real-data pilot: OK")
    print("These figures are not tuned to a target. Report them as-is.")


if __name__ == "__main__":
    main()
