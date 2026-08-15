"""Phase 10 final walk-forward experiment (gated).

Does not launch a large multi-algorithm x folds x seeds x 100K-trajectory
run by default. Prints the workload, writes results/final/ metadata, and
requires --confirm-final to execute training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.real_data import load_or_download
from src.utils.config import get_project_root, load_config
from src.walk_forward.config import estimate_workload, print_workload
from src.walk_forward.engine import prepare_config, run_walk_forward
from src.walk_forward.folds import folds_from_config
from src.walk_forward.reporting import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Gated final walk-forward experiment")
    parser.add_argument(
        "--confirm-final",
        action="store_true",
        help="Required to actually train. Without this flag only the plan is written.",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Use ablation_variants (base, risk, risk_regime) instead of variants.",
    )
    args = parser.parse_args()

    root = get_project_root()
    config = prepare_config(
        load_config(root / "configs" / "default.yaml"),
        "final",
    )
    if args.ablation:
        wf = config.setdefault("walk_forward", {})
        wf["variants"] = list(wf.get("ablation_variants") or ["base", "risk", "risk_regime"])

    dataset = load_or_download(config)
    returns = dataset["returns"]
    dates = dataset["dates"]
    tickers = list(dataset["tickers"])
    folds = folds_from_config(config, len(returns), dates=dates)
    workload = estimate_workload(config, len(folds))

    out = root / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "mode": "final",
        "confirmed": bool(args.confirm_final),
        "panel_start": str(dates[0].date()),
        "panel_end": str(dates[-1].date()),
        "n_observations": int(len(returns)),
        "tickers": tickers,
        "folds": [f.to_dict() for f in folds],
        "workload": workload,
        "synthetic": (config.get("walk_forward") or {}).get("synthetic"),
        "limitations": [
            "OOS metrics use concatenated test windows only.",
            "Do not claim 100K trajectories unless n_generated_trajectories records that.",
            "Target CAGR/Sharpe/Sortino/drawdown numbers are not acceptance criteria.",
            "DQN is discrete; PPO/SAC are continuous.",
            "HMM state labels are not economic ground truth.",
        ],
    }
    write_json(out / "experiment_plan.json", plan)
    write_json(out / "configuration.json", config)

    print("=" * 60)
    print("Phase 10 FINAL walk-forward (gated)")
    print("=" * 60)
    print(f"Panel: {dates[0].date()} to {dates[-1].date()}")
    print_workload(workload)
    print(f"Folds: {len(folds)}")
    for fold in folds[:8]:
        print(
            f"  Fold {fold.fold_id}: train {fold.train_start_label} - {fold.train_end_label} | "
            f"test {fold.test_start_label} - {fold.test_end_label}"
        )
    if len(folds) > 8:
        print(f"  ... {len(folds) - 8} more folds")
    print(f"Plan written to {out / 'experiment_plan.json'}")

    if not args.confirm_final:
        print("\nRefusing to start the large run.")
        print("Re-run with --confirm-final after reviewing the workload.")
        print("Optional: --ablation for base vs risk vs risk+regime.")
        return

    result = run_walk_forward(
        returns,
        config,
        output_dir=out,
        dates=dates,
        tickers=tickers,
        asset_labels=tickers,
    )
    print(f"Final experiment artifacts: {result['output_dir']}")
    print("Report the measured OOS numbers. Do not tune toward a target.")


if __name__ == "__main__":
    main()
