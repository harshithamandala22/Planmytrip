"""Phase 9 synthetic-data HMM pipeline check.

Standard correlated GBM is (approximately) stationary: it does not contain
explicit regime switches. This script verifies the detector runs; it does
**not** expect the HMM to recover meaningful economic regimes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.data.gbm import GBMParameters, generate_trajectory
from src.regime.features import build_hmm_features, equal_weight_proxy
from src.regime.hmm import hmm_from_config
from src.regime.interpret import format_regime_table
from src.regime.plots import plot_regimes
from src.utils.config import get_project_root, load_config


def main() -> None:
    config = load_config(get_project_root() / "configs" / "default.yaml")
    params = GBMParameters.from_config(config)
    rng = np.random.default_rng(int(config.get("seed", 42)))
    path = generate_trajectory(
        params.expected_returns,
        params.volatilities,
        trajectory_length=504,
        dt=params.dt,
        rng=rng,
        chol=params.cholesky_factor,
    )
    proxy = equal_weight_proxy(path)
    vol_window = int(config["regime"].get("vol_window", 21))
    features = build_hmm_features(proxy, vol_window=vol_window)

    split = 352  # ~70% train
    hmm = hmm_from_config(config)
    hmm.fit(features[:split])
    filtered = hmm.filter(features)
    train_stats = hmm.statistics(
        filtered[:split], proxy[:split], volatilities=features[:split, 1]
    )
    eval_stats = hmm.statistics(
        filtered[split:], proxy[split:], volatilities=features[split:, 1]
    )

    out_dir = get_project_root() / "results" / "hmm_synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Phase 9 HMM - synthetic correlated GBM (pipeline check)")
    print("=" * 72)
    print("Limitation: GBM has constant drift/vol. Latent states are not 'true' regimes.")
    print(f"n_regimes={hmm.n_regimes}  path_length={len(proxy)}  train={split}  held-out={len(proxy) - split}")
    print("\nTrain stats:")
    print(format_regime_table(train_stats))
    print("\nHeld-out stats (HMM not refit):")
    print(format_regime_table(eval_stats))

    labels = {int(row["regime"]): row["interpretation"] for row in train_stats}
    fig = plot_regimes(
        np.arange(len(proxy)),
        proxy,
        filtered,
        n_regimes=hmm.n_regimes,
        labels=labels,
        title="HMM on stationary GBM (do not expect meaningful regimes)",
        save_path=out_dir / "regimes.png",
    )
    plt.close(fig)

    payload = {
        "limitation": "Stationary GBM has no designed regime switches.",
        "n_regimes": hmm.n_regimes,
        "train_stats": train_stats,
        "eval_stats": eval_stats,
        "state_frequencies_full": {
            int(k): float(np.mean(filtered == k)) for k in range(hmm.n_regimes)
        },
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {out_dir / 'regimes.png'}")
    print(f"Wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
