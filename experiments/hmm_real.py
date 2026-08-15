"""Phase 9 real-data HMM regime experiment.

Fit on a configured training window only, then decode held-out dates.
Regimes are statistical latent states, not claimed economic truth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.real_data import load_or_download
from src.regime.features import build_hmm_features, ticker_proxy
from src.regime.hmm import hmm_from_config
from src.regime.interpret import format_regime_table
from src.regime.plots import plot_regimes
from src.utils.config import get_project_root, load_config


def _slice_by_dates(dates: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    if not mask.any():
        raise ValueError(f"No observations in [{start}, {end}]")
    return np.asarray(mask)


def main() -> None:
    config = load_config(get_project_root() / "configs" / "default.yaml")
    regime_cfg = config["regime"]
    dataset = load_or_download(config)
    returns_df: pd.DataFrame = dataset["returns_df"]
    dates = pd.DatetimeIndex(returns_df.index)
    tickers = list(returns_df.columns)
    proxy_name = str(regime_cfg.get("proxy", "SPY"))
    vol_window = int(regime_cfg.get("vol_window", 21))

    proxy = ticker_proxy(returns_df.to_numpy(dtype=np.float64), tickers, proxy_name)
    features = build_hmm_features(proxy, vol_window=vol_window)

    train_mask = _slice_by_dates(dates, regime_cfg["train"]["start_date"], regime_cfg["train"]["end_date"])
    eval_mask = _slice_by_dates(dates, regime_cfg["eval"]["start_date"], regime_cfg["eval"]["end_date"])

    hmm = hmm_from_config(config)
    hmm.fit(features[train_mask])

    # Causal filter on the concatenated history so eval continues from train
    # (still no future: state_t uses features[0:t] only).
    filtered = hmm.filter(features)
    train_states = filtered[train_mask]
    eval_states = filtered[eval_mask]

    train_stats = hmm.statistics(
        train_states, proxy[train_mask], volatilities=features[train_mask, 1]
    )
    eval_stats = hmm.statistics(
        eval_states, proxy[eval_mask], volatilities=features[eval_mask, 1]
    )
    labels = {int(row["regime"]): row["interpretation"] for row in train_stats}

    out_dir = get_project_root() / "results" / "hmm_real"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Phase 9 HMM - real ETF data")
    print("=" * 72)
    print(f"Proxy: {proxy_name}   n_regimes: {hmm.n_regimes}   vol_window: {vol_window}")
    print(f"Full sample: {dates[0].date()} -> {dates[-1].date()}  ({len(dates)} days)")
    print(
        f"Train fit:   {regime_cfg['train']['start_date']} -> {regime_cfg['train']['end_date']}  "
        f"({int(train_mask.sum())} days)"
    )
    print(
        f"Held-out:    {regime_cfg['eval']['start_date']} -> {regime_cfg['eval']['end_date']}  "
        f"({int(eval_mask.sum())} days)"
    )
    print("\nTrain-period regime statistics (causal filter):")
    print(format_regime_table(train_stats))
    print("\nHeld-out regime statistics (causal filter, HMM not refit):")
    print(format_regime_table(eval_stats))
    print("\nThese states are statistical, not claimed economic regimes.")

    plot_path = out_dir / "regimes.png"
    # Plot train+eval span for readability
    span = train_mask | eval_mask
    fig = plot_regimes(
        dates[span],
        proxy[span],
        filtered[span],
        n_regimes=hmm.n_regimes,
        labels=labels,
        title="HMM regimes on SPY proxy (statistical latent states)",
        save_path=plot_path,
    )
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"\nWrote {plot_path}")

    payload = {
        "proxy": proxy_name,
        "n_regimes": hmm.n_regimes,
        "vol_window": vol_window,
        "train_period": dict(regime_cfg["train"]),
        "eval_period": dict(regime_cfg["eval"]),
        "train_stats": train_stats,
        "eval_stats": eval_stats,
        "train_frequencies": {int(r["regime"]): r["frequency"] for r in train_stats},
        "eval_frequencies": {int(r["regime"]): r["frequency"] for r in eval_stats},
        "note": "Latent statistical states. Not claimed to be true market regimes.",
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
