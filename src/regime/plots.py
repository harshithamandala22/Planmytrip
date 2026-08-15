"""Plot market series with HMM regime shading."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_regimes(
    dates,
    proxy_returns: np.ndarray,
    states: np.ndarray,
    *,
    n_regimes: int,
    labels: dict[int, str] | None = None,
    title: str = "HMM market regimes (statistical latent states)",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot cumulative proxy return with regime background and a state path."""
    r = np.asarray(proxy_returns, dtype=np.float64).ravel()
    s = np.asarray(states, dtype=int).ravel()
    wealth = np.cumprod(1.0 + r)
    labels = labels or {k: f"regime {k}" for k in range(n_regimes)}
    colors = plt.cm.tab10(np.linspace(0, 0.4, n_regimes))

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, height_ratios=[2.2, 1.0])
    ax = axes[0]
    x = np.arange(len(r))
    ax.plot(x, wealth, color="black", linewidth=1.1, label="broad-market proxy (cum.)")
    start = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or s[i] != s[start]:
            k = int(s[start])
            ax.axvspan(start, i - 1, color=colors[k % len(colors)], alpha=0.25, linewidth=0)
            start = i
    ax.set_ylabel("Cumulative growth")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[k % len(colors)], alpha=0.4, label=f"{k}: {labels.get(k, '')}")
        for k in range(n_regimes)
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8)

    axes[1].step(x, s, where="post", color="steelblue", linewidth=1.0)
    axes[1].set_yticks(list(range(n_regimes)))
    axes[1].set_ylabel("State")
    axes[1].set_xlabel("Time")
    axes[1].set_ylim(-0.5, n_regimes - 0.5)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    return fig
