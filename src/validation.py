"""Expanding-window (walk-forward) split generator for time-series validation.

A single chronological 80/20 split only tells you how models perform on one
particular slice of market history. Expanding-window validation repeats the
train/test split multiple times, always training on everything up to a point
and testing on the next unseen block, which is the standard way to check
whether a result is robust or just a lucky split.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray


def expanding_window_splits(
    n_samples: int,
    n_splits: int = 5,
    min_train_fraction: float = 0.5,
) -> list[Fold]:
    """Yield expanding-window folds over ``n_samples`` chronologically ordered rows.

    Fold 0 trains on the first ``min_train_fraction`` of rows and tests on the
    next contiguous block. Each subsequent fold expands the training window to
    include the previous fold's test block, then tests on the next block.
    Folds never look at rows chronologically after their own test block, so
    there is no leakage between folds.

    The final fold's test block absorbs any remainder rows so every row after
    the initial training window is evaluated exactly once.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if not 0 < min_train_fraction < 1:
        raise ValueError("min_train_fraction must be between 0 and 1")

    initial_train_end = int(n_samples * min_train_fraction)
    remaining = n_samples - initial_train_end
    if remaining < n_splits:
        raise ValueError(
            f"Not enough rows ({n_samples}) for {n_splits} folds with "
            f"min_train_fraction={min_train_fraction}. Reduce n_splits or "
            "min_train_fraction, or provide more data."
        )

    fold_size = remaining // n_splits
    folds = []
    for i in range(n_splits):
        train_end = initial_train_end + i * fold_size
        test_start = train_end
        test_end = n_samples if i == n_splits - 1 else train_end + fold_size
        folds.append(
            Fold(
                fold=i,
                train_idx=np.arange(0, train_end),
                test_idx=np.arange(test_start, test_end),
            )
        )
    return folds
