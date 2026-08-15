"""Reproducibility utilities."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Set global random seeds and return a NumPy Generator for local use."""
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
