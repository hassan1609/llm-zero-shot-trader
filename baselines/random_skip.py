"""Random-skip baseline: skip the same share of signals as the LLM, at random.

If the LLM does not beat this, its selectivity is indistinguishable from luck.
Used by analysis.report (many seeds), not run on its own.
"""
from __future__ import annotations

import numpy as np


def random_take_mask(n: int, take_rate: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = int(round(n * take_rate))
    mask = np.zeros(n, dtype=bool)
    mask[rng.choice(n, size=k, replace=False)] = True
    return mask
