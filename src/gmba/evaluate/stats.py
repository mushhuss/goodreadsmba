"""Paired bootstrap confidence intervals over users."""
from __future__ import annotations

import numpy as np


def _boot_means(x: np.ndarray, n_boot: int, seed: int, chunk: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        out.append(x[rng.integers(0, len(x), size=(m, len(x)))].mean(axis=1))
    return np.concatenate(out)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """CI for mean(a - b) where a, b are per-user metrics on the SAME users."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    boots = _boot_means(d, n_boot, seed)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_le_0": float((boots <= 0).mean())}


def bootstrap_mean(a: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    boots = _boot_means(np.asarray(a, dtype=np.float64), n_boot, seed)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)
