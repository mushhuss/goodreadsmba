"""Recommender interface.

Every model maps an observed set of catalog items to a dense score vector over
the catalog; ``score > 0`` means "the model has an opinion about this item".
Ranking, exclusion of already-read items and popularity backfill are shared.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..transactions import Baskets


@dataclass
class FitContext:
    baskets: Baskets
    catalog: pd.DataFrame   # item_idx-ordered, has n_pos, pop_tier, primary_genre, series_keys
    cfg: dict
    seed: int

    @property
    def n_items(self) -> int:
        return len(self.catalog)

    @property
    def popularity(self) -> np.ndarray:
        return self.catalog["n_pos"].to_numpy(dtype=np.float64)


class Recommender:
    name = "base"

    def fit(self, ctx: FitContext) -> "Recommender":
        self.n_items = ctx.n_items
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, observed: np.ndarray, k: int) -> tuple[np.ndarray, int]:
        """Top-k item_idx (padded with -1) and how many came from the model (score > 0)."""
        s = self.scores(observed).astype(np.float64, copy=True)
        s[observed] = 0.0
        return top_k(s, k)


def top_k(s: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    n_pos = int((s > 0).sum())
    kk = min(k, n_pos)
    out = np.full(k, -1, dtype=np.int32)
    if kk:
        idx = np.argpartition(-s, kk - 1)[:kk]
        # deterministic tie-break: higher score, then more popular (lower item_idx)
        idx = idx[np.lexsort((idx, -s[idx]))]
        out[:kk] = idx
    return out, kk
