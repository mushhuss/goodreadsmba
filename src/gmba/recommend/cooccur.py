"""R2: item-item co-occurrence (all pairs, no mining threshold).

score(c) = sum over observed i of P(c | i), using each item's top-k neighbours.
This is what 1-antecedent association rules converge to as min-support -> 0,
so it isolates what the support threshold costs or buys.
"""
from __future__ import annotations

import numpy as np

from ..mining.pairs import topk_neighbors
from .base import FitContext, Recommender


class CooccurRec(Recommender):
    name = "R2_cooccur"

    def __init__(self, k_neighbors: int = 200):
        self.k_neighbors = k_neighbors

    def fit(self, ctx: FitContext) -> "CooccurRec":
        super().fit(ctx)
        self.S = topk_neighbors(ctx.baskets.X, k=self.k_neighbors)
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        if len(observed) == 0:
            return np.zeros(self.n_items)
        return np.asarray(self.S[observed].sum(axis=0)).ravel()
