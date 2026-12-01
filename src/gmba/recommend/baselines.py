"""Baseline 1 (random) and baseline 2 (global popularity, the single best "feature")."""
from __future__ import annotations

import numpy as np

from .base import FitContext, Recommender


class RandomRec(Recommender):
    name = "R0_random"

    def fit(self, ctx: FitContext) -> "RandomRec":
        super().fit(ctx)
        self.rng = np.random.default_rng(6000 + ctx.seed)
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        return self.rng.random(self.n_items) + 1e-9


class PopularityRec(Recommender):
    name = "R1_popularity"

    def fit(self, ctx: FitContext) -> "PopularityRec":
        super().fit(ctx)
        self.pop = ctx.popularity
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        return self.pop
