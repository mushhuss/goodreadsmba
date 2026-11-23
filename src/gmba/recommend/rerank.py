"""Re-ranking wrappers and the hybrid ("ensemble") recommender.

SeriesFilter  drop candidates sharing a series with any observed book (obvious sequels)
GenreMMR      greedy diversification: each repeat of a genre multiplies the score by lam
Hybrid        weighted sum of max-normalised component scores
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base import FitContext, Recommender, top_k


def series_matrix(catalog: pd.DataFrame) -> sp.csr_matrix:
    rows, cols = [], []
    for idx, ser in zip(catalog.item_idx.to_numpy(), catalog.series_keys):
        if ser is not None and len(ser):
            rows.extend([idx] * len(ser)); cols.extend(ser)
    if not cols:
        return sp.csr_matrix((len(catalog), 1))
    _, cols = np.unique(np.asarray(cols), return_inverse=True)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(catalog), cols.max() + 1))


class SeriesFilter(Recommender):
    def __init__(self, base: Recommender):
        self.base = base
        self.name = f"{base.name}+series"

    def fit(self, ctx: FitContext) -> "SeriesFilter":
        super().fit(ctx)
        self.Z = series_matrix(ctx.catalog)
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        s = self.base.scores(observed).copy()
        if len(observed):
            ser = np.asarray(self.Z[observed].sum(axis=0)).ravel()
            s[(self.Z @ ser) > 0] = 0.0
        return s


class GenreMMR(Recommender):
    def __init__(self, base: Recommender, lam: float = 0.7, pool: int = 50):
        self.base, self.lam, self.pool = base, lam, pool
        self.name = f"{base.name}+mmr{lam}"

    def fit(self, ctx: FitContext) -> "GenreMMR":
        super().fit(ctx)
        self.genre = pd.factorize(ctx.catalog.primary_genre)[0]
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        return self.base.scores(observed)

    def recommend(self, observed: np.ndarray, k: int) -> tuple[np.ndarray, int]:
        s = self.scores(observed).astype(np.float64, copy=True)
        s[observed] = 0
        cand, n = top_k(s, self.pool)
        cand = cand[:n]
        out, used = [], {}
        while cand.size and len(out) < k:
            adj = s[cand] * self.lam ** np.array([used.get(g, 0) for g in self.genre[cand]])
            j = int(np.argmax(adj))
            out.append(cand[j]); used[self.genre[cand[j]]] = used.get(self.genre[cand[j]], 0) + 1
            cand = np.delete(cand, j)
        res = np.full(k, -1, dtype=np.int32)
        res[:len(out)] = out
        return res, len(out)


class Hybrid(Recommender):
    def __init__(self, components: list[tuple[Recommender, float]], name: str | None = None):
        self.components = components
        self.name = name or "hybrid(" + ",".join(f"{c.name}:{w}" for c, w in components) + ")"

    def scores(self, observed: np.ndarray) -> np.ndarray:
        total = np.zeros(self.n_items)
        for comp, w in self.components:
            if w == 0:
                continue
            s = comp.scores(observed).astype(np.float64, copy=True)
            s[observed] = 0
            mx = s.max()
            if mx > 0:
                total += w * s / mx
        return total
