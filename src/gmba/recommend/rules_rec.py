"""R3/R4: recommend from mined association rules.

A rule A -> c fires when A ⊆ observed and c is not observed. A candidate's
score aggregates the fired rules' values with ``max`` (classic "best rule"
ranking) or ``sum`` (evidence accumulates across rules).

Rule value = confidence * P(c)^(-beta):
  beta = 0 -> confidence (favours popular consequents)
  beta = 1 -> lift up to a constant (favours consequents A specifically raises)
so the popularity adjustment is a continuum between confidence and lift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base import FitContext, Recommender


class RulesRec(Recommender):
    def __init__(self, rules: pd.DataFrame, beta: float = 0.0, agg: str = "max",
                 max_ante: int = 2, max_obs: int = 200, name: str | None = None):
        self.rules = rules if max_ante >= 2 else rules[rules.ante2 < 0]
        self.beta, self.agg, self.max_ante, self.max_obs = beta, agg, max_ante, max_obs
        self.name = name or f"AR_b{beta}_{agg}_a{max_ante}"

    def fit(self, ctx: FitContext) -> "RulesRec":
        super().fit(ctx)
        m = self.n_items
        r = self.rules
        p_c = r.n_cons.to_numpy() / ctx.baskets.n
        val = r.confidence.to_numpy() * np.power(p_c, -self.beta)
        single = (r.ante2 < 0).to_numpy()
        self.R1 = sp.csr_matrix((val[single], (r.ante1.to_numpy()[single], r.cons.to_numpy()[single])),
                                shape=(m, m))
        key = r.ante1.to_numpy()[~single].astype(np.int64) * m + r.ante2.to_numpy()[~single]
        order = np.argsort(key, kind="stable")
        key, self.cons2, self.val2 = key[order], r.cons.to_numpy()[~single][order], val[~single][order]
        self.ukeys, self.starts, counts = np.unique(key, return_index=True, return_counts=True)
        self.ends = self.starts + counts
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        s = np.zeros(self.n_items)
        if len(observed) == 0:
            return s
        # Rules exist almost only among popular items; keep the most popular observed ones.
        obs = np.sort(observed)[: self.max_obs]
        sub = self.R1[obs]
        if sub.nnz:
            s = np.asarray((sub.max(axis=0).toarray() if self.agg == "max" else sub.sum(axis=0))).ravel()
        if self.max_ante >= 2 and len(obs) >= 2 and len(self.ukeys):
            i, j = np.triu_indices(len(obs), k=1)
            keys = obs[i].astype(np.int64) * self.n_items + obs[j]
            pos = np.minimum(np.searchsorted(self.ukeys, keys), len(self.ukeys) - 1)
            pos = pos[self.ukeys[pos] == keys]
            if len(pos):
                lens = self.ends[pos] - self.starts[pos]
                idx = np.repeat(self.starts[pos] - np.cumsum(lens) + lens, lens) + np.arange(lens.sum())
                (np.maximum if self.agg == "max" else np.add).at(s, self.cons2[idx], self.val2[idx])
        return s

    def explain(self, observed: np.ndarray, item: int, top: int = 1) -> pd.DataFrame:
        """The strongest fired rules supporting `item` for this observed set."""
        obs = set(np.asarray(observed).tolist())
        r = self.rules[self.rules.cons == item]
        fired = r[r.ante1.isin(obs) & ((r.ante2 < 0) | r.ante2.isin(obs))]
        return fired.sort_values(["confidence", "lift"], ascending=False).head(top)
