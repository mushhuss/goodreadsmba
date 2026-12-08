"""R3/R4: recommend from mined association rules.

A rule A -> c fires when A ⊆ observed and c is not observed. A candidate's
score aggregates the fired rules' values with ``max`` (classic "best rule"
ranking) or ``sum`` (evidence accumulates across rules).

Rule value (``measure``), all computed from n_rule = |A u {c}|, n_ante = |A|, n_cons = |{c}|, N baskets:
  conf        confidence * P(c)^(-beta)
                beta = 0 -> confidence (favours popular consequents)
                beta = 1 -> lift up to a constant (favours consequents A specifically raises)
              so the popularity adjustment is a continuum between confidence and lift.
  conviction  max(0, log[(1 - P(c)) / (1 - conf_s)]), conf_s = (n_rule + 1) / (n_ante + 2)  (Laplace)
  cosine      n_rule / sqrt(n_ante * n_cons)            null-invariant
  jaccard     n_rule / (n_ante + n_cons - n_rule)       null-invariant
  phi         (N n_rule - n_ante n_cons) / sqrt(n_ante n_cons (N - n_ante)(N - n_cons)), clipped at 0
              (the correlation of the two 0/1 basket columns; depends on N, so NOT null-invariant)
  chi2        N * phi^2 for positively associated rules, else 0  (the 2x2 chi-square statistic)
              chi2 ignores direction, so negative associations are zeroed; under max aggregation it
              ranks exactly like phi, under sum aggregation the squaring weights strong rules more
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .base import FitContext, Recommender

MEASURES = ("conf", "conviction", "cosine", "jaccard", "phi", "chi2")


def conviction_score(n_rule: np.ndarray, n_ante: np.ndarray, p_c: np.ndarray) -> np.ndarray:
    """Finite, non-negative ranking score derived from conviction (1 - P(c)) / (1 - conf).

    n_rule, n_ante: rule and antecedent basket counts (float arrays); p_c: P(consequent) = n_cons / N.
    A score of 0 means "the rule does not fire" (scores() treats only score > 0 as an opinion).

      conf_s = (n_rule + 1) / (n_ante + 2)          Laplace-smoothed confidence: never exactly 1, so finite
      conv_s = (1 - P(c)) / (1 - conf_s)
      score  = max(0, log conv_s)

    The log makes "no association" (conv_s = 1) score 0 and keeps rules weaker than chance (conv_s < 1)
    from firing. It is monotone, so under max aggregation the ranking equals ranking by conv_s; under sum
    aggregation it stops one strong rule (conv_s can reach several hundred) from swamping all others.
    """
    conf_s = (n_rule + 1.0) / (n_ante + 2.0)
    conv_s = (1.0 - p_c) / (1.0 - conf_s)
    with np.errstate(divide="ignore"):          # p_c = 1 gives log(0) = -inf, clipped to 0 below
        return np.maximum(np.log(conv_s), 0.0)


def rule_value(rules: pd.DataFrame, n_baskets: int, measure: str = "conf", beta: float = 0.0) -> np.ndarray:
    """Ranking score of every rule A -> c (higher = stronger)."""
    n_rule, n_ante, n_cons = (rules[c].to_numpy(np.float64) for c in ("n_rule", "n_ante", "n_cons"))
    p_c = n_cons / n_baskets
    if measure == "conf":
        return rules.confidence.to_numpy() * np.power(p_c, -beta)
    if measure == "conviction":
        return conviction_score(n_rule, n_ante, p_c)
    if measure == "cosine":
        return n_rule / np.sqrt(n_ante * n_cons)
    if measure == "jaccard":
        return n_rule / (n_ante + n_cons - n_rule)
    if measure in ("phi", "chi2"):
        n = float(n_baskets)
        phi = (n * n_rule - n_ante * n_cons) / np.sqrt(n_ante * n_cons * (n - n_ante) * (n - n_cons))
        phi = np.maximum(phi, 0.0)               # only positive association recommends
        return phi if measure == "phi" else n * phi ** 2
    raise ValueError(f"unknown measure {measure!r}; choose from {MEASURES}")


class RulesRec(Recommender):
    def __init__(self, rules: pd.DataFrame, beta: float = 0.0, agg: str = "max",
                 max_ante: int = 2, max_obs: int = 200, name: str | None = None, measure: str = "conf"):
        self.rules = rules if max_ante >= 2 else rules[rules.ante2 < 0]
        self.beta, self.agg, self.max_ante, self.max_obs = beta, agg, max_ante, max_obs
        self.measure = measure
        self.name = name or (f"AR_b{beta}_{agg}_a{max_ante}" if measure == "conf" else f"AR_{measure}_{agg}_a{max_ante}")

    def fit(self, ctx: FitContext) -> "RulesRec":
        super().fit(ctx)
        m = self.n_items
        r = self.rules
        val = rule_value(r, ctx.baskets.n, self.measure, self.beta)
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
