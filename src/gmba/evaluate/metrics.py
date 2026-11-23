"""Top-k metrics for one user and aggregation over users.

For user u with hidden set H and ranked list L (k slots, -1 = empty slot):
  hits        |L ∩ H|
  precision   hits / k              (empty slots count as misses)
  recall      hits / min(k, |H|)    (normalised: 1.0 is achievable)
  recall_raw  hits / |H|
  hit         1[hits > 0]
  ndcg        DCG / IDCG with binary relevance, IDCG over min(k, |H|) hits
"""
from __future__ import annotations

import numpy as np

_DISCOUNT = 1.0 / np.log2(np.arange(2, 202))


def user_metrics(recs: np.ndarray, hidden: np.ndarray, k: int) -> dict:
    rel = np.isin(recs[:k], hidden) & (recs[:k] >= 0)
    hits = int(rel.sum())
    ideal = min(k, len(hidden))
    dcg = float((rel * _DISCOUNT[:k]).sum())
    idcg = float(_DISCOUNT[:ideal].sum())
    return {
        "hits": hits,
        "precision": hits / k,
        "recall": hits / ideal if ideal else 0.0,
        "recall_raw": hits / len(hidden) if len(hidden) else 0.0,
        "hit": float(hits > 0),
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def catalog_coverage(all_recs: np.ndarray, n_items: int) -> float:
    r = all_recs[all_recs >= 0]
    return len(np.unique(r)) / n_items
