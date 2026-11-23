"""Association rules A -> c from frequent itemsets (|A| in {1, 2}, single consequent).

For itemset I with count n_I and consequent c in I, A = I \\ {c}:
  support    = n_I / N
  confidence = n_I / n_A               = P(c | A)
  lift       = confidence / (n_c / N)  = how much A raises the chance of c
  leverage   = n_I/N - (n_A/N)(n_c/N)
  conviction = (1 - P(c)) / (1 - confidence)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _key(a: np.ndarray, b: np.ndarray, m: int) -> np.ndarray:
    return a.astype(np.int64) * m + b.astype(np.int64)


def generate_rules(itemsets: pd.DataFrame, n_baskets: int, n_items: int,
                   min_conf: float = 0.0, max_ante: int = 2) -> pd.DataFrame:
    singles = itemsets[itemsets.b < 0]
    item_cnt = np.zeros(n_items, dtype=np.int64)
    item_cnt[singles.a.to_numpy()] = singles["count"].to_numpy()

    pairs = itemsets[(itemsets.b >= 0) & (itemsets.c < 0)]
    pa, pb, pn = pairs.a.to_numpy(), pairs.b.to_numpy(), pairs["count"].to_numpy()
    parts = [
        # a -> b and b -> a
        pd.DataFrame({"ante1": pa, "ante2": -1, "cons": pb, "n_rule": pn, "n_ante": item_cnt[pa]}),
        pd.DataFrame({"ante1": pb, "ante2": -1, "cons": pa, "n_rule": pn, "n_ante": item_cnt[pb]}),
    ]
    if max_ante >= 2:
        tri = itemsets[itemsets.c >= 0]
        if len(tri):
            pkeys = _key(pa, pb, n_items)
            order = np.argsort(pkeys)
            pkeys, pcnt = pkeys[order], pn[order]

            def pair_count(x, y):
                k = _key(x, y, n_items)
                pos = np.searchsorted(pkeys, k)
                assert np.all(pkeys[pos] == k), "pair subset missing (not downward closed?)"
                return pcnt[pos]

            ta, tb, tc, tn = (tri[col].to_numpy() for col in ("a", "b", "c", "count"))
            for x, y, z in ((ta, tb, tc), (ta, tc, tb), (tb, tc, ta)):  # {x,y} -> z, x<y
                parts.append(pd.DataFrame({"ante1": x, "ante2": y, "cons": z, "n_rule": tn,
                                           "n_ante": pair_count(x, y)}))
    r = pd.concat(parts, ignore_index=True)
    N = float(n_baskets)
    p_c = item_cnt[r.cons.to_numpy()] / N
    r["n_cons"] = item_cnt[r.cons.to_numpy()]
    r["support"] = r.n_rule / N
    r["confidence"] = r.n_rule / r.n_ante
    r["lift"] = r.confidence / p_c
    r["leverage"] = r.support - (r.n_ante / N) * p_c
    with np.errstate(divide="ignore"):
        r["conviction"] = np.where(r.confidence < 1, (1 - p_c) / (1 - r.confidence), np.inf)
    r = r[r.confidence >= min_conf].reset_index(drop=True)
    for col in ("ante1", "ante2", "cons"):
        r[col] = r[col].astype(np.int32)
    return r
