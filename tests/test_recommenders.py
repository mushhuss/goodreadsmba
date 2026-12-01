import numpy as np
import pandas as pd
import scipy.sparse as sp

from gmba.mining.fim_backend import itemsets_to_frame, mine_inprocess
from gmba.mining.rules import generate_rules
from gmba.recommend.base import FitContext
from gmba.recommend.baselines import PopularityRec
from gmba.recommend.rerank import SeriesFilter
from gmba.recommend.rules_rec import RulesRec
from gmba.transactions import Baskets

from test_core import BASKETS, to_X


def ctx():
    X = to_X(BASKETS)
    cat = pd.DataFrame({"item_idx": range(5), "n_pos": np.asarray(X.sum(axis=0)).ravel(),
                        "pop_tier": "head", "primary_genre": list("aabbc"),
                        "series_keys": [["s|1"], ["s|1"], [], [], []]})
    return FitContext(Baskets(X, np.arange(len(BASKETS)), "pos", None), cat, {}, 0)


def test_rules_rec_scores_match_rules():
    c = ctx()
    rules = generate_rules(itemsets_to_frame(mine_inprocess(BASKETS, "apriori", 1, 3)), len(BASKETS), 5)
    rec = RulesRec(rules, agg="max").fit(c)
    s = rec.scores(np.array([0, 1]))
    fired = rules[rules.ante1.isin([0, 1]) & ((rules.ante2 < 0) | rules.ante2.isin([0, 1]))]
    expect = fired.groupby("cons").confidence.max()
    for item, v in expect.items():
        assert s[item] == np.float64(v)
    recs, n = rec.recommend(np.array([0, 1]), 3)
    assert 0 not in recs and 1 not in recs


def test_series_filter_removes_same_series():
    c = ctx()
    base = PopularityRec().fit(c)
    rec = SeriesFilter(base).fit(c)
    recs, _ = rec.recommend(np.array([0]), 4)
    assert 1 not in recs            # item 1 shares series 10 with observed item 0
