import numpy as np
import pandas as pd

from gmba.evaluate.runner import EvalSet, evaluate
from gmba.recommend.baselines import PopularityRec
from gmba.recommend.base import Recommender

from test_recommenders import ctx


class OneItem(Recommender):
    """Scores only item 4, to exercise the pure-vs-backfill distinction."""
    name = "one"

    def scores(self, observed):
        s = np.zeros(self.n_items)
        s[4] = 1.0
        return s


def holdout():
    return pd.DataFrame({"user_id": [1, 1, 1, 2, 2],
                         "item_idx": [0, 2, 4, 1, 3],
                         "hidden": [False, True, True, False, True]})


def test_evalset_and_backfill():
    c = ctx()
    es = EvalSet.from_holdout(holdout())
    assert [list(o) for o in es.observed] == [[0], [1]]
    res = evaluate(OneItem().fit(c), es, c.catalog, k=3)
    pure, _ = res["pure"]
    fill, per = res["backfill"]
    assert pure["availability_any"] == 1.0 and pure["availability_full"] == 0.0
    # user 1: item 4 hidden -> hit; user 2: item 4 not hidden -> miss
    assert pure["hit@3"] == 0.5
    # backfill adds popular unread items (lowest item_idx first), never observed ones
    assert fill["hit@3"] >= pure["hit@3"]


def test_popularity_excludes_observed():
    c = ctx()
    rec = PopularityRec().fit(c)
    recs, n = rec.recommend(np.array([0]), 3)
    assert 0 not in recs and n == 3
