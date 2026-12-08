import numpy as np
import pandas as pd
import scipy.sparse as sp

from gmba.recommend.tiered import SeriesNext, TieredConviction, parse_series


def test_parse_series_whole_numbers_only():
    works = pd.DataFrame({"work_key": [1, 2, 3, 4, 5],
                          "title": ["Book (Saga, #2)", "Novella (Saga, #2.5)", "Box (Saga, #1-3)",
                                    "No comma (Saga #3)", "Standalone"],
                          "author_id": [7.0, 7.0, 7.0, 7.0, 7.0]})
    s = parse_series(works)
    assert s.work_key.tolist() == [1, 4]
    assert s.pos.tolist() == [2, 3] and s.sid.nunique() == 1 and s.sid.iloc[0] == "saga|7"


def _series_fixture():
    # catalog: A#1..A#4 = items 0..3, B#1..B#2 = items 4..5
    cat = pd.DataFrame({"work_key": [10, 11, 12, 13, 20, 21], "item_idx": range(6)})
    sw = pd.DataFrame({"work_key": [10, 11, 12, 13, 20, 21],
                       "sid": ["a|1"] * 4 + ["b|1"] * 2, "pos": [1, 2, 3, 4, 1, 2]})
    return SeriesNext(cat, sw)


def test_series_next_rules():
    nxt = _series_fixture()
    # A has 2 books read, B has 1 -> A wins; lowest number after the furthest read (#2) is #3
    assert nxt.pick([("a|1", 1, 5), ("a|1", 2, 4), ("b|1", 1, 5)], {0, 1, 4}) == 2
    # the furthest A book rated 2 stars -> skip A, fall back to B
    assert nxt.pick([("a|1", 1, 5), ("a|1", 2, 2), ("b|1", 1, 5)], {0, 1, 4}) == 5
    # rating 0 = read but not rated: does not skip
    assert nxt.pick([("a|1", 1, 0), ("a|1", 2, 0)], {0, 1}) == 2
    # #3 already read (e.g. outside the history's series rows) -> next is #4
    assert nxt.pick([("a|1", 1, 5), ("a|1", 2, 5)], {0, 1, 2}) == 3
    # finished series and nothing else -> no pick
    assert nxt.pick([("b|1", 1, 5), ("b|1", 2, 5)], {4, 5}) == -1


class _StubConviction:
    """Fixed scores; R1 marks which items are rule consequents (recommendable)."""
    measure = "conviction"

    def __init__(self, scores, recommendable):
        self.s = np.asarray(scores, np.float64)
        n = len(self.s)
        self.R1 = sp.csr_matrix((np.ones(len(recommendable)), (np.zeros(len(recommendable), int), recommendable)),
                                shape=(n, n))
        self.cons2, self.val2 = np.empty(0, int), np.empty(0)

    def scores(self, observed):
        return self.s.copy()


def test_tier_quotas_series_slot_and_order():
    n = 15
    reads = np.arange(n, 0, -1, dtype=float) * 10           # item 0 most read ... item 14 least read
    scores = np.linspace(1, 2, n)                            # less-read items score higher
    base = _StubConviction(scores, recommendable=np.arange(n))
    m = TieredConviction(base, reads)
    assert (m.tier[:5] == 0).all() and (m.tier[5:10] == 1).all() and (m.tier[10:] == 2).all()
    exclude = np.array([14])                                 # read: never recommended
    recs, info = m.recommend(np.array([0]), exclude, series_item=7, k=10)
    assert recs[0] == 7 and 14 not in recs and len(set(recs.tolist())) == 10
    rest = recs[1:]
    assert [int(m.tier[i]) for i in rest] == [0] * 3 + [1] * 3 + [2] * 3
    assert np.all(np.diff(reads[rest]) < 0)                 # most to least read after the series slot
    assert set(rest[:3].tolist()) == {2, 3, 4}               # best conviction picks within the popular tier
    assert info == {"tier_short": 0, "backfill": 0}
    # no series pick -> four popular slots
    recs, _ = m.recommend(np.array([0]), exclude, k=10)
    assert [int(m.tier[i]) for i in recs] == [0] * 4 + [1] * 3 + [2] * 3


def test_tier_shortfall_borrows_then_backfills():
    n = 12
    reads = np.arange(n, 0, -1, dtype=float)
    scores = np.zeros(n)
    scores[[0, 1, 2, 3, 4, 5]] = 1.0                         # only popular/mid books fire
    base = _StubConviction(scores, recommendable=np.arange(9))
    m = TieredConviction(base, reads)
    recs, info = m.recommend(np.array([], int), np.array([], int), k=8)
    assert info["tier_short"] > 0 and len(set(recs.tolist())) == 8
    assert set(range(6)) <= set(recs.tolist())               # every firing pick is used before backfill
    assert info["backfill"] == 2 and set(recs.tolist()) - set(range(6)) == {6, 7}   # then most-read unread
