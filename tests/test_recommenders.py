import numpy as np
import pandas as pd
import scipy.sparse as sp

from gmba.mining.fim_backend import itemsets_to_frame, mine_inprocess
from gmba.mining.rules import generate_rules
from gmba.recommend.base import FitContext
from gmba.recommend.baselines import PopularityRec
from gmba.recommend.rerank import SeriesFilter
from gmba.recommend.rules_rec import RulesRec, conviction_score, rule_value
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


def test_null_invariant_measures_match_definition():
    rules = generate_rules(itemsets_to_frame(mine_inprocess(BASKETS, "apriori", 1, 3)), len(BASKETS), 5)
    sets = [set(b) for b in BASKETS]
    cnt = lambda items: sum(items <= b for b in sets)  # noqa: E731
    cos, jac = rule_value(rules, len(BASKETS), "cosine"), rule_value(rules, len(BASKETS), "jaccard")
    for k, r in enumerate(rules.itertuples()):
        a = {r.ante1} | ({r.ante2} if r.ante2 >= 0 else set())
        n_xy, n_x, n_y = cnt(a | {r.cons}), cnt(a), cnt({r.cons})
        assert np.isclose(cos[k], n_xy / np.sqrt(n_x * n_y))
        assert np.isclose(jac[k], n_xy / (n_x + n_y - n_xy))
    # null invariance: adding empty baskets (shelves with neither book) changes nothing
    padded = rule_value(rules, len(BASKETS) + 1000, "cosine")
    assert np.allclose(padded, cos)


def test_conviction_score_is_finite_and_penalises_popularity():
    n_ante = np.array([20.0, 20.0, 20.0, 20.0])
    n_rule = np.array([20.0, 10.0, 10.0, 15.0])     # conf 1.0 | 0.5 | 0.5 | 0.75
    p_c = np.array([0.01, 0.01, 0.20, 0.01])
    s = conviction_score(n_rule, n_ante, p_c)
    assert np.all(np.isfinite(s)) and np.all(s >= 0)
    assert s[1] > s[2]                               # same confidence, more popular consequent -> lower
    assert s[0] > s[3] > s[1]                        # same popularity, higher confidence -> higher


def test_series_filter_removes_same_series():
    c = ctx()
    base = PopularityRec().fit(c)
    rec = SeriesFilter(base).fit(c)
    recs, _ = rec.recommend(np.array([0]), 4)
    assert 1 not in recs            # item 1 shares series 10 with observed item 0


def test_phi_and_chi2_match_contingency_table():
    rules = generate_rules(itemsets_to_frame(mine_inprocess(BASKETS, "apriori", 1, 3)), len(BASKETS), 5)
    n = len(BASKETS)
    sets = [set(b) for b in BASKETS]
    cnt = lambda items: sum(items <= b for b in sets)  # noqa: E731
    phi, chi2 = rule_value(rules, n, "phi"), rule_value(rules, n, "chi2")
    for k, r in enumerate(rules.itertuples()):
        a = {r.ante1} | ({r.ante2} if r.ante2 >= 0 else set())
        n11 = cnt(a | {r.cons}); n1_, n_1 = cnt(a), cnt({r.cons})
        n10, n01 = n1_ - n11, n_1 - n11
        n00 = n - n11 - n10 - n01
        den = np.sqrt(n1_ * n_1 * (n - n1_) * (n - n_1))
        expect = max((n11 * n00 - n10 * n01) / den, 0.0) if den else 0.0
        assert np.isclose(phi[k], expect)
        # 2x2 chi-square = sum (O - E)^2 / E over the four cells, for positively associated rules
        obs = np.array([[n11, n10], [n01, n00]], float)
        exp = np.outer(obs.sum(1), obs.sum(0)) / n
        if expect > 0:
            assert np.isclose(chi2[k], ((obs - exp) ** 2 / exp).sum())
        else:
            assert chi2[k] == 0.0
