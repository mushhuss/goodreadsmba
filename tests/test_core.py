"""Correctness tests on small synthetic data (no Goodreads data needed)."""
import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from gmba.evaluate.metrics import user_metrics
from gmba.evaluate.stats import paired_bootstrap
from gmba.mining.fim_backend import itemsets_to_frame, mine_inprocess, itemset_signature
from gmba.mining.pairs import pair_counts, topk_neighbors
from gmba.mining.rules import generate_rules
from gmba.split import make_holdout
from gmba.transactions import cap_baskets

BASKETS = [[0, 1, 2], [1, 3, 4], [0, 2, 4], [0, 1, 2, 3], [1, 2], [0, 2], [4], [0, 1, 2, 4]]


def brute_force(tracts, min_count, zmax=3):
    counts = {}
    for t in tracts:
        for z in range(1, zmax + 1):
            for c in itertools.combinations(sorted(t), z):
                counts[c] = counts.get(c, 0) + 1
    return {c: n for c, n in counts.items() if n >= min_count}


def to_X(tracts, n_items=5):
    rows = [r for r, t in enumerate(tracts) for _ in t]
    cols = [i for t in tracts for i in t]
    return sp.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(tracts), n_items))


@pytest.mark.parametrize("supp", [2, 3])
def test_algorithms_agree_with_brute_force(supp):
    ref = brute_force(BASKETS, supp)
    sigs = set()
    for algo in ("apriori", "fpgrowth", "eclat"):
        df = itemsets_to_frame(mine_inprocess(BASKETS, algo, supp, 3))
        got = {tuple(int(x) for x in r[:3] if x >= 0): int(r[3]) for r in df.itertuples(index=False)}
        assert got == ref, algo
        sigs.add(itemset_signature(df))
    assert len(sigs) == 1


def test_pair_supports_match_sparse_product():
    df = itemsets_to_frame(mine_inprocess(BASKETS, "fpgrowth", 1, 2))
    C = pair_counts(to_X(BASKETS)).toarray()
    for r in df[(df.b >= 0)].itertuples():
        assert C[r.a, r.b] == r.count


def test_rule_metrics():
    df = itemsets_to_frame(mine_inprocess(BASKETS, "apriori", 1, 3))
    rules = generate_rules(df, n_baskets=len(BASKETS), n_items=5)
    r = rules[(rules.ante1 == 0) & (rules.ante2 < 0) & (rules.cons == 2)].iloc[0]
    # item 0 in 5 baskets, {0,2} in 5 baskets, item 2 in 6 baskets
    assert r.confidence == pytest.approx(5 / 5)
    assert r.lift == pytest.approx(1.0 / (6 / 8))
    r2 = rules[(rules.ante1 == 0) & (rules.ante2 == 1) & (rules.cons == 2)].iloc[0]
    # {0,1} in 3 baskets, {0,1,2} in 3 baskets
    assert r2.confidence == pytest.approx(1.0)


def test_topk_neighbors_conf():
    S = topk_neighbors(to_X(BASKETS), k=4).toarray()
    C = pair_counts(to_X(BASKETS)).toarray()
    cnt = np.asarray(to_X(BASKETS).sum(axis=0)).ravel()
    assert S[0, 2] == pytest.approx(C[0, 2] / cnt[0])


def test_user_metrics():
    m = user_metrics(np.array([5, 1, -1, 7]), np.array([1, 7, 9]), k=4)
    assert m["hits"] == 2 and m["precision"] == 0.5
    assert m["recall"] == pytest.approx(2 / 3) and m["hit"] == 1.0
    disc = 1 / np.log2(np.arange(2, 6))
    assert m["ndcg"] == pytest.approx((disc[1] + disc[3]) / disc[:3].sum())


def test_holdout_deterministic_and_sized():
    pos = pd.DataFrame({"user_id": np.repeat([1, 2, 3], [10, 5, 3]), "item_idx": np.r_[0:10, 0:5, 0:3]})
    a = make_holdout(pos, min_pos=5, frac=0.2, seed=1)
    b = make_holdout(pos, min_pos=5, frac=0.2, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.user_id) == {1, 2}                      # user 3 below min_pos
    assert a.groupby("user_id").hidden.sum().to_dict() == {1: 2, 2: 1}


def test_cap_baskets():
    X = to_X([[0, 1, 2, 3, 4], [0, 1]])
    Y = cap_baskets(X, 3, seed=0)
    assert list(np.diff(Y.indptr)) == [3, 2]
    assert set(Y[0].indices) <= {0, 1, 2, 3, 4}


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    a = rng.random(500) + 0.1
    res = paired_bootstrap(a, a - 0.1, n_boot=200)
    assert res["ci_lo"] > 0
