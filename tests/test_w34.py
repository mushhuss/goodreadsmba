"""Weeks 3-4 models on tiny synthetic data."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from gmba.w34 import rating as R
from gmba.w34 import topn as T
from gmba.w34.exp_w4 import fuse


def X_small(seed=0, n_u=60, n_i=12):
    rng = np.random.default_rng(seed)
    X = (rng.random((n_u, n_i)) < 0.35).astype(np.float32)
    X[:, 0] = 1                       # a very popular item
    return sp.csr_matrix(X)


def test_ease_matches_closed_form():
    X = X_small()
    m = T.EASE(lam=5.0, n_top=X.shape[1]).fit(X)
    G = (X.T @ X).toarray().astype(np.float64)
    P = np.linalg.inv(G + 5.0 * np.eye(G.shape[0]))
    B = np.eye(G.shape[0]) - P / np.diag(P)
    assert np.allclose(np.diag(m.B), 0)
    assert np.allclose(m.B, B, atol=1e-4)


def test_ease_never_scores_items_outside_top_n():
    X = X_small()
    m = T.EASE(lam=5.0, n_top=5).fit(X)
    s = m.score(X[:3])
    assert np.isneginf(s[:, 5:]).all() and np.isfinite(s[:, :5]).all()


def test_item_cosine_is_cosine():
    X = X_small()
    S = T.item_cosine_multi(X, shrinks=(0,), ks=(X.shape[1],))[(0, X.shape[1])].toarray()
    D = X.toarray()
    n = np.linalg.norm(D, axis=0)
    C = (D.T @ D) / np.outer(n, n)
    np.fill_diagonal(C, 0)
    assert np.allclose(S, C, atol=1e-5)


def test_rp3_rows_are_distributions():
    W = T.rp3_multi(X_small(), alphas=(1.0,), betas=(0.5,), k=11)[(1.0, 0.5)]
    rs = np.asarray(W.sum(axis=1)).ravel()
    assert np.allclose(rs[rs > 0], 1.0)
    assert (W.diagonal() == 0).all()


def test_ials_recovers_cooccurrence():
    # two disjoint "communities": users who read items 0-2 vs items 3-5
    rows = [[0, 1, 2]] * 20 + [[3, 4, 5]] * 20
    X = sp.csr_matrix((np.ones(120), (np.repeat(np.arange(40), 3), np.concatenate(rows))), shape=(40, 6))
    m = T.IALS(f=4, alpha=10, lam=0.1, iters=10).fit(X)
    s = m.score(sp.csr_matrix(([1.0], ([0], [0])), shape=(1, 6)))[0]
    assert s[[1, 2]].min() > s[[3, 4, 5]].max()


def test_fuse_prefers_items_ranked_high_by_both():
    lists = {"a": np.array([[1, 2, 3] + list(range(4, 201))]), "b": np.array([[2, 1, 9] + list(range(10, 207))])}
    out = fuse(lists, {"a": 1, "b": 1}, n_items=300)
    assert set(out[0, :2]) == {1, 2}


def test_als_factors_fit_observed_entries():
    rng = np.random.default_rng(0)
    U, V = rng.normal(size=(30, 2)), rng.normal(size=(20, 2))
    M = U @ V.T
    mask = rng.random(M.shape) < 0.6
    E = sp.csr_matrix(np.where(mask, M, 0))
    P, Q = R.als_factors(E, f=2, lam=1e-4, iters=30)
    err = (P @ Q.T - M)[mask]
    assert np.sqrt(np.mean(err ** 2)) < 0.05


def test_concordance_perfect_and_reversed():
    df = pd.DataFrame({"user_id": [1, 1, 1], "rating": [5, 3, 1], "p": [4.5, 3.0, 2.0], "q": [1.0, 2.0, 3.0]})
    assert R.concordance(df, "p")[0] == 1.0
    assert R.concordance(df, "q")[0] == 0.0


def test_auc_pos_neg():
    assert R.auc_pos_neg(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert R.auc_pos_neg(np.array([1.0]), np.array([1.0])) == 0.5
