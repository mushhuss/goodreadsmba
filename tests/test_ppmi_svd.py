import numpy as np
import scipy.sparse as sp

from gmba.recommend.ppmi_svd import PPMISVD, ppmi_matrix


def _toy(seed=0, users=60, items=15, p=0.3):
    rng = np.random.default_rng(seed)
    return sp.csr_matrix((rng.random((users, items)) < p).astype(np.float32))


def test_ppmi_matches_brute_force_and_blocking():
    X = _toy()
    C = (X.T @ X).toarray().astype(float)
    np.fill_diagonal(C, 0)
    r = C.sum(1)
    with np.errstate(divide="ignore"):
        pmi = np.log(C) + np.log((r ** 0.75).sum()) - np.log(r)[:, None] - 0.75 * np.log(r)[None, :]
    want = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
    for block in (4, 1000):                       # row blocking must not change the result
        P, _ = ppmi_matrix(X, 0.75, block=block)
        assert np.allclose(P.toarray(), want, atol=1e-5)


def test_scores_are_cosine_sums_or_max():
    X = _toy(1)
    m = PPMISVD(dim=4).fit_matrix(X)
    assert np.allclose(np.linalg.norm(m.W, axis=1)[np.linalg.norm(m.W, axis=1) > 0], 1.0, atol=1e-5)
    obs = np.array([0, 3])
    cos = m.W @ m.W[obs].T
    assert np.allclose(m.scores(obs), np.maximum(cos.sum(1), 0), atol=1e-5)
    m.agg = "max"
    assert np.allclose(m.scores(obs), np.maximum(cos.max(1), 0), atol=1e-5)
    assert not m.scores(np.array([], dtype=int)).any()
