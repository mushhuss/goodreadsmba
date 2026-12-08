"""Item embeddings from co-occurrence: PPMI + truncated SVD, a cheap stand-in for item2vec.

Skip-gram with negative sampling (word2vec, and item2vec when the "sentences" are reader shelves)
implicitly factorises a shifted pointwise mutual information (PMI) matrix of item-context pairs
(Levy & Goldberg 2014). Factorising the positive PMI matrix directly gives embeddings of the same
kind without SGD: the pair counts X^T X are computed once and one truncated SVD replaces epochs of
training. The whole shelf is the context window, as in item2vec.

Fit (train baskets X, users x items, binary):
  C       = X^T X with the diagonal removed       pair counts: readers who shelved both i and j
  r_i     = sum_j C_ij                              how often i appears in any pair
  PMI_ij  = log( C_ij * sum_k r_k^a / (r_i * r_j^a) )
            a = 0.75 is word2vec's context smoothing: it raises the probability of rare contexts,
            which damps the huge PMI that a single chance co-occurrence of two rare books would get
  PPMI    = max(PMI, 0)                              only "more often together than chance" counts
  PPMI    ~ U S V^T (rank `dim`),  item vector w_i = row i of U S^p, scaled to unit length

Score for a reader (agg), clipped at 0; every w has unit length, so these are cosine similarities:
  sum   s_j = sum_{i in observed} w_j . w_i     (equals w_j . sum_i w_i: one centroid for the whole shelf)
  max   s_j = max_{i in observed} w_j . w_i     ("closest to any one liked book", like max over rules)
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from .base import FitContext, Recommender


def ppmi_matrix(X: sp.csr_matrix, alpha: float = 0.75, block: int = 4000) -> tuple[sp.csr_matrix, dict]:
    """Sparse PPMI matrix of the item-item co-occurrence counts of X. Built in row blocks to cap memory."""
    X = sp.csr_matrix(X, dtype=np.float32)
    Xc = X.tocsc()
    n = X.shape[1]
    # r_i = sum_j C_ij (diagonal excluded) = sum over baskets containing i of (basket size - 1)
    sizes = np.diff(X.indptr).astype(np.float64)
    r = np.asarray(Xc.T @ (sizes - 1.0)).ravel()
    ra = np.power(r, alpha)
    log_ra_sum = np.log(ra.sum())
    rows, cols, vals, n_pairs = [], [], [], 0
    for a in range(0, n, block):
        b = min(n, a + block)
        Cb = (Xc[:, a:b].T @ X).tocoo()                       # rows a..b of X^T X
        i, j, c = Cb.row + a, Cb.col, Cb.data.astype(np.float64)
        off = i != j
        i, j, c = i[off], j[off], c[off]
        n_pairs += len(c)
        pmi = np.log(c) + log_ra_sum - np.log(r[i]) - alpha * np.log(r[j])
        keep = pmi > 0
        rows.append(i[keep].astype(np.int32))
        cols.append(j[keep].astype(np.int32))
        vals.append(pmi[keep].astype(np.float32))
    P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return P, {"cooccurring_pairs": int(n_pairs), "ppmi_nnz": int(P.nnz)}


class PPMISVD(Recommender):
    def __init__(self, dim: int = 128, alpha: float = 0.75, power: float = 0.5, seed: int = 0,
                 agg: str = "sum", name: str | None = None):
        self.dim, self.alpha, self.power, self.seed, self.agg = dim, alpha, power, seed, agg
        self.name = name or f"PPMI_SVD_d{dim}_{agg}"

    def fit(self, ctx: FitContext) -> "PPMISVD":
        super().fit(ctx)
        return self.fit_matrix(ctx.baskets.X)

    def fit_matrix(self, X: sp.csr_matrix) -> "PPMISVD":
        t0 = time.perf_counter()
        P, info = ppmi_matrix(X, self.alpha)
        t1 = time.perf_counter()
        U, S, _ = randomized_svd(P, self.dim, n_iter=5, random_state=self.seed)
        del P
        self.U, self.S = U, S
        self.set_factors(U, S)
        self.info = {**info, "ppmi_seconds": t1 - t0, "svd_seconds": time.perf_counter() - t1}
        self.n_items = X.shape[1]
        return self

    def set_factors(self, U: np.ndarray, S: np.ndarray) -> "PPMISVD":
        """Item vectors from an SVD (lets one rank-256 SVD serve rank 64 and 128 too)."""
        W = U[:, : self.dim] * np.power(S[: self.dim], self.power)
        norms = np.linalg.norm(W, axis=1, keepdims=True)
        self.W = (W / np.where(norms > 0, norms, 1.0)).astype(np.float32)
        return self

    def scores(self, observed: np.ndarray) -> np.ndarray:
        if len(observed) == 0:
            return np.zeros(self.W.shape[0])
        if self.agg == "max":
            s = (self.W @ self.W[observed].T).max(axis=1)
        else:
            s = self.W @ self.W[observed].sum(axis=0)
        return np.maximum(s, 0.0).astype(np.float64)
