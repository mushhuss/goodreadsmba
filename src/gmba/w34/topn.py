"""Model B: "what should this reader read next?" -> a ranked top-N list.

Every model maps a batch of readers' histories (sparse users x items; binary, plus a parallel matrix of
star ratings for the models that use them) to a dense score matrix. Already-read books are masked by the
evaluator; ties (incl. "no opinion" = 0) are broken by popularity, which is the Week-2 popularity backfill.

  ItemKNN   cosine item-item similarity with shrinkage, top-k neighbours per item
  RP3beta   3-step random walk user->item->user->item, popularity-penalised by pop^beta (Paudel et al. 2017)
  EASE      closed-form linear autoencoder B = argmin ||X - XB||^2 + lam||B||^2, diag(B)=0 (Steck 2019),
            restricted to the N most popular books so the N x N inverse fits in memory
  PureSVD   truncated SVD of the user x item matrix, readers folded in as x V V^T (Cremonesi et al. 2010)
  IALS      implicit-feedback ALS with confidence 1 + alpha (Hu, Koren, Volinsky 2008), readers folded in
  Content   item-item cosine of text embeddings (shelf tags or descriptions): no co-reading data at all
  RatingMF  Model A's factorisation used as a ranker: recommend the books with the highest PREDICTED STARS
  Rules     the Week 1-2 association-rule recommender, wrapped for batch scoring
  Fusion    weighted reciprocal-rank fusion of several models' top lists
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd


def _blocks(n, size):
    for a in range(0, n, size):
        yield a, min(a + size, n)


def _topk_rows(D: np.ndarray, k: int, start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the k largest entries of each row of a dense block (diagonal already zeroed)."""
    k = min(k, D.shape[1] - 1)
    idx = np.argpartition(-D, k, axis=1)[:, :k]
    v = np.take_along_axis(D, idx, axis=1)
    r = np.repeat(np.arange(start, start + D.shape[0]), k)
    keep = v.ravel() > 0
    return r[keep], idx.ravel()[keep], v.ravel()[keep]


class TopN:
    name = "model"
    uses_ratings = False

    def fit(self, X: sp.csr_matrix):
        self.n_items = X.shape[1]
        return self

    def score(self, Xb: sp.csr_matrix, Rb: sp.csr_matrix | None = None) -> np.ndarray:
        raise NotImplementedError


class Popularity(TopN):
    name = "R1_popularity"

    def fit(self, X):
        super().fit(X)
        self.pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
        return self

    def score(self, Xb, Rb=None):
        return np.broadcast_to(self.pop, (Xb.shape[0], self.n_items)).copy()


class ItemSim(TopN):
    """Base for models whose score is x_u @ S with a sparse item x item S."""

    def score(self, Xb, Rb=None):
        return np.asarray((Xb @ self.S).todense())


def item_cosine_multi(X: sp.csr_matrix, shrinks=(0,), ks=(200,), block: int = 2000) -> dict:
    """{(shrink, k): S} item-item cosine (with shrinkage in the denominator), computed in one pass."""
    Xc = X.tocsc().astype(np.float32)
    XT = Xc.T.tocsr()
    n = X.shape[1]
    norm = np.sqrt(np.asarray(Xc.multiply(Xc).sum(axis=0)).ravel()).astype(np.float32)
    kmax = max(ks)
    parts = {s: ([], [], []) for s in shrinks}
    for a, b in _blocks(n, block):
        C = (XT[a:b] @ Xc).toarray()
        C[np.arange(b - a), np.arange(a, b)] = 0
        for s in shrinks:
            D = C / (norm[a:b, None] * norm[None, :] + s + 1e-9)
            r, c, v = _topk_rows(D, kmax, a)
            parts[s][0].append(r); parts[s][1].append(c); parts[s][2].append(v)
    out = {}
    for s in shrinks:
        r, c, v = (np.concatenate(x) for x in parts[s])
        Sfull = sp.csr_matrix((v, (r, c)), shape=(n, n))
        for k in ks:
            out[(s, k)] = Sfull if k == kmax else _truncate_rows(Sfull, k)
    return out


def _truncate_rows(S: sp.csr_matrix, k: int) -> sp.csr_matrix:
    S = S.tocsr()
    rows, cols, vals = [], [], []
    for i in range(S.shape[0]):
        a, b = S.indptr[i], S.indptr[i + 1]
        if b - a > k:
            top = np.argpartition(-S.data[a:b], k - 1)[:k] + a
        else:
            top = np.arange(a, b)
        rows.append(np.full(len(top), i)); cols.append(S.indices[top]); vals.append(S.data[top])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=S.shape)


class ItemKNN(ItemSim):
    def __init__(self, S: sp.csr_matrix, name: str):
        self.S, self.name = S, name


def rp3_multi(X: sp.csr_matrix, alphas=(1.0,), betas=(0.0,), k: int = 200, block: int = 2000) -> dict:
    """{(alpha, beta): W}. W_ij = sum_u P(u|i)^a P(j|u)^a / pop_j^b, top-k per row, rows L1-normalised."""
    pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
    n = X.shape[1]
    out = {}
    for a_ in alphas:
        Pui = sp.csr_matrix(X / np.maximum(X.sum(axis=1), 1)).power(a_).astype(np.float32).tocsc()   # users x items
        XT = X.T.tocsr()
        Piu = sp.csr_matrix(XT / np.maximum(XT.sum(axis=1), 1)).power(a_).astype(np.float32).tocsr()  # items x users
        parts = {b_: ([], [], []) for b_ in betas}
        for a, b in _blocks(n, block):
            W = (Piu[a:b] @ Pui).toarray()
            W[np.arange(b - a), np.arange(a, b)] = 0
            for b_ in betas:
                D = W / np.power(np.maximum(pop, 1), b_)[None, :]
                r, c, v = _topk_rows(D, k, a)
                parts[b_][0].append(r); parts[b_][1].append(c); parts[b_][2].append(v)
        for b_ in betas:
            r, c, v = (np.concatenate(x) for x in parts[b_])
            S = sp.csr_matrix((v, (r, c)), shape=(n, n))
            rs = np.asarray(S.sum(axis=1)).ravel()
            out[(a_, b_)] = sp.diags(1 / np.maximum(rs, 1e-12)) @ S
    return out


class EASE(TopN):
    def __init__(self, lam: float, n_top: int, name: str | None = None):
        self.lam, self.n_top = lam, n_top
        self.name = name or f"EASE_l{lam}_n{n_top}"

    @staticmethod
    def gram(X: sp.csr_matrix, n_top: int) -> np.ndarray:
        Xt = X[:, :n_top].astype(np.float32).tocsr()   # item_idx is popularity order: first n = most popular
        return np.asarray(Xt.T @ Xt.toarray(), dtype=np.float32)   # sparse x dense: avoids a ~dense sparse result

    def fit_from_gram(self, G: np.ndarray, n_items: int):
        from scipy.linalg import lapack
        self.n_items = n_items
        A = np.array(G, dtype=np.float32, order="F", copy=True)
        A[np.diag_indices_from(A)] += self.lam
        c, info = lapack.spotrf(A, lower=False, overwrite_a=True)        # G + lam I is SPD: Cholesky inverse
        assert info == 0, f"cholesky failed ({info})"
        P, info = lapack.spotri(c, lower=False, overwrite_c=True)
        assert info == 0
        P = np.triu(P) + np.triu(P, 1).T
        B = P / (-np.diag(P))[None, :]
        B[np.diag_indices_from(B)] = 0
        self.B = B.astype(np.float32)
        return self

    def fit(self, X):
        return self.fit_from_gram(self.gram(X, self.n_top), X.shape[1])

    def score(self, Xb, Rb=None):
        out = np.full((Xb.shape[0], self.n_items), -np.inf, dtype=np.float64)   # books outside the top-n: never
        out[:, :self.n_top] = Xb[:, :self.n_top] @ self.B
        return out


class PureSVD(TopN):
    def __init__(self, V: np.ndarray, name: str):
        self.V, self.name = V, name
        self.n_items = V.shape[1]

    @staticmethod
    def components(X: sp.csr_matrix, k: int) -> np.ndarray:
        _, _, Vt = randomized_svd(X.astype(np.float32), k, n_iter=5, random_state=0)
        return Vt

    def score(self, Xb, Rb=None):
        return np.asarray(Xb @ self.V.T) @ self.V


class IALS(TopN):
    def __init__(self, f: int = 64, alpha: float = 20.0, lam: float = 1.0, iters: int = 8, name: str | None = None):
        self.f, self.alpha, self.lam, self.iters = f, alpha, lam, iters
        self.name = name or f"iALS_f{f}_a{alpha}_l{lam}"

    def _solve_rows(self, M: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        # thousands of tiny f x f solves: multi-threaded BLAS only adds overhead here
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            return self._solve_rows_1t(M, Y)

    def _solve_rows_1t(self, M: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        YtY = Y.T @ Y
        I = self.lam * np.eye(self.f)
        out = np.zeros((M.shape[0], self.f))
        for r in range(M.shape[0]):
            a, b = M.indptr[r], M.indptr[r + 1]
            if a == b:
                continue
            Yo = Y[M.indices[a:b]]
            out[r] = np.linalg.solve(YtY + self.alpha * (Yo.T @ Yo) + I, (1 + self.alpha) * Yo.sum(axis=0))
        return out

    def fit(self, X):
        super().fit(X)
        t0 = time.perf_counter()
        rng = np.random.default_rng(0)
        X = X.tocsr()
        XT = X.T.tocsr()
        self.Y = rng.normal(0, 0.01, (X.shape[1], self.f))
        for _ in range(self.iters):
            U = self._solve_rows(X, self.Y)
            self.Y = self._solve_rows(XT, U)
        self.fit_s = time.perf_counter() - t0
        return self

    def score(self, Xb, Rb=None):
        return self._solve_rows(Xb.tocsr(), self.Y) @ self.Y.T


def content_sim(E: np.ndarray, k: int = 200, block: int = 4000) -> sp.csr_matrix:
    n = E.shape[0]
    rows, cols, vals = [], [], []
    for a, b in _blocks(n, block):
        D = E[a:b] @ E.T
        D[np.arange(b - a), np.arange(a, b)] = 0
        r, c, v = _topk_rows(D, k, a)
        rows.append(r); cols.append(c); vals.append(v)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


class RatingMF(TopN):
    """Rank books by Model A's predicted stars (book bias + factor match). Rating-prediction as a recommender."""
    uses_ratings = True

    def __init__(self, stage1, use_factors: bool = True, name: str | None = None):
        self.s1, self.use_factors = stage1, use_factors
        self.name = name or ("A4_mf_as_ranker" if use_factors else "A1_book_bias_as_ranker")
        self.n_items = len(stage1.bi)

    def score(self, Xb, Rb=None):
        out = np.empty((Xb.shape[0], self.n_items))
        Rb = Rb.tocsr()
        for r in range(Xb.shape[0]):
            a, b = Rb.indptr[r], Rb.indptr[r + 1]
            fu = self.s1.fold_in(Rb.indices[a:b], Rb.data[a:b].astype(float))
            out[r] = self.s1.bi + (self.s1.Q @ fu["p_u"] if self.use_factors else 0)
        return out


class Rules(TopN):
    def __init__(self, rec, name: str):
        self.rec, self.name = rec, name
        self.n_items = rec.n_items

    def score(self, Xb, Rb=None):
        Xb = Xb.tocsr()
        return np.vstack([self.rec.scores(Xb.indices[Xb.indptr[r]:Xb.indptr[r + 1]]) for r in range(Xb.shape[0])])


class Fusion(TopN):
    """Weighted reciprocal-rank fusion over precomputed top lists: score = sum_m w_m / (c + rank_m)."""

    def __init__(self, lists: dict, weights: dict, c: float = 60.0, name: str | None = None):
        self.lists, self.weights, self.c = lists, weights, c
        self.name = name or "fusion(" + ",".join(f"{m}:{w}" for m, w in weights.items() if w) + ")"
