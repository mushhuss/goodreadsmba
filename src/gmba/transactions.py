"""Stage 7: training transactions (one basket per train user) as a sparse matrix.

Basket variants (the evaluation target is always the B-pos hidden set):
  pos   is_read and rating >= 4             (primary)
  read  is_read (any rating, incl. unrated)
  five  rating == 5
  rel   rating >= 4 and rating >= the user's own mean rating (scale normalisation)

Only catalog items are kept. Single-item baskets are kept on purpose: they
contribute to antecedent support, so dropping them would inflate confidence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .catalog import load_catalog
from .config import connect
from .split import roles

VARIANTS = {
    "pos": "uw.is_read = 1 AND uw.rating >= {r}",
    "read": "uw.is_read = 1",
    "five": "uw.rating = 5",
    "rel": "uw.is_read = 1 AND uw.rating >= {r} AND uw.rating >= um.mean_rating",
}


@dataclass
class Baskets:
    X: sp.csr_matrix          # users x items, binary
    user_ids: np.ndarray
    variant: str
    cap: int | None

    @property
    def n(self) -> int:
        return self.X.shape[0]

    def to_lists(self) -> list[list[int]]:
        ind, ptr = self.X.indices, self.X.indptr
        return [ind[ptr[i]:ptr[i + 1]].tolist() for i in range(self.X.shape[0])]


def _query(cfg: dict, seed: int, variant: str, users: str) -> tuple[np.ndarray, np.ndarray]:
    con = connect(cfg)
    p = cfg["paths"].processed
    cat = load_catalog(cfg, seed)
    con.register("cat", cat[["work_key", "item_idx"]])
    con.register("roles", roles(cfg, seed))
    cond = VARIANTS[variant].format(r=cfg["positive"]["min_rating"])
    res = con.execute(f"""
        WITH um AS (SELECT user_id, avg(rating) AS mean_rating FROM '{p / "user_work.parquet"}'
                    WHERE rating > 0 GROUP BY 1)
        SELECT uw.user_id, c.item_idx
        FROM '{p / "user_work.parquet"}' uw
        JOIN roles r USING (user_id) JOIN cat c USING (work_key)
        LEFT JOIN um USING (user_id)
        WHERE r.role IN ({users}) AND {cond}
    """).fetchnumpy()
    return res["user_id"].astype(np.int64), res["item_idx"].astype(np.int32)


def build_baskets(cfg: dict, seed: int, variant: str = "pos", cap: bool = False,
                  users: str = "'train'") -> Baskets:
    u, i = _query(cfg, seed, variant, users)
    n_items = len(load_catalog(cfg, seed))
    user_ids, row = np.unique(u, return_inverse=True)
    X = sp.csr_matrix((np.ones(len(i), dtype=np.float32), (row, i)), shape=(len(user_ids), n_items))
    X.sum_duplicates()
    X.data[:] = 1.0
    cap_n = None
    if cap:
        sizes = np.diff(X.indptr)
        cap_n = int(np.quantile(sizes, cfg["baskets"]["cap_quantile"]))
        X = cap_baskets(X, cap_n, seed)
    return Baskets(X=X, user_ids=user_ids, variant=variant, cap=cap_n)


def cap_baskets(X: sp.csr_matrix, cap_n: int, seed: int) -> sp.csr_matrix:
    """Uniformly subsample baskets larger than cap_n items down to cap_n (user is kept)."""
    rng = np.random.default_rng(4000 + seed)
    X = X.tocsr(copy=True)
    sizes = np.diff(X.indptr)
    keep = np.ones(X.nnz, dtype=bool)
    for r in np.flatnonzero(sizes > cap_n):
        a, b = X.indptr[r], X.indptr[r + 1]
        drop = rng.choice(b - a, size=(b - a) - cap_n, replace=False)
        keep[a + drop] = False
    rows = np.repeat(np.arange(X.shape[0]), sizes)[keep]
    return sp.csr_matrix((X.data[keep], (rows, X.indices[keep])), shape=X.shape)
