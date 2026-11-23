"""Exact pair co-occurrence counts via sparse matrix products (XᵀX).

Used two ways:
  * verification: pair supports from FIM must equal XᵀX entries;
  * the item-item co-occurrence baseline (no support threshold), kept as the
    top-k neighbours per item by confidence P(j | i) to bound memory.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def pair_counts(X: sp.csr_matrix, items: np.ndarray | None = None) -> sp.csr_matrix:
    Xc = X.tocsc()
    if items is not None:
        Xc = Xc[:, items]
    C = (Xc.T @ Xc).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    return C


def topk_neighbors(X: sp.csr_matrix, k: int = 200, block: int = 2000) -> sp.csr_matrix:
    """Item x item matrix holding conf(i -> j) = n_ij / n_i for the k best j of each i."""
    Xc = X.tocsc().astype(np.float32)
    n_items = X.shape[1]
    cnt = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
    XT = Xc.T.tocsr()
    block = max(128, min(block, int(1e8 // max(n_items, 1))))  # keep dense blocks <~400 MB
    rows, cols, vals = [], [], []
    for start in range(0, n_items, block):
        stop = min(start + block, n_items)
        C = (XT[start:stop] @ Xc).toarray()            # block x n_items co-occurrence counts
        C[np.arange(stop - start), np.arange(start, stop)] = 0
        denom = np.maximum(cnt[start:stop], 1)[:, None]
        conf = C / denom
        kk = min(k, n_items - 1)
        idx = np.argpartition(-conf, kk, axis=1)[:, :kk]
        v = np.take_along_axis(conf, idx, axis=1)
        r = np.repeat(np.arange(start, stop), kk)
        keep = v.ravel() > 0
        rows.append(r[keep]); cols.append(idx.ravel()[keep]); vals.append(v.ravel()[keep])
    rows, cols, vals = (np.concatenate(x) for x in (rows, cols, vals))
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_items, n_items))
