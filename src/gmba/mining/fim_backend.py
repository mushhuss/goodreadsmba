"""Frequent-itemset mining with pyfim (C implementations of Apriori, FP-Growth, Eclat).

Each mining run executes in a fresh subprocess so that wall-clock time and
peak resident memory (ru_maxrss) are measured for that algorithm alone.
Itemsets are stored as a fixed-width table (a, b, c, count) with -1 padding,
since we cap itemset length at 3 (antecedents of at most 2 books).

Apriori, FP-Growth and Eclat are exact algorithms: at the same support and
length thresholds they return the *same* itemsets. They are therefore compared
on runtime and memory only, never as different recommenders.
"""
from __future__ import annotations

import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ALGOS = ("apriori", "fpgrowth", "eclat")
MAX_LEN = 3


def abs_support(s_rel: float, n_baskets: int) -> int:
    return max(2, math.ceil(s_rel * n_baskets))


def itemsets_to_frame(itemsets) -> pd.DataFrame:
    n = len(itemsets)
    arr = np.full((n, MAX_LEN), -1, dtype=np.int32)
    cnt = np.empty(n, dtype=np.int64)
    for k, (items, c) in enumerate(itemsets):
        s = sorted(items)
        arr[k, :len(s)] = s
        cnt[k] = c
    return pd.DataFrame({"a": arr[:, 0], "b": arr[:, 1], "c": arr[:, 2], "count": cnt})


def mine_inprocess(tracts, algo: str, supp_abs: int, zmax: int):
    import fim
    fn = {"apriori": fim.apriori, "fpgrowth": fim.fpgrowth, "eclat": fim.eclat}[algo]
    return fn(tracts, target="s", supp=-supp_abs, zmin=1, zmax=zmax, report="a")


def _peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3  # bytes on macOS, KiB on Linux


def _child(npz: str, algo: str, supp_abs: int, zmax: int, out: str) -> None:
    X = sp.load_npz(npz).tocsr()
    ind, ptr = X.indices, X.indptr
    tracts = [ind[ptr[i]:ptr[i + 1]].tolist() for i in range(X.shape[0])]
    rss_before = _peak_rss_mb()
    t0 = time.perf_counter()
    itemsets = mine_inprocess(tracts, algo, supp_abs, zmax)
    secs = time.perf_counter() - t0
    df = itemsets_to_frame(itemsets)
    df.to_parquet(out, index=False)
    print(json.dumps({"seconds": secs, "peak_rss_mb": _peak_rss_mb(),
                      "rss_before_mining_mb": rss_before, "n_itemsets": len(df)}))


def run_mining(X: sp.csr_matrix, algo: str, s_rel: float, zmax: int, workdir: Path,
               timeout_s: int = 1800) -> dict:
    """Mine in a subprocess. Returns metrics and (if finished) the itemset frame."""
    workdir.mkdir(parents=True, exist_ok=True)
    npz = workdir / "baskets.npz"
    if not npz.exists():
        sp.save_npz(npz, X.tocsr())
    supp_abs = abs_support(s_rel, X.shape[0])
    out = workdir / f"itemsets_{algo}_s{s_rel}_z{zmax}.parquet"
    rec = {"algo": algo, "s_rel": s_rel, "supp_abs": supp_abs, "zmax": zmax,
           "n_baskets": X.shape[0], "n_items": X.shape[1], "nnz": int(X.nnz)}
    try:
        res = subprocess.run([sys.executable, "-m", "gmba.mining.fim_backend", str(npz), algo,
                              str(supp_abs), str(zmax), str(out)],
                             capture_output=True, text=True, timeout=timeout_s, check=True)
        rec.update(json.loads(res.stdout.strip().splitlines()[-1]))
        rec["status"] = "ok"
        rec["itemsets_path"] = str(out)
    except subprocess.TimeoutExpired:
        rec["status"] = f"timeout>{timeout_s}s"
    except subprocess.CalledProcessError as e:
        rec["status"] = "error: " + (e.stderr or "")[-300:]
    return rec


def itemset_signature(df: pd.DataFrame) -> str:
    """Order-independent fingerprint of an itemset table (for equality checks)."""
    k = df.sort_values(["a", "b", "c"]).reset_index(drop=True)
    return str(pd.util.hash_pandas_object(k[["a", "b", "c", "count"]], index=False).sum())


if __name__ == "__main__":
    _child(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
