"""Book-level features and content embeddings (Week 3 data preparation).

Book table (one row per item_idx, statistics from FIT users only):
  fit_n_rated, fit_mean (raw), fit_mean_shr (Bayesian-shrunk to the global mean), fit_std, fit_like_share,
  fit_n_read, log_pop
  integrated:  gr_avg, log_gr_count, gr_share5, gr_share12          (all of Goodreads, works file)
               log_pages, pub_year, age                            (books file)
  metadata:    in_series, n_editions-free genre vote shares g_*     (10 coarse genres, row-normalised)
Content embeddings (unit vectors, item_idx order):
  shelves      TF-IDF over user-created shelf names (counts -> log1p tf), truncated SVD
  description  TF-IDF over description words, truncated SVD
"""
from __future__ import annotations

import json
from functools import cached_property

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.preprocessing import normalize

from ..config import META
from . import bookmeta
from .data import Prep

GENRES = ["children", "comics, graphic", "fantasy, paranormal", "fiction",
          "history, historical fiction, biography", "mystery, thriller, crime", "non-fiction",
          "poetry", "romance", "young-adult"]
GCOLS = [f"g_{g.split(',')[0].replace('-', '_')}" for g in GENRES]


class Books:
    def __init__(self, prep: Prep, shrink: float = 10.0):
        self.prep = prep
        self.shrink = shrink

    @cached_property
    def integ(self) -> pd.DataFrame:
        b = bookmeta.load(self.prep.cfg)
        return self.prep.cat[["item_idx", "work_key"]].merge(b, on="work_key", how="left").sort_values("item_idx")

    @cached_property
    def table(self) -> pd.DataFrame:
        cat = self.prep.cat
        h = self.prep.fit_hist
        r = h[h.rating > 0]
        mu = float(r.rating.mean())
        g = r.groupby("item_idx").rating
        t = pd.DataFrame({"item_idx": np.arange(len(cat))})
        t["fit_n_rated"] = g.size().reindex(t.item_idx, fill_value=0).to_numpy()
        s = g.sum().reindex(t.item_idx, fill_value=0).to_numpy()
        t["fit_mean"] = np.where(t.fit_n_rated > 0, s / np.maximum(t.fit_n_rated, 1), np.nan)
        t["fit_mean_shr"] = (s + self.shrink * mu) / (t.fit_n_rated + self.shrink)
        t["fit_std"] = g.std().reindex(t.item_idx).to_numpy()
        t["fit_like_share"] = (r.rating >= 4).groupby(r.item_idx).mean().reindex(t.item_idx).to_numpy()
        t["fit_n_read"] = h.groupby("item_idx").size().reindex(t.item_idx, fill_value=0).to_numpy()
        t["log_pop"] = np.log1p(h[h.rating >= 4].groupby("item_idx").size().reindex(t.item_idx, fill_value=0).to_numpy())
        ig = self.integ
        t["gr_avg"] = ig.gr_avg.to_numpy()
        t["log_gr_count"] = np.log1p(ig.gr_ratings_count.to_numpy(dtype=float))
        t["gr_share5"] = ig.gr_share5.to_numpy()
        t["gr_share12"] = ig.gr_share12.to_numpy()
        t["log_pages"] = np.log1p(ig.num_pages.to_numpy(dtype=float))
        t["pub_year"] = ig.pub_year.to_numpy(dtype=float)
        t.loc[(t.pub_year < 1000) | (t.pub_year > 2018), "pub_year"] = np.nan
        wm = pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "in_series", *GENRES])
        wm = cat[["work_key"]].merge(wm, on="work_key", how="left")
        # C9: 0.85 % of works carry NEGATIVE genre vote counts in the raw file (net up/down votes?);
        # a negative share is meaningless, so votes are clipped at 0 before normalising.
        votes = np.clip(wm[GENRES].fillna(0).to_numpy(dtype=float), 0, None)
        shares = votes / np.maximum(votes.sum(axis=1, keepdims=True), 1)
        for c, j in zip(GCOLS, range(len(GENRES))):
            t[c] = shares[:, j]
        t["in_series"] = wm.in_series.fillna(False).astype(float).to_numpy()
        self.mu = mu
        return t

    @cached_property
    def genre_shares(self) -> np.ndarray:
        return self.table[GCOLS].to_numpy()

    @cached_property
    def author(self) -> np.ndarray:
        return self.prep.cat.author_id.fillna(-1).to_numpy(np.int64)

    @cached_property
    def series(self) -> sp.csr_matrix:
        from ..recommend.rerank import series_matrix
        return series_matrix(self.prep.cat)

    def embedding(self, kind: str = "shelves", dim: int = 64) -> np.ndarray:
        cache = self.prep.dir / f"emb_{kind}_{dim}.npy"
        if cache.exists():
            return np.load(cache)
        ig = self.integ
        if kind == "shelves":
            docs = [json.loads(s) if isinstance(s, str) else {} for s in ig.shelves]
            vocab = {}
            rows, cols, vals = [], [], []
            for i, d in enumerate(docs):
                for name, c in d.items():
                    j = vocab.setdefault(name, len(vocab))
                    rows.append(i); cols.append(j); vals.append(np.log1p(c))
            M = sp.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)))
            df = np.asarray((M > 0).sum(axis=0)).ravel()
            M = M[:, df >= 5]
            M = TfidfTransformer(sublinear_tf=False).fit_transform(M)
        else:
            text = ig.description.fillna("").str.replace(r"<[^>]+>", " ", regex=True)
            M = TfidfVectorizer(min_df=5, max_df=0.5, max_features=50000, stop_words="english",
                                sublinear_tf=True).fit_transform(text)
        E = TruncatedSVD(dim, random_state=0).fit_transform(M)
        E = normalize(E).astype(np.float32)
        np.save(cache, E)
        return E
