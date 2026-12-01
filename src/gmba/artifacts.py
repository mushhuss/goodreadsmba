"""Model bundle: everything needed to recommend without re-mining.

artifacts/<profile>/model_v1/
  rules.parquet       selected association rules (item_idx space)
  catalog.parquet     item_idx -> work, title, genre, series, popularity
  book2work.parquet   Goodreads book_id -> work_key (catalog works only)
  cooccur.npz         top-k item neighbours (hybrid component)
  config.json         selected hyper-parameters + training stats
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import META
from .recommend.baselines import PopularityRec
from .recommend.cooccur import CooccurRec
from .recommend.rerank import Hybrid, series_matrix
from .recommend.rules_rec import RulesRec


def build_bundle(lab) -> Path:
    from .experiments import _ar
    sel = lab.selected()
    c = lab.ctx(0, sel.get("variant", "pos"), sel["cap"])
    ar = _ar(lab, sel, c)
    co = CooccurRec(lab.cfg["cooccur"]["topk_neighbors"]).fit(lab.ctx(0))
    out = lab.P.artifacts / "model_v1"
    out.mkdir(parents=True, exist_ok=True)
    ar.rules.to_parquet(out / "rules.parquet", index=False)
    c.catalog.to_parquet(out / "catalog.parquet", index=False)
    b2w = pd.read_parquet(META / "book2work.parquet", columns=["book_id", "work_key"])
    b2w[b2w.work_key.isin(c.catalog.work_key)].to_parquet(out / "book2work.parquet", index=False)
    sp.save_npz(out / "cooccur.npz", co.S)
    (out / "config.json").write_text(json.dumps({**sel, "n_baskets": c.baskets.n, "profile": lab.cfg["profile"]}, indent=2))
    return out


class BookRecommender:
    """Load a bundle and recommend from (goodreads_book_id, rating) pairs."""

    def __init__(self, path: Path):
        path = Path(path)
        self.cfg = json.loads((path / "config.json").read_text())
        self.catalog = pd.read_parquet(path / "catalog.parquet")
        b2w = pd.read_parquet(path / "book2work.parquet")
        w2i = dict(zip(self.catalog.work_key, self.catalog.item_idx))
        self.book2item = {b: w2i[w] for b, w in zip(b2w.book_id, b2w.work_key)}
        ctx = SimpleNamespace(n_items=len(self.catalog), baskets=SimpleNamespace(n=self.cfg["n_baskets"]),
                              popularity=self.catalog.n_pos.to_numpy(np.float64))
        self.ar = RulesRec(pd.read_parquet(path / "rules.parquet"), beta=self.cfg["beta"], agg=self.cfg["agg"],
                           max_ante=self.cfg["max_ante"]).fit(ctx)
        co = CooccurRec()
        co.n_items, co.S = len(self.catalog), sp.load_npz(path / "cooccur.npz")
        pop = PopularityRec().fit(ctx)
        self.model = Hybrid([(self.ar, 1.0), (co, self.cfg.get("w_cooccur", 0)), (pop, self.cfg.get("w_pop", 0))])
        self.model.n_items = len(self.catalog)
        self.pop = pop
        self.Z = series_matrix(self.catalog)

    def recommend(self, history: list[tuple[int, int]], k: int = 10, min_rating: int = 4,
                  no_sequels: bool = False) -> list[dict]:
        liked = sorted({self.book2item[b] for b, r in history if r >= min_rating and b in self.book2item})
        read = sorted({self.book2item[b] for b, _ in history if b in self.book2item})
        obs = np.array(liked, dtype=np.int32)
        s = self.model.scores(obs) if len(obs) else np.zeros(len(self.catalog))
        read = np.array(read, dtype=np.int32)
        s[read] = 0
        if no_sequels and len(read):        # drop books in a series the user already reads
            s[(self.Z @ np.asarray(self.Z[read].sum(axis=0)).ravel()) > 0] = 0
        order = [int(i) for i in np.argsort(-s, kind="stable")[:k] if s[i] > 0]
        for i in self.pop.scores(obs).argsort()[::-1]:       # popularity backfill
            if len(order) >= k:
                break
            if i not in order and i not in read and not (no_sequels and len(read) and
                    (self.Z[i] @ np.asarray(self.Z[read].sum(axis=0)).ravel()).any()):
                order.append(int(i))
        titles = self.catalog.title.fillna("?").to_numpy()
        out = []
        for i in order:
            ex = self.ar.explain(obs, i)
            if len(ex):
                r = ex.iloc[0]
                a1, a2 = int(r.ante1), int(r.ante2)
                ante = titles[a1] + (f"” and “{titles[a2]}" if a2 >= 0 else "")
                why = (f"Readers who enjoyed “{ante}” also enjoyed this "
                       f"({r.confidence:.0%} of them, {r.lift:.1f}× the usual rate)")
            elif s[i] > 0:
                why = "Often read alongside books you liked (co-occurrence)"
            else:
                why = "Popular with Goodreads readers (no rule matched your history)"
            out.append({"item_idx": i, "title": titles[i], "genre": self.catalog.primary_genre.iat[i], "why": why})
        return out, len(liked), len(history)


def recommend_from_export(cfg: dict, export_csv: str, k: int = 10, no_sequels: bool = False) -> list[str]:
    """Goodreads 'Export Library' CSV -> printable recommendations."""
    df = pd.read_csv(export_csv)
    df = df[df.get("Exclusive Shelf", "read").fillna("read") == "read"] if "Exclusive Shelf" in df else df
    hist = list(zip(df["Book Id"].astype(int), df["My Rating"].fillna(0).astype(int)))
    rec = BookRecommender(cfg["paths"].artifacts / "model_v1")
    recs, n_liked, n_hist = rec.recommend(hist, k, no_sequels=no_sequels)
    lines = [f"{n_hist} read books in export, {n_liked} rated ≥4 and in the model catalog.", ""]
    for n, r in enumerate(recs, 1):
        lines.append(f"{n:2d}. {r['title']}  [{r['genre']}]\n    {r['why']}")
    return lines
