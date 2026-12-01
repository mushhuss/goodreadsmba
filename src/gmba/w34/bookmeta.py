"""Data integration: fields the Week-1 ingest left out because they were awkward to use.

From goodreads_book_works.json.gz (per work, all of Goodreads, not just our users):
  gr_ratings_count, gr_avg, gr_share5, gr_share12   (from ratings_sum and rating_dist)
From goodreads_books.json.gz (the work's best edition only):
  shelves      user-created shelf names with counts ("dystopian", "vampires", "to-read", ...)
  description  publisher blurb
  num_pages, publication_year

Only works that are in some seed's catalog are kept (~40 k), so the output is small.
Both raw files are streamed once; a cheap regex on book_id skips the 98 % of lines we don't need.
"""
from __future__ import annotations

import gzip
import json
import re

import numpy as np
import pandas as pd

from ..config import META

_BOOK_ID = re.compile(r'"book_id": "(\d+)"')
_WORK_ID = re.compile(r'"work_id": "(\d+)"')
# Shelves that describe the reader's status or format, not the book's content.
STATUS_SHELVES = {
    "to-read", "currently-reading", "read", "favorites", "favourites", "owned", "books-i-own", "own",
    "to-buy", "wish-list", "wishlist", "kindle", "ebook", "ebooks", "e-book", "audiobook", "audiobooks",
    "audio", "library", "default", "my-books", "my-library", "owned-books", "did-not-finish", "dnf",
    "abandoned", "re-read", "reread", "tbr", "to-read-fiction", "maybe", "on-hold", "i-own", "series",
    "books", "fiction", "novels", "novel", "my-bookshelf", "bookshelf", "borrowed", "paperback",
    "hardcover", "physical-books", "to-re-read", "nook", "unread", "shelfari-favorites", "home-library",
}


def catalog_works(cfg: dict) -> pd.DataFrame:
    keys = set()
    for s in cfg["seeds"]:
        keys |= set(pd.read_parquet(cfg["paths"].processed / f"catalog_s{s}.parquet", columns=["work_key"]).work_key)
    works = pd.read_parquet(META / "works.parquet", columns=["work_id", "best_book_id"])
    df = pd.DataFrame({"work_key": sorted(keys)})
    df = df.merge(works.rename(columns={"work_id": "work_key"}), on="work_key", how="left")
    # work_key < 0 means "book without a work": the book itself is the best edition
    df.loc[df.work_key < 0, "best_book_id"] = -df.loc[df.work_key < 0, "work_key"]
    return df


def _norm_shelf(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def build(cfg: dict) -> dict:
    out_w = META / "works_gr_ratings.parquet"
    out_b = META / "book_text.parquet"
    cw = catalog_works(cfg)
    want_w = set(cw.work_key[cw.work_key > 0].astype(int))
    want_b = set(cw.best_book_id.dropna().astype(int))
    rows = []
    with gzip.open(META.parents[1] / "raw" / "goodreads_book_works.json.gz", "rt") as f:
        for line in f:
            m = _WORK_ID.search(line)
            if not m or int(m.group(1)) not in want_w:
                continue
            d = json.loads(line)
            dist = dict(p.split(":") for p in d.get("rating_dist", "").split("|") if ":" in p)
            tot = int(dist.get("total", 0) or 0)
            rc, rs = int(d.get("ratings_count") or 0), int(d.get("ratings_sum") or 0)
            rows.append({"work_key": int(d["work_id"]), "gr_ratings_count": rc,
                         "gr_avg": rs / rc if rc else np.nan,
                         "gr_share5": int(dist.get("5", 0)) / tot if tot else np.nan,
                         "gr_share12": (int(dist.get("1", 0)) + int(dist.get("2", 0))) / tot if tot else np.nan})
    pd.DataFrame(rows).to_parquet(out_w, index=False)
    brows = []
    with gzip.open(META.parents[1] / "raw" / "goodreads_books.json.gz", "rt") as f:
        for line in f:
            m = _BOOK_ID.search(line)
            if not m or int(m.group(1)) not in want_b:
                continue
            d = json.loads(line)
            shelves = {}
            for s in d.get("popular_shelves") or []:
                n = _norm_shelf(s.get("name", ""))
                if n and n not in STATUS_SHELVES:
                    shelves[n] = shelves.get(n, 0) + int(s.get("count") or 0)
            brows.append({"best_book_id": int(d["book_id"]),
                          "shelves": json.dumps(shelves),
                          "description": d.get("description") or "",
                          "gr_avg_book": float(d["average_rating"]) if d.get("average_rating") else np.nan,
                          "num_pages": int(d["num_pages"]) if (d.get("num_pages") or "").isdigit() else np.nan,
                          "pub_year": int(d["publication_year"]) if (d.get("publication_year") or "").isdigit() else np.nan})
    b = pd.DataFrame(brows)
    cw.merge(b, on="best_book_id", how="left").to_parquet(out_b, index=False)
    rep = {"catalog_works": len(cw), "works_with_gr_ratings": len(rows), "books_with_text": len(b),
           "with_description": int((b.description.str.len() > 0).sum()),
           "with_content_shelves": int((b.shelves != "{}").sum())}
    (cfg["paths"].reports / "w3_integration.json").write_text(json.dumps(rep, indent=2))
    return rep


def load(cfg: dict) -> pd.DataFrame:
    """work_key-level integrated metadata (one row per catalog work of any seed)."""
    b = pd.read_parquet(META / "book_text.parquet")
    w = pd.read_parquet(META / "works_gr_ratings.parquet")
    return b.merge(w, on="work_key", how="left")
