"""Stage 4: cleaning -> one row per (user, work).

* Edition collapse: all editions of a work become one item.
* Dedup: multiple editions per user are merged (read = any, rating = max non-zero).
* rating = 0 means "not rated" (NOT a negative signal) and is kept as 0.
* A positive rating implies the book was read, even if is_read = 0.
* Shelved-only rows (not read, not rated) are dropped: they express intent,
  not consumption, and are never used as negatives.
"""
from __future__ import annotations

import json

from .config import META, connect


def run(cfg: dict) -> dict:
    con = connect(cfg)
    inter = cfg["paths"].interim / "interactions.parquet"
    b2w = META / "book2work.parquet"
    out = cfg["paths"].processed / "user_work.parquet"
    con.execute(f"""COPY (
        SELECT i.user_id, bw.work_key,
               max(CASE WHEN i.is_read = 1 OR i.rating > 0 THEN 1 ELSE 0 END)::TINYINT AS is_read,
               max(i.rating)::TINYINT AS rating,
               max(i.is_reviewed)::TINYINT AS is_reviewed,
               count(*)::SMALLINT AS n_rows,
               (count(DISTINCT NULLIF(i.rating, 0)) > 1) AS rating_conflict
        FROM '{inter}' i JOIN '{b2w}' bw ON i.book_id = bw.book_id_csv
        GROUP BY 1, 2
        HAVING max(i.is_read) = 1 OR max(i.rating) > 0
    ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
    q = lambda s: con.execute(s).fetchone()  # noqa: E731
    rep = {}
    rep["raw_rows"] = q(f"SELECT count(*) FROM '{inter}'")[0]
    rep["user_work_pairs_all"] = q(f"""SELECT count(*) FROM (SELECT DISTINCT i.user_id, bw.work_key
        FROM '{inter}' i JOIN '{b2w}' bw ON i.book_id = bw.book_id_csv)""")[0]
    rep["user_work_rows_read_or_rated"] = q(f"SELECT count(*) FROM '{out}'")[0]
    rep["shelved_only_pairs_dropped"] = rep["user_work_pairs_all"] - rep["user_work_rows_read_or_rated"]
    rep["pairs_merged_from_multiple_editions"] = q(f"SELECT count(*) FROM '{out}' WHERE n_rows > 1")[0]
    rep["rating_conflicts"] = q(f"SELECT count(*) FROM '{out}' WHERE rating_conflict")[0]
    rep["read_unrated"] = q(f"SELECT count(*) FROM '{out}' WHERE rating = 0")[0]
    rep["positives_rating_ge_4"] = q(f"SELECT count(*) FROM '{out}' WHERE rating >= {cfg['positive']['min_rating']}")[0]
    rep["users"] = q(f"SELECT count(DISTINCT user_id) FROM '{out}'")[0]
    rep["works"] = q(f"SELECT count(DISTINCT work_key) FROM '{out}'")[0]
    (cfg["paths"].reports / "preprocess.json").write_text(json.dumps(rep, indent=2))
    return rep
