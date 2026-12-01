"""Stage 2 (Week 1): basic inspection BEFORE the test split.

Only data-quality checks that do not look at relationships with the
recommendation target: schema, value ranges, impossible combinations,
duplicates and ID-join integrity. Serious EDA happens later on train users.
"""
from __future__ import annotations

import json

from .config import META, connect


def run(cfg: dict) -> dict:
    con = connect(cfg)
    inter = cfg["paths"].interim / "interactions.parquet"
    q = lambda s: con.execute(s).fetchone()  # noqa: E731
    rep = {}
    rep["rows"], rep["users"], rep["books"] = q(
        f"SELECT count(*), count(DISTINCT user_id), count(DISTINCT book_id) FROM '{inter}'")
    rep["null_cells"] = q(f"""SELECT count(*) FILTER (WHERE user_id IS NULL OR book_id IS NULL
        OR is_read IS NULL OR rating IS NULL OR is_reviewed IS NULL) FROM '{inter}'""")[0]
    rep["rating_out_of_range"] = q(f"SELECT count(*) FROM '{inter}' WHERE rating NOT BETWEEN 0 AND 5")[0]
    rep["is_read_not_binary"] = q(f"SELECT count(*) FROM '{inter}' WHERE is_read NOT IN (0, 1)")[0]
    rep["rated_but_not_read"] = q(f"SELECT count(*) FROM '{inter}' WHERE is_read = 0 AND rating > 0")[0]
    rep["reviewed_but_not_read"] = q(f"SELECT count(*) FROM '{inter}' WHERE is_read = 0 AND is_reviewed = 1")[0]
    rep["duplicate_user_book_pairs"] = q(f"""SELECT count(*) FROM (SELECT user_id, book_id
        FROM '{inter}' GROUP BY ALL HAVING count(*) > 1)""")[0]
    rep["status_counts"] = {
        f"is_read={r}_rating={k}": n for r, k, n in con.execute(
            f"SELECT is_read, rating, count(*) FROM '{inter}' GROUP BY ALL ORDER BY 1, 2").fetchall()}
    bmap = META / "book_id_map.parquet"
    books = META / "books.parquet"
    rep["interaction_books_missing_from_map"] = q(f"""SELECT count(DISTINCT i.book_id) FROM '{inter}' i
        ANTI JOIN '{bmap}' m ON i.book_id = m.book_id_csv""")[0]
    rep["mapped_books_missing_metadata"] = q(f"""SELECT count(*) FROM '{bmap}' m
        ANTI JOIN '{books}' b ON m.book_id = b.book_id""")[0]
    rep["books_missing_work_id"] = q(f"SELECT count(*) FROM '{books}' WHERE work_id IS NULL")[0]
    rep["books_duplicate_book_id"] = q(f"""SELECT count(*) FROM (SELECT book_id FROM '{books}'
        GROUP BY 1 HAVING count(*) > 1)""")[0]
    rep["map_duplicate_csv_ids"] = q(f"""SELECT count(*) FROM (SELECT book_id_csv FROM '{bmap}'
        GROUP BY 1 HAVING count(*) > 1)""")[0]
    (cfg["paths"].reports / "inspection.json").write_text(json.dumps(rep, indent=2))
    return rep
