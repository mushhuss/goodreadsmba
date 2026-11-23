"""Stage 3: ID mapping and work-level metadata (data integration).

Interactions reference editions through a CSV index. We map
    interaction.book_id (csv index) -> Goodreads book_id -> work_id
and use the *work* (the literary work, across all editions) as the item.
Books without a work_id become their own work with key -book_id.
"""
from __future__ import annotations

import json

from .config import META, connect
from .ingest import GENRES

SPECIFIC_GENRES = [g for g in GENRES if g != "fiction"]


def _primary_genre_sql() -> str:
    # "fiction" is an umbrella shelf on most novels, so a raw argmax mostly says
    # "fiction". We take the most-voted specific genre and use "fiction" only
    # when no specific genre has votes.
    m = "greatest(" + ", ".join(f'"{g}"' for g in SPECIFIC_GENRES) + ")"
    whens = " ".join(f"WHEN \"{g}\" = {m} THEN '{g}'" for g in SPECIFIC_GENRES)
    return (f"CASE WHEN \"fiction\" IS NULL THEN 'unknown' "
            f"WHEN {m} = 0 THEN CASE WHEN \"fiction\" > 0 THEN 'fiction' ELSE 'unknown' END "
            f"{whens} END")


def run(cfg: dict) -> dict:
    con = connect(cfg)
    bmap, books, works, genres = (META / f"{n}.parquet" for n in ("book_id_map", "books", "works", "genres"))
    book2work = META / "book2work.parquet"
    con.execute(f"""COPY (
        SELECT m.book_id_csv, m.book_id, coalesce(b.work_id, -m.book_id) AS work_key,
               b.work_id IS NULL AS work_missing
        FROM '{bmap}' m LEFT JOIN '{books}' b USING (book_id)
    ) TO '{book2work}' (FORMAT parquet)""")

    gsum = ", ".join(f'sum(g."{g}")::INTEGER AS "{g}"' for g in GENRES)
    out = META / "works_meta.parquet"
    con.execute(f"""COPY (
        WITH ed AS (
            SELECT bw.work_key, b.*
            FROM '{book2work}' bw JOIN '{books}' b USING (book_id)
        ), agg AS (
            SELECT work_key, count(*) AS n_editions,
                   list_distinct(flatten(list(series_ids))) AS series_ids,
                   arg_max(title_without_series, coalesce(ratings_count, 0)) AS top_title,
                   arg_max(author_id, coalesce(ratings_count, 0)) AS top_author,
                   arg_max(language_code, coalesce(ratings_count, 0)) AS top_lang
            FROM ed GROUP BY 1
        ), gen AS (
            SELECT bw.work_key, {gsum}
            FROM '{book2work}' bw JOIN '{genres}' g USING (book_id) GROUP BY 1
        )
        SELECT a.work_key, a.n_editions,
               coalesce(bb.title_without_series, a.top_title) AS title,
               coalesce(bb.author_id, a.top_author) AS author_id,
               coalesce(bb.language_code, a.top_lang) AS language_code,
               w.original_publication_year AS pub_year,
               a.series_ids, len(a.series_ids) > 0 AS in_series,
               {_primary_genre_sql()} AS primary_genre,
               gen.* EXCLUDE (work_key)
        FROM agg a
        LEFT JOIN '{works}' w ON a.work_key = w.work_id
        LEFT JOIN '{books}' bb ON w.best_book_id = bb.book_id
        LEFT JOIN gen USING (work_key)
    ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
    q = lambda s: con.execute(s).fetchone()  # noqa: E731
    rep = {
        "books_mapped": q(f"SELECT count(*) FROM '{book2work}'")[0],
        "books_without_work_id": q(f"SELECT count(*) FROM '{book2work}' WHERE work_missing")[0],
        "works": q(f"SELECT count(*) FROM '{out}'")[0],
        "works_multi_edition": q(f"SELECT count(*) FROM '{out}' WHERE n_editions > 1")[0],
        "works_in_series": q(f"SELECT count(*) FROM '{out}' WHERE in_series")[0],
        "works_unknown_genre": q(f"SELECT count(*) FROM '{out}' WHERE primary_genre = 'unknown'")[0],
        "works_raw_argmax_is_fiction": q(f"""SELECT count(*) FROM '{out}' WHERE "fiction" > 0
            AND "fiction" >= greatest({', '.join(f'"{g}"' for g in SPECIFIC_GENRES)})""")[0],
    }
    (META / "metadata_report.json").write_text(json.dumps(rep, indent=2))
    return rep
