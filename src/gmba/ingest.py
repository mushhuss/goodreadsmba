"""Stage 1: raw CSV / JSON.gz -> typed, compressed Parquet (parsed exactly once).

Interactions are profile-specific (the sample profile keeps a fixed random
subset of users); metadata tables are shared by all profiles.
"""
from __future__ import annotations

import json

import numpy as np

from .config import META, RAW_FILES, connect, require_free_disk

EXPECTED_ROWS = {"interactions": 228_648_342, "book_id_map": 2_360_650, "user_id_map": 876_145}
GENRES = [
    "children", "comics, graphic", "fantasy, paranormal", "fiction",
    "history, historical fiction, biography", "mystery, thriller, crime",
    "non-fiction", "poetry", "romance", "young-adult",
]
PARQUET = "(FORMAT parquet, COMPRESSION zstd)"


def _sample_users(cfg: dict) -> np.ndarray | None:
    frac = cfg.get("sample_frac")
    if not frac:
        return None
    n = EXPECTED_ROWS["user_id_map"]
    rng = np.random.default_rng(cfg["seed_test"])
    return np.flatnonzero(rng.random(n) < frac).astype(np.int32)


def ingest_interactions(cfg: dict) -> dict:
    out = cfg["paths"].interim / "interactions.parquet"
    con = connect(cfg)
    src = f"""read_csv('{RAW_FILES['interactions']}', header=true,
        columns={{'user_id':'INTEGER','book_id':'INTEGER','is_read':'TINYINT',
                  'rating':'TINYINT','is_reviewed':'TINYINT'}})"""
    users = _sample_users(cfg)
    if users is None:
        require_free_disk(3)
        query = f"SELECT * FROM {src}"
    else:
        import pandas as pd
        con.register("sample_users", pd.DataFrame({"user_id": users}))
        query = f"SELECT i.* FROM {src} i SEMI JOIN sample_users s USING (user_id)"
    con.execute(f"COPY ({query}) TO '{out}' {PARQUET}")
    n = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
    rep = {"interactions_rows": n, "interactions_bytes": out.stat().st_size}
    if users is None:
        rep["interactions_rows_match_documented"] = n == EXPECTED_ROWS["interactions"]
    else:
        rep["sample_users_drawn"] = int(len(users))
    return rep


def ingest_metadata(cfg: dict) -> dict:
    con = connect(cfg)
    rep = {}
    for name, cols in (("book_id_map", "book_id_csv INTEGER, book_id INTEGER"),
                       ("user_id_map", "user_id_csv INTEGER, user_id VARCHAR")):
        out = META / f"{name}.parquet"
        colmap = ", ".join(f"'{c.split()[0]}':'{c.split()[1]}'" for c in cols.split(", "))
        con.execute(f"COPY (SELECT * FROM read_csv('{RAW_FILES[name]}', header=true, "
                    f"columns={{{colmap}}})) TO '{out}' {PARQUET}")
        n = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
        rep[f"{name}_rows"] = n
        rep[f"{name}_rows_match_documented"] = n == EXPECTED_ROWS[name]

    # Books: project only the fields we use (skip descriptions, shelves, ...).
    books = META / "books.parquet"
    con.execute(f"""COPY (
        SELECT TRY_CAST(book_id AS INTEGER) AS book_id,
               TRY_CAST(NULLIF(work_id, '') AS INTEGER) AS work_id,
               title, title_without_series,
               TRY_CAST(authors[1].author_id AS INTEGER) AS author_id,
               list_transform(series, lambda s: TRY_CAST(s AS INTEGER)) AS series_ids,
               NULLIF(language_code, '') AS language_code,
               TRY_CAST(NULLIF(ratings_count, '') AS INTEGER) AS ratings_count,
               TRY_CAST(NULLIF(publication_year, '') AS INTEGER) AS publication_year,
               TRY_CAST(NULLIF(num_pages, '') AS INTEGER) AS num_pages,
               is_ebook = 'true' AS is_ebook
        FROM read_json('{RAW_FILES['books']}', format='newline_delimited',
             columns={{'book_id':'VARCHAR','work_id':'VARCHAR','title':'VARCHAR',
                       'title_without_series':'VARCHAR',
                       'authors':'STRUCT(author_id VARCHAR, role VARCHAR)[]',
                       'series':'VARCHAR[]','language_code':'VARCHAR',
                       'ratings_count':'VARCHAR','publication_year':'VARCHAR',
                       'num_pages':'VARCHAR','is_ebook':'VARCHAR'}})
    ) TO '{books}' {PARQUET}""")
    rep["books_rows"] = con.execute(f"SELECT count(*) FROM '{books}'").fetchone()[0]

    works = META / "works.parquet"
    con.execute(f"""COPY (
        SELECT TRY_CAST(work_id AS INTEGER) AS work_id,
               TRY_CAST(NULLIF(best_book_id, '') AS INTEGER) AS best_book_id,
               NULLIF(original_title, '') AS original_title,
               TRY_CAST(NULLIF(original_publication_year, '') AS INTEGER) AS original_publication_year,
               TRY_CAST(NULLIF(books_count, '') AS INTEGER) AS books_count,
               TRY_CAST(NULLIF(ratings_count, '') AS INTEGER) AS work_ratings_count
        FROM read_json('{RAW_FILES['works']}', format='newline_delimited',
             columns={{'work_id':'VARCHAR','best_book_id':'VARCHAR','original_title':'VARCHAR',
                       'original_publication_year':'VARCHAR','books_count':'VARCHAR',
                       'ratings_count':'VARCHAR'}})
    ) TO '{works}' {PARQUET}""")
    rep["works_rows"] = con.execute(f"SELECT count(*) FROM '{works}'").fetchone()[0]

    genres = META / "genres.parquet"
    gcols = ", ".join(f"coalesce(genres['{g}'], 0)::INTEGER AS \"{g}\"" for g in GENRES)
    con.execute(f"""COPY (
        SELECT TRY_CAST(book_id AS INTEGER) AS book_id, {gcols}
        FROM read_json('{RAW_FILES['genres']}', format='newline_delimited',
             columns={{'book_id':'VARCHAR','genres':'MAP(VARCHAR, INTEGER)'}})
    ) TO '{genres}' {PARQUET}""")
    rep["genres_rows"] = con.execute(f"SELECT count(*) FROM '{genres}'").fetchone()[0]

    series = META / "series.parquet"
    con.execute(f"""COPY (
        SELECT TRY_CAST(series_id AS INTEGER) AS series_id, title AS series_title,
               numbered = 'true' AS numbered,
               TRY_CAST(NULLIF(series_works_count, '') AS INTEGER) AS series_works_count
        FROM read_json('{RAW_FILES['series']}', format='newline_delimited',
             columns={{'series_id':'VARCHAR','title':'VARCHAR','numbered':'VARCHAR',
                       'series_works_count':'VARCHAR'}})
    ) TO '{series}' {PARQUET}""")
    rep["series_rows"] = con.execute(f"SELECT count(*) FROM '{series}'").fetchone()[0]
    return rep


def run(cfg: dict) -> dict:
    meta_rep = META / "ingest_metadata.json"
    if not meta_rep.exists():
        meta_rep.write_text(json.dumps(ingest_metadata(cfg), indent=2))
    rep = json.loads(meta_rep.read_text())
    rep.update(ingest_interactions(cfg))
    (cfg["paths"].reports / "ingest_validation.json").write_text(json.dumps(rep, indent=2))
    return rep
