CELLS = [
r'''md:# 1. The dataset and preprocessing

**Project:** market basket analysis on Goodreads. Each reader's books are one *basket*. We use the baskets to (A) predict how many stars a reader would give a book and (B) recommend the next 10 books to read.

**Dataset:** the **UCSD Goodreads Book Graph** (Mengting Wan and Julian McAuley, RecSys 2018). The authors collected public Goodreads shelves in late 2017: 876,145 users, 2.36 million book editions and 228.6 million user–book interactions. It is released for academic research. Goodreads stopped giving out API keys in 2020, so this is the only way to get data at this scale.

**This notebook covers:**
1. the raw files and what one row means,
2. why the data couldn't be loaded with pandas, and the workaround: **Parquet + DuckDB**,
3. the **3% user sample**, and a check that it looks like the full data.''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *

import json
import time
import pyarrow.parquet as pq
from gmba.config import load_config, connect, RAW_FILES, META

config = load_config("sample")''',

r'''md:## 1. The raw files''',

r'''raw_files = pd.DataFrame({
    "file": [path.name for path in RAW_FILES.values()],
    "size (GB)": [path.stat().st_size / 1e9 for path in RAW_FILES.values()],
}, index=list(RAW_FILES))
raw_files["what it holds"] = {
    "interactions": "one row per (user, book): read?, rating, reviewed?",
    "book_id_map": "row index used in the interactions file -> real Goodreads book ID",
    "user_id_map": "row index used in the interactions file -> real Goodreads user ID",
    "books": "one record per EDITION: title, author, series, language, pages, ...",
    "works": "groups editions of the same book into one 'work'",
    "genres": "genre votes per book (10 broad genres)",
    "series": "series records: series ID -> series title",
}
raw_files''',

r'''md:The interactions file is the big one: 4.3 GB of plain text. Its first lines:''',

r'''with open(RAW_FILES["interactions"]) as file:
    for _ in range(6):
        print(file.readline().strip())''',

r'''md:- **user_id, book_id:** row indexes, *not* real Goodreads IDs. They have to go through the two map files (notebook 2 shows what goes wrong otherwise).
- **is_read:** 1 if the user marked the book as read.
- **rating:** 1–5 stars, or **0 = not rated** (not "zero stars").
- **is_reviewed:** 1 if they wrote a review.

## 2. Why not just load it with pandas?

pandas stores each number in 8 bytes, so holding just the 5 columns of 228.6 million rows needs:''',

r'''rows = 228_648_342
columns = 5
bytes_per_number = 8
print(f"{rows * columns * bytes_per_number / 1e9:.1f} GB of RAM just to hold the table")''',

r'''md:My laptop has 16 GB of RAM, shared with everything else, and only about 2 GB of free disk when this started. Reading the CSV with pandas also needs extra temporary memory on top of the 9 GB. So I used two tools instead.

### Tool 1: DuckDB, a database that runs inside Python

DuckDB runs SQL directly on files. It reads them **in chunks** instead of loading everything into memory, and when a step needs more than the memory limit it **spills to a temporary folder on disk** instead of crashing. The project's settings (in `configs/base.yaml`):''',

r'''print("memory limit:", config["duckdb"]["memory_limit"])
print("threads:     ", config["duckdb"]["threads"])

duck = connect(config)     # a DuckDB connection with those settings (src/gmba/config.py)''',

r'''md:To show it works: count every type of row in the **full 4.3 GB file, all 228.6 million rows**, without loading it into memory.''',

r'''start = time.time()
row_types = duck.execute(f"""
    SELECT is_read, rating, count(*) AS rows
    FROM read_csv('{RAW_FILES["interactions"]}', header = true)
    GROUP BY is_read, rating
    ORDER BY is_read, rating
""").df()
print(f"scanned {row_types.rows.sum():,} rows in {time.time() - start:.0f} seconds")

row_types["share"] = row_types.rows / row_types.rows.sum()
row_types''',

r'''md:**51% of all rows are `is_read = 0, rating = 0`:** the user put the book on a shelf (usually *want to read*) and did nothing else. That's intent, not reading. Notebook 3 covers what we did with them.

### Tool 2: Parquet files

Parquet is a compressed file format that stores data **by column instead of by row**:

- **A CSV is stored row by row:** `0,948,1,5,0 ⏎ 0,947,1,5,1 ⏎ …`. To read only the `user_id` column you still have to read every character of every row.
- **Parquet stores each column together:** all user IDs, then all book IDs, and so on. A query that needs 2 of 5 columns reads only those 2.
- **Similar values sit next to each other,** so they compress very well. A column of ratings is just small numbers between 0 and 5.
- **Each column has a type:** user IDs are stored as 4-byte integers and ratings as 1-byte integers, instead of text.

Every raw file was converted **once** (in `src/gmba/ingest.py`). Here are the column types of the converted interactions file:''',

r'''sample_file = config["paths"].interim / "interactions.parquet"
schema = pq.read_schema(sample_file)
pd.DataFrame({"column": schema.names, "stored as": [str(t) for t in schema.types]})''',

r'''csv_bytes_per_row = RAW_FILES["interactions"].stat().st_size / rows
sample_rows = pq.read_metadata(sample_file).num_rows
parquet_bytes_per_row = sample_file.stat().st_size / sample_rows

print(f"CSV:     {csv_bytes_per_row:.1f} bytes per row")
print(f"Parquet: {parquet_bytes_per_row:.1f} bytes per row  ->  {csv_bytes_per_row / parquet_bytes_per_row:.0f}x smaller")''',

r'''md:## 3. The 3% sample

Even with DuckDB, the later steps (joins, cleaning, model training) write large temporary files, and there wasn't enough free disk for the full data. So I kept a **random 3% of users**, with all of their rows.

How the sample is drawn (`ingest.py`): every user gets a random number from a generator with a **fixed seed**, and users whose number is below 0.03 are kept. Re-running always gives the same users. Then DuckDB keeps only those users' rows while reading the CSV (a *semi-join*).''',

r'''ingest = json.loads((RESULTS / "ingest_validation.json").read_text())
print(f"users sampled:        {ingest['sample_users_drawn']:,} of {ingest['user_id_map_rows']:,} ({ingest['sample_users_drawn'] / ingest['user_id_map_rows']:.1%})")
print(f"interaction rows:     {ingest['interactions_rows']:,}")
print(f"sample Parquet file:  {ingest['interactions_bytes'] / 1e6:.0f} MB (the full CSV is 4,300 MB)")''',

r'''md:**Is the sample representative?** If the users were picked fairly, the sample should have the same mix of row types as the full file.''',

r'''def row_type(is_read, rating):
    """Name each kind of row."""
    if is_read == 0 and rating == 0:
        return "shelved only"
    if rating == 0:
        return "read, not rated"
    return f"read, {rating} stars"


full = row_types.assign(kind=[row_type(r, s) for r, s in zip(row_types.is_read, row_types.rating)])
sample = duck.execute(f"SELECT is_read, rating, count(*) AS rows FROM '{sample_file}' GROUP BY ALL").df()
sample = sample.assign(kind=[row_type(r, s) for r, s in zip(sample.is_read, sample.rating)])

compare = pd.DataFrame({
    "full data": full.groupby("kind").rows.sum() / full.rows.sum(),
    "3% sample": sample.groupby("kind").rows.sum() / sample.rows.sum(),
})
compare = compare.loc[["shelved only", "read, not rated"] + [f"read, {s} stars" for s in range(1, 6)]]
compare["difference"] = compare["3% sample"] - compare["full data"]
compare''',

r'''two_bar_chart(compare.index, compare["full data"], compare["3% sample"], "full data (228.6 M rows)",
              "3% sample (6.8 M rows)", "Row types: the sample matches the full data", "share of rows")''',

r'''md:Every row type is within about 1 percentage point of the full data, so the sample keeps the shape of the data. The sample has slightly fewer *shelved-only* rows (49.9% vs 51.0%), which doesn't matter because those rows are dropped from the baskets anyway (notebook 2).

## 4. The other files, after conversion

The metadata files were converted to Parquet too. They're shared by every run, so they cover all 2.36 million editions, not just the sample.''',

r'''for name in ["books", "works_meta", "series", "genres"]:
    table = pq.read_metadata(META / f"{name}.parquet")
    print(f"{name + '.parquet':22s} {table.num_rows:>10,} rows")

books = pd.read_parquet(META / "books.parquet", columns=["title", "series_ids", "language_code", "num_pages"])
books.dropna().head(3)''',

r'''md:## Summary

| Problem | What I did | Why |
|---|---|---|
| 228.6 M rows need ≈ 9 GB in pandas | **DuckDB**: SQL on files, read in chunks, 8 GB memory limit, spills to disk | the data never has to fit in memory |
| 4.3 GB CSV, everything stored as text | **Parquet**: columnar, compressed, typed (int32 / int8) | ≈ 6× smaller; queries read only the columns they need |
| Not enough disk for later steps on the full data | **3% random sample of users** (fixed seed), keeping all their rows | 26,316 users, 6.78 M rows; the row-type mix matches the full data |

By the end of preprocessing the data is small enough for scipy and scikit-learn to load into memory and train the models. Notebook 2 cleans it.''',
]
