"""Generate the three data-walkthrough notebooks (run from the repo root):

    python notebooks/_build_data_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/1*_data_*.ipynb

10_data_raw          the seven raw files exactly as downloaded (full 228 M rows, nothing changed)
11_data_combined     the files joined together (IDs mapped, editions -> works, metadata attached),
                     but before any cleaning or transformation
12_data_transformed  the data after cleaning and every transformation the models use

Each section is: question -> code and chart -> what we found -> the decision it supports.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = '''import sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import duckdb
from gmba import viz                      # shared report style (colours, fonts)
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams["figure.dpi"] = 100
import gmba.config as _gc
def _connect(cfg):                        # gmba.config.connect, minus the progress-bar setting (needs ipywidgets in Jupyter)
    c = duckdb.connect()
    c.execute(f"SET memory_limit='{cfg['duckdb']['memory_limit']}'"); c.execute(f"SET threads={cfg['duckdb']['threads']}")
    c.execute(f"SET temp_directory='{_gc.ROOT / 'data' / 'duckdb_tmp'}'")
    return c
_gc.connect = _connect                    # patched before any gmba module that imports it
from gmba.config import load_config, META, RAW_FILES

cfg = load_config("sample")
P = cfg["paths"].processed                # data/processed/sample
RES = ROOT / "docs" / "results" / "sample"
pd.set_option("display.float_format", "{:,.4f}".format)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 80)
C = viz.SERIES
con = duckdb.connect()                    # plain connection (gmba.connect hides a progress bar that needs ipywidgets)
con.execute("SET threads=6"); con.execute("SET memory_limit='8GB'")
q = lambda s: con.sql(s).df()
M = lambda x: f"{x/1e6:,.2f} M"'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "gmba", "display_name": "Python (gmba)", "language": "python"}
    n.metadata["language_info"] = {"name": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
               for c in cells]
    return n


# =============================================================================================
RAW = [
'''md:# Data 1 of 3: the raw data, exactly as downloaded

This notebook looks at the **seven raw files** from the UCSD Goodreads Book Graph **before we changed anything**. Every number below is read straight from `data/raw/` with DuckDB, over the **full** files (all 228 M interactions, all 2.36 M books), not the 3 % sample.

Its job is to show *what was wrong or awkward in the raw data*, because each problem found here is the reason for a step in the next two notebooks:

| Notebook | What it shows |
|---|---|
| **1. Raw (this one)** | the files as downloaded |
| [2. Combined](11_data_combined.ipynb) | the files joined together (IDs mapped, editions grouped into works, metadata attached), **before** cleaning |
| [3. Transformed](12_data_transformed.ipynb) | the data after cleaning and every transformation the models use |

Runtime: about 3 minutes (four full scans of the 4 GB CSV and the 2 GB books file).''',
SETUP,
'''md:## 0. The files

| File | One row is… | Used for |
|---|---|---|
| `goodreads_interactions.csv` | a (user, book) pair: read? rating? reviewed? | the baskets and ratings |
| `book_id_map.csv` | interaction book index → Goodreads book ID | joining interactions to metadata |
| `user_id_map.csv` | interaction user index → hashed user ID | (not needed; kept for completeness) |
| `goodreads_books.json.gz` | one **edition** of a book | titles, authors, series, language, shelves, descriptions |
| `goodreads_book_works.json.gz` | one **work** (all editions of a book) | Goodreads-wide ratings, original year |
| `goodreads_book_genres_initial.json.gz` | genre votes for one edition | genre |
| `goodreads_book_series.json.gz` | one series record | series titles |''',
'''sizes = pd.DataFrame([(k, p.name, p.stat().st_size / 1e9) for k, p in RAW_FILES.items()],
                     columns=["key", "file", "GB"]).set_index("key")
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.barh(sizes.file[::-1], sizes.GB[::-1], color=C[0], height=0.55)
for i, v in enumerate(sizes.GB[::-1]):
    ax.text(v + 0.03, i, f"{v:.2f} GB", va="center", fontsize=9)
ax.set(title="Raw files on disk", xlabel="GB")
plt.show()''',
'''md:**Why it matters:** 6 GB of mostly text. Parsing the JSON every time would take minutes per run, so the first pipeline step (`ingest.py`) parses each file **once** into typed, compressed Parquet. That conversion changes the *format*, not the content.

## 1. The interactions file (228 M rows)

What a raw row looks like:''',
'''with open(RAW_FILES["interactions"]) as f:
    print("".join(next(f) for _ in range(8)))''',
'''IN = f"read_csv('{RAW_FILES['interactions']}', header=true, columns={{'user_id':'INTEGER','book_id':'INTEGER','is_read':'TINYINT','rating':'TINYINT','is_reviewed':'TINYINT'}})"
status = q(f"SELECT is_read, rating, is_reviewed, count(*) AS n FROM {IN} GROUP BY ALL ORDER BY ALL")
total = status.n.sum()
print(f"rows: {total:,}  (documented: 228,648,342)  match: {total == 228_648_342}")
status.assign(share=status.n / total)''',
'''md:### 1a. Validity: are the values even possible?''',
'''checks = pd.Series({
    "rows": total,
    "rating outside 0–5": int(status.loc[~status.rating.between(0, 5), "n"].sum()),
    "is_read not 0/1": int(status.loc[~status.is_read.isin([0, 1]), "n"].sum()),
    "rated (>0) but is_read = 0": int(status.loc[(status.is_read == 0) & (status.rating > 0), "n"].sum()),
    "reviewed but is_read = 0": int(status.loc[(status.is_read == 0) & (status.is_reviewed == 1), "n"].sum()),
})
checks.to_frame("count")''',
'''md:**Found:** no impossible values. The only oddity is ≈ 284 k rows that are *reviewed but not read* (people review books they abandoned or haven't finished). That is rare (0.12 %) and harmless, so nothing is changed for it.

### 1b. What does a row actually *mean*?

The three flags combine into a handful of states. This is the most important chart in the raw data:''',
'''st = status.groupby(["is_read", "rating"]).n.sum()
lab = {(0, 0): "shelved only\\n(want to read)", (1, 0): "read,\\nunrated"}
lab.update({(1, r): f"read,\\n{r}★" for r in range(1, 6)})
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.bar([lab[k] for k in st.index], st / st.sum() * 100, width=0.6,
       color=[C[1], C[3]] + [C[0]] * 5)
for i, v in enumerate(st / st.sum() * 100):
    ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
ax.set(title="What one raw row means (all 228 M rows)", ylabel="% of rows")
plt.show()''',
'''md:**Found:**
- **≈ 51 % of rows are "shelved only"**: `is_read = 0, rating = 0`. The user added the book to a list (usually *want to read*) and did nothing else. This is **intent, not consumption**.
- **≈ 3 % are read but unrated.** Goodreads stores "no rating" as `rating = 0`, which looks like a score of zero but is actually *missing*.
- Of rated books, 4★ and 5★ dominate. 1★ and 2★ together are under 5 % of rows.

**Supports these decisions (notebook 3):** **C5** drop shelved-only rows from "what you read" (but keep them separately as the want-to-read target in Weeks 3–4), **C4** treat `rating = 0` as missing, never as a dislike, and **liked = rating ≥ 4**.

### 1c. How many interactions per user and per book?''',
'''per_user = q(f"SELECT user_id, count(*) AS n, count(*) FILTER (WHERE is_read = 1) AS n_read FROM {IN} GROUP BY 1")
per_book = q(f"SELECT book_id, count(*) AS n FROM {IN} GROUP BY 1")
print(f"distinct users: {len(per_user):,}   distinct book indexes: {len(per_book):,}")
pd.DataFrame({"rows per user": per_user.n.describe(percentiles=[.5, .9, .99]),
              "read per user": per_user.n_read.describe(percentiles=[.5, .9, .99]),
              "rows per book": per_book.n.describe(percentiles=[.5, .9, .99])}).round(1)''',
'''fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, s, name, col in ((axes[0], per_user.n, "rows per user", C[0]), (axes[1], per_book.n, "rows per book", C[1])):
    x = np.sort(s.to_numpy())
    ax.loglog(x[::-1], np.arange(1, len(x) + 1) / len(x), color=col)
    ax.set(title=f"{name} (log–log CCDF)", xlabel=name, ylabel="share with ≥ x")
plt.tight_layout(); plt.show()''',
'''md:**Found:** both are **heavy-tailed** (a straight-ish line on log–log axes). A few users have tens of thousands of rows while the median user has about a hundred; a few books have hundreds of thousands of rows while most books have a handful.

**Supports:** (a) the **P99 basket cap** for mining (a user with *n* books adds *n(n−1)/2* pairs, so a handful of heavy users would dominate the rules); (b) a **minimum-popularity catalog** (most books are far too rare to ever form a rule); (c) a **user-level** train/test split, since users differ so much in size.

### 1d. Users that show up with no read books at all''',
'''no_read = (per_user.n_read == 0).mean()
fig, ax = plt.subplots(figsize=(6, 3.2))
share_shelved = 1 - per_user.n_read / per_user.n
ax.hist(share_shelved, bins=40, color=C[0])
ax.set(title="Per user: share of their rows that are shelved-only", xlabel="share of user's rows that are 'want to read'", ylabel="users")
plt.show()
print(f"users with zero read books: {no_read:.2%}")''',
'''md:**Found:** users vary from pure readers (0 % shelved) to pure list-makers (100 % shelved). A few percent of users have **nothing but** want-to-read rows, so they have no taste signal and will drop out once shelved-only rows are removed. That is expected, not a bug.

### 1e. The `book_id` column is **not** a Goodreads book ID

The interactions file numbers books 0, 1, 2, … (a CSV row index). The metadata files use real Goodreads IDs. They overlap numerically, so a naive join *works silently and attaches the wrong book*. Here is the first user's top-rated books, joined both ways:''',
'''BOOKS = f"read_json('{RAW_FILES['books']}', format='newline_delimited', columns={{'book_id':'VARCHAR','work_id':'VARCHAR','title':'VARCHAR','title_without_series':'VARCHAR','authors':'STRUCT(author_id VARCHAR, role VARCHAR)[]','series':'VARCHAR[]','language_code':'VARCHAR','ratings_count':'VARCHAR','publication_year':'VARCHAR','num_pages':'VARCHAR','is_ebook':'VARCHAR','average_rating':'VARCHAR','format':'VARCHAR','description':'VARCHAR','popular_shelves':'STRUCT(count VARCHAR, name VARCHAR)[]'}})"
con.execute(f"""CREATE TEMP TABLE books_raw AS SELECT book_id, work_id, title, title_without_series,
    authors, series, language_code, ratings_count, publication_year, num_pages, is_ebook, average_rating,
    format, length(description) AS desc_len, popular_shelves FROM {BOOKS}""")
con.execute(f"CREATE TEMP TABLE bmap AS SELECT * FROM read_csv('{RAW_FILES['book_id_map']}', header=true)")
q(f"""SELECT i.book_id AS raw_book_id, i.rating,
       wrong.title AS "naive join (WRONG)", right_.title AS "via book_id_map (correct)"
FROM (SELECT * FROM {IN} WHERE user_id = 0 AND rating = 5 LIMIT 8) i
LEFT JOIN books_raw wrong ON wrong.book_id = i.book_id::VARCHAR
JOIN bmap m ON m.book_id_csv = i.book_id
LEFT JOIN books_raw right_ ON right_.book_id = m.book_id::VARCHAR""")''',
'''md:**Found:** the naive join returns either unrelated real titles (love-language guides instead of Harry Potter) or nothing at all. No error is raised, so this mistake would be invisible and would make every rule and recommendation meaningless.

**Supports:** **C1**, always map `interaction book index → book_id_map → Goodreads book_id → work_id`.

## 2. The two ID maps''',
'''umap = q(f"SELECT * FROM read_csv('{RAW_FILES['user_id_map']}', header=true)")
bm = q("SELECT * FROM bmap")
display(bm.head(3), umap.head(3))
pd.Series({"book_id_map rows": len(bm), "duplicate csv indexes": bm.book_id_csv.duplicated().sum(),
           "duplicate Goodreads IDs": bm.book_id.duplicated().sum(),
           "user_id_map rows": len(umap), "interaction book indexes missing from map":
           int((~per_book.book_id.isin(bm.book_id_csv)).sum())}).to_frame("count")''',
'''md:**Found:** both maps are clean one-to-one tables, and every book index used in the interactions is in the map. The user IDs are anonymous hashes, so nothing personal can be recovered and we never need the user map.

## 3. Books file: one row per **edition** (2.36 M rows)

A raw record (shortened). Note that **every value is a string**, and missing values are empty strings `""`, not nulls:''',
'''import gzip
with gzip.open(RAW_FILES["books"], "rt") as f:
    rec = json.loads(next(f))
rec["popular_shelves"] = rec["popular_shelves"][:4] + ["…"]
rec["description"] = rec["description"][:80]
{k: rec[k] for k in ["book_id", "work_id", "title", "authors", "series", "language_code", "num_pages",
                     "publication_year", "ratings_count", "average_rating", "is_ebook", "format", "popular_shelves"]}''',
'''md:### 3a. How complete is each field?''',
'''fields = ["work_id", "title", "language_code", "num_pages", "publication_year", "ratings_count",
          "average_rating", "format", "is_ebook"]
comp = q("SELECT count(*) AS n, " + ", ".join(
    f"avg(CASE WHEN {f} IS NULL OR {f} = '' THEN 1 ELSE 0 END) AS \\"{f}\\"" for f in fields)
    + ", avg(CASE WHEN len(series) = 0 THEN 1 ELSE 0 END) AS series, avg(CASE WHEN desc_len IS NULL OR desc_len = 0 THEN 1 ELSE 0 END) AS description FROM books_raw")
n_books = int(comp.n[0]); comp = comp.drop(columns="n").T[0].sort_values()
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(comp.index, comp * 100, color=[C[7] if v > .3 else C[0] for v in comp], height=0.6)
for i, v in enumerate(comp * 100):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
ax.set(title=f"Share of the {n_books:,} edition records with the field EMPTY", xlabel="% empty")
plt.show()''',
'''md:**Found:**
- `work_id` is empty for only **524** editions, so almost every edition belongs to a work. (**C7:** those 524 become their own work instead of being dropped.)
- **Language is missing for ≈ 45 %** of editions, and series is empty for most. Neither can be a hard filter.
- Page counts and years are often missing; descriptions are present for most books.

**Supports:** parse with `TRY_CAST(NULLIF(x, ''))` so empty strings become real nulls instead of crashes or fake zeros, and use metadata only as *optional* features (Weeks 3–4), never as a requirement for a book to be recommendable.

### 3b. Many editions of the same book''',
'''eds = q("SELECT work_id, count(*) AS editions FROM books_raw WHERE work_id <> '' GROUP BY 1")
x = eds.editions.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.loglog(x.index, x.values, "o", ms=3, color=C[0])
ax.set(title="Editions per work (raw books file)", xlabel="editions of the same work", ylabel="number of works")
plt.show()
top = q(f"""SELECT work_id, count(*) AS editions, arg_max(title, TRY_CAST(ratings_count AS INT)) AS example_title
          FROM books_raw WHERE work_id <> '' GROUP BY 1 ORDER BY 2 DESC LIMIT 5""")
print(f"{len(eds):,} works for {n_books:,} editions; {(eds.editions > 1).mean():.1%} of works have 2+ editions")
top''',
'''md:**Found:** the 2.36 M edition records describe ≈ 1.5 M works. Popular books have hundreds of editions (hardcover, paperback, Kindle, audio, every translation). In the raw data each of those is a separate "book".

**Supports:** **C2**, the item is the **work**, not the edition. Otherwise a book's popularity is split across hundreds of IDs, and the rules would discover "*Harry Potter 1 (paperback) → Harry Potter 1 (Kindle)*".

### 3c. Values that need cleaning before they can be features''',
'''nums = q("""SELECT TRY_CAST(NULLIF(publication_year,'') AS INT) AS year,
                  TRY_CAST(NULLIF(num_pages,'') AS INT) AS pages,
                  TRY_CAST(NULLIF(ratings_count,'') AS INT) AS ratings
           FROM books_raw""")
fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
y = nums.year.dropna()
axes[0].hist(y.clip(1800, 2030), bins=60, color=C[0]); axes[0].set(title="publication_year (clipped for display)", xlabel="year")
p = nums.pages.dropna()
axes[1].hist(np.log10(p.clip(1)), bins=60, color=C[0]); axes[1].set(title="num_pages", xlabel="log10(pages)")
r = nums.ratings.dropna()
axes[2].hist(np.log10(r + 1), bins=60, color=C[0]); axes[2].set(title="ratings_count per edition", xlabel="log10(1 + ratings)")
plt.tight_layout(); plt.show()
pd.Series({"years < 1000 or > 2018": int(((y < 1000) | (y > 2018)).sum()),
           "pages = 0": int((p == 0).sum()), "pages > 5,000": int((p > 5000).sum()),
           "editions with 0 ratings": int((r == 0).sum())}).to_frame("editions")''',
'''md:**Found:** years outside any sensible range (the crawl is from 2017, yet some books are "published" in the far future or in year 0), page counts of 0 or tens of thousands, and ratings counts that span six orders of magnitude.

**Supports (Weeks 3–4 features):** impossible years are set to missing, and counts (pages, ratings) are **log-transformed** before being used as model features, so a handful of huge values do not dominate.

### 3d. `popular_shelves`: mostly status, not content''',
'''shelves = q("""SELECT s.name AS shelf, sum(TRY_CAST(s.count AS BIGINT)) AS uses
              FROM (SELECT unnest(popular_shelves) AS s FROM books_raw) GROUP BY 1 ORDER BY 2 DESC LIMIT 20""")
from gmba.w34.bookmeta import STATUS_SHELVES
is_status = shelves.shelf.isin(STATUS_SHELVES)
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(shelves.shelf[::-1], shelves.uses[::-1] / 1e6, color=[C[1] if s else C[0] for s in is_status[::-1]], height=0.65)
ax.set(title="Top 20 user shelves across all editions (orange = status/format shelf)", xlabel="uses (millions)")
plt.show()''',
'''md:**Found:** the most-used shelves (`to-read`, `currently-reading`, `favorites`, `owned`, `kindle`, …) describe the **reader's status or format**, not what the book is about. Content shelves like `fantasy`, `romance` or `young-adult` come after.

**Supports (Weeks 3–4):** before turning shelves into content embeddings, a stop-list of status/format shelves (`STATUS_SHELVES` in `w34/bookmeta.py`) is removed. Otherwise every popular book would look "similar" because they are all on many `to-read` shelves.

## 4. Works file: one row per work, with Goodreads-wide ratings''',
'''WORKS = f"read_json('{RAW_FILES['works']}', format='newline_delimited')"
con.execute(f"CREATE TEMP TABLE works_raw AS SELECT * FROM {WORKS}")
display(q("SELECT work_id, best_book_id, original_title, original_publication_year, books_count, ratings_count, ratings_sum, rating_dist FROM works_raw LIMIT 4"))
wr = q("""SELECT TRY_CAST(NULLIF(ratings_count,'') AS BIGINT) AS rc, TRY_CAST(NULLIF(ratings_sum,'') AS BIGINT) AS rs
          FROM works_raw""")
wr["avg"] = wr.rs / wr.rc.where(wr.rc > 0)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
axes[0].hist(np.log10(wr.rc.fillna(0) + 1), bins=60, color=C[0]); axes[0].set(title="Goodreads ratings per work", xlabel="log10(1 + ratings_count)", ylabel="works")
axes[1].hist(wr.avg.dropna(), bins=50, color=C[0]); axes[1].set(title="Goodreads average rating per work", xlabel="ratings_sum / ratings_count")
plt.tight_layout(); plt.show()
print(f"works: {len(wr):,};  works with 0 ratings: {(wr.rc.fillna(0) == 0).mean():.1%}")''',
'''md:**Found:** `rating_dist` is a packed string (`"5:1|4:1|3:1|2:0|1:0|total:3"`), so it has to be parsed. Works with few ratings have extreme averages (exactly 1.0 or 5.0), which is noise, not quality. Popular works have thousands of ratings, far more than our sample sees.

**Supports (Weeks 3–4, data integration):** we parse `ratings_sum / ratings_count` and the 5★ / 1–2★ shares into features, because a Goodreads-wide average built from thousands of ratings is a much **lower-variance** quality estimate than our sample's own average.

## 5. Genres file: votes per edition''',
'''G = q(f"SELECT * FROM read_json('{RAW_FILES['genres']}', format='newline_delimited', columns={{'book_id':'VARCHAR','genres':'MAP(VARCHAR, INTEGER)'}})")
gl = q(f"""SELECT k AS genre, v AS votes FROM (
          SELECT unnest(map_keys(genres)) AS k, unnest(map_values(genres)) AS v
          FROM read_json('{RAW_FILES['genres']}', format='newline_delimited', columns={{'book_id':'VARCHAR','genres':'MAP(VARCHAR, INTEGER)'}}))""")
g_any = gl.groupby("genre").size().sort_values()
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].barh(g_any.index, g_any / len(G) * 100, color=[C[1] if g == "fiction" else C[0] for g in g_any.index], height=0.6)
axes[0].set(title="Share of editions with ≥ 1 vote for the genre", xlabel="% of editions")
n_genres = G.genres.map(len)
axes[1].bar(n_genres.value_counts().sort_index().index, n_genres.value_counts().sort_index() / len(G) * 100, color=C[0])
axes[1].set(title="Genres tagged per edition", xlabel="number of genres with votes", ylabel="% of editions")
plt.tight_layout(); plt.show()
print(f"editions: {len(G):,};  with NO genre votes: {(n_genres == 0).mean():.1%};  negative vote values: {(gl.votes < 0).sum():,} ({(gl.votes < 0).mean():.2%} of genre entries)")''',
'''md:**Found:**
- Only **10 coarse genres** exist. "fiction" has votes on **over half of all editions** whatever their real genre, so it is an **umbrella** label, not a genre that separates books.
- Most editions carry several genres at once, and some have none.
- A small share of vote counts are **negative**, which is impossible for a count.

**Supports:** **C6** primary genre = the most-voted *specific* genre (fiction only as a fallback), and **C9** negative votes are clipped to 0 before turning votes into shares.

## 6. Series file''',
'''S = q(f"SELECT * FROM read_json('{RAW_FILES['series']}', format='newline_delimited')")
display(S[["series_id", "title", "numbered", "series_works_count", "primary_work_count"]].head(3))
hp = S[S.title.str.fullmatch(r"\\s*Harry Potter\\s*", na=False)]
print(f"series records: {len(S):,};  distinct titles: {S.title.str.strip().str.lower().nunique():,}")
print(f"records titled exactly 'Harry Potter': {len(hp)}")
hp[["series_id", "title", "series_works_count"]].head(10)''',
'''dup = S.assign(t=S.title.str.strip().str.lower()).groupby("t").size()
x = dup.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.loglog(x.index, x.values, "o", ms=3, color=C[0])
ax.set(title="How many series records share the same title", xlabel="records with the same title", ylabel="titles")
plt.show()''',
'''md:**Found:** series IDs are **not canonical**: the same real series appears under many `series_id` records (each Harry Potter volume points to a different "Harry Potter" record). Using `series_id` to ask "is this the next book in a series the user already reads?" finds almost nothing.

**Supports:** **C8**, a series is identified by **normalised title + author**, not by `series_id`. (We found this in Week 3 when sequel detection returned 0 %, and fixed it in the data.)

## Summary: raw-data problems and where each is handled

| Raw-data finding | Section | Handled by |
|---|---|---|
| Book IDs in interactions are a row index, naive joins attach wrong titles | 1e | C1 ID map (notebook 2) |
| Hundreds of editions per popular book | 3b | C2 editions → works (notebook 2) |
| ≈ 51 % of rows are want-to-read only | 1b | C5 dropped from baskets, kept as TBR target (notebook 3) |
| `rating = 0` means "not rated" | 1b | C4 kept as missing (notebook 3) |
| Heavy-tailed users and books | 1c | P99 basket cap, popularity catalog (notebook 3) |
| Everything is a string; `""` for missing | 3 | `TRY_CAST(NULLIF(…))` at ingest |
| Impossible years, extreme counts | 3c, 4 | set to missing; log transforms (notebook 3) |
| Status shelves dominate `popular_shelves` | 3d | status stop-list before embeddings (notebook 3) |
| "fiction" is an umbrella genre, negative votes | 5 | C6 primary genre, C9 clip (notebooks 2–3) |
| Series IDs not canonical | 6 | C8 title + author key (notebook 2) |
| 524 editions without a work | 3a | C7 own work key (notebook 2) |''',
]

# =============================================================================================
COMBINED = [
'''md:# Data 2 of 3: combined, but not yet transformed

[← 1. Raw](10_data_raw.ipynb) · **2. Combined** · [3. Transformed →](12_data_transformed.ipynb)

Here the raw files are **joined into one picture** (data integration), but nothing is cleaned or removed yet:

```
interaction row ── book_id_map ──► Goodreads edition ──► work ──► works_meta (title, author, language, series, genre votes)
                                                              └─► Goodreads-wide ratings, shelves, description (Weeks 3–4)
```

Every interaction row is still here, including shelved-only rows, unrated rows and duplicate editions. This shows **what the combined data looks like before we decide anything**, and why the transformations in notebook 3 were needed.

**Data used:** the 3 % user sample (`data/interim/sample/interactions.parquet`: 6.78 M raw rows, rows untouched, only fixed-type Parquet). Section 1 checks the sample is representative of the full file.

**Note on splitting:** these are structure checks (join coverage, duplicates, what rows mean), the same kind of validity check we ran before the train/test split. Anything that touches *taste* (popularity, basket sizes, rating patterns) is done in notebook 3 on **training users only**.''',
SETUP,
'''INTER = cfg["paths"].interim / "interactions.parquet"
con.execute(f"""CREATE TEMP VIEW combined AS
    SELECT i.*, bw.book_id AS gr_book_id, bw.work_key, bw.work_missing
    FROM '{INTER}' i JOIN '{META / "book2work.parquet"}' bw ON i.book_id = bw.book_id_csv""")
con.execute(f"CREATE TEMP VIEW wm AS SELECT * FROM '{META / 'works_meta.parquet'}'")
con.execute(f"CREATE TEMP VIEW ed AS SELECT * FROM '{META / 'books.parquet'}'")
q("SELECT * FROM combined LIMIT 5")''',
'''md:## 1. Is the 3 % sample representative of the full raw file?

The sample keeps a fixed random 3 % of **users** (with all their rows). If it is a fair sample, the row-type mix should match the full 228 M rows from notebook 1.''',
'''full = {"shelved only": 116233227 + 283912, "read, unrated": 7289664 + 289990, "1★": 1584228 + 466301,
        "2★": 5050072 + 1139874, "3★": 20104517 + 3202940, "4★": 32106618 + 5390833, "5★": 30060867 + 5445299}
smp = q("""SELECT CASE WHEN is_read = 0 AND rating = 0 THEN 'shelved only' WHEN rating = 0 THEN 'read, unrated'
                  ELSE rating || '★' END AS k, count(*) AS n FROM combined GROUP BY 1""").set_index("k").n
cmp = pd.DataFrame({"full raw": pd.Series(full) / sum(full.values()), "3 % sample": smp / smp.sum()}).loc[list(full)]
ax = (cmp * 100).plot.bar(figsize=(8, 3.2), color=[C[0], C[1]], width=0.75, rot=0)
ax.set(title="Row types: full raw file vs. 3 % user sample", ylabel="% of rows")
plt.show()
(cmp * 100).round(2)''',
'''md:**Found:** the shares agree to within about a percentage point, so the sample reflects the full data. Everything below (and every result in `docs/`) uses this sample, and the full profile runs the identical code.

## 2. Did every row join? (C1, C7)''',
'''cov = q(f"""SELECT
    (SELECT count(*) FROM '{INTER}') AS raw_rows,
    count(*) AS joined_rows,
    count(*) FILTER (WHERE work_missing) AS rows_on_books_without_work_id,
    count(DISTINCT work_key) AS distinct_works,
    count(DISTINCT book_id) AS distinct_editions
  FROM combined""").T[0]
cov.to_frame("value")''',
'''md:**Found:** 100 % of rows join through the map. A few hundred rows are on editions with no `work_id`; those get the key `−book_id` (**C7**) so the reads are kept.

The join to the correct Goodreads ID is what makes titles right (see notebook 1, §1e). A quick sanity check, the most-interacted works in the sample, now with their real titles:''',
'''q("""SELECT c.work_key, wm.title, count(*) AS rows, count(*) FILTER (WHERE c.is_read = 1) AS read_rows,
          count(DISTINCT c.book_id) AS editions_seen
   FROM combined c LEFT JOIN wm USING (work_key) GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 10""")''',
'''md:## 3. Edition → work grouping (C2, C3)

### 3a. How much does grouping shrink the item space?''',
'''ew = q("""SELECT count(DISTINCT book_id) AS editions, count(DISTINCT work_key) AS works FROM combined""").T[0]
rows_multi = q("""SELECT avg(CASE WHEN wm.n_editions > 1 THEN 1 ELSE 0 END) AS s FROM combined c JOIN wm USING (work_key)
                 WHERE c.is_read = 1""").s[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].bar(["editions", "works"], ew / 1e3, color=[C[1], C[0]], width=0.5)
axes[0].set(title="Distinct items in the sample", ylabel="thousands")
for i, v in enumerate(ew / 1e3):
    axes[0].text(i, v, f"{v:,.0f} k", ha="center", va="bottom", fontsize=9)
axes[1].bar(["single-edition work", "multi-edition work"], [(1 - rows_multi) * 100, rows_multi * 100], color=[C[1], C[0]], width=0.5)
axes[1].set(title="Read rows by kind of book", ylabel="% of read rows")
plt.tight_layout(); plt.show()
print(f"{rows_multi:.1%} of read rows are of books that exist in more than one edition")''',
'''md:**Found:** ≈ 88 % of reads are of books that have several editions. Without grouping, one book's readers are scattered across many IDs and each ID looks rarer than the book really is.

### 3b. The duplicates that grouping creates

After mapping to works, some users have **two or more rows for the same work** (they shelved the hardcover and rated the Kindle edition, say).''',
'''dups = q("""SELECT user_id, work_key, count(*) AS n_rows,
                 count(DISTINCT NULLIF(rating, 0)) AS distinct_nonzero_ratings,
                 max(is_read) AS any_read, min(is_read) AS all_read
          FROM combined GROUP BY 1, 2 HAVING count(*) > 1""")
print(f"user–work pairs with >1 row: {len(dups):,}")
print(f"  of which with conflicting non-zero ratings: {(dups.distinct_nonzero_ratings > 1).sum():,}")
print(f"  of which read in one edition but only shelved in another: {((dups.any_read == 1) & (dups.all_read == 0)).sum():,}")
ex = dups[dups.distinct_nonzero_ratings > 1].head(1)
q(f"""SELECT c.user_id, c.book_id, e.title, e.language_code, c.is_read, c.rating
     FROM combined c JOIN ed e ON e.book_id = c.gr_book_id
     WHERE c.user_id = {int(ex.user_id.iloc[0])} AND c.work_key = {int(ex.work_key.iloc[0])}""")''',
'''md:**Found:** tens of thousands of pairs are duplicated across editions; a few thousand of them have conflicting star ratings.

**Supports C3:** collapse to **one row per (user, work)**. *Read* = read in any edition; *rating* = the highest non-zero rating. A basket is a set, so a book can only appear once. Taking the max affects ≈ 0.1 % of pairs; a mean would invent 4.5★ ratings that don't exist, and "most recent" is impossible without timestamps.

## 4. What the combined rows still contain

### 4a. Want-to-read rows are still half the data''',
'''uw_state = q("""SELECT user_id, work_key, max(is_read) AS r, max(rating) AS s FROM combined GROUP BY 1, 2""")
state = np.select([(uw_state.r == 0) & (uw_state.s == 0), uw_state.s == 0, uw_state.s >= 4],
                  ["shelved only", "read, unrated", "read, liked (≥4★)"], "read, ≤3★")
sh = pd.Series(state).value_counts(normalize=True)[["read, liked (≥4★)", "read, ≤3★", "read, unrated", "shelved only"]]
fig, ax = plt.subplots(figsize=(7, 2.4))
left = 0
for (k, v), col in zip(sh.items(), [C[0], C[2], C[3], C[1]]):
    ax.barh([0], [v * 100], left=left, color=col, label=f"{k} {v:.0%}"); left += v * 100
ax.set(title="User–work pairs (after grouping, before cleaning)", xlabel="% of pairs", yticks=[])
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.35))
plt.show()''',
'''md:**Found:** even at the work level, about half of all (user, work) pairs are want-to-read only. If these stayed in the baskets, the rules would be mined from people's **to-read lists** ("people who *plan* to read A also *plan* to read B"), not from what they actually read and liked.

**Supports C5** (drop them from baskets) and the Weeks 3–4 decision to **keep them separately** as the *want-to-read* target, because the professor asked us to predict what people want to read.

### 4b. Users who would disappear''',
'''pu = uw_state.assign(read=(uw_state.r == 1) | (uw_state.s > 0)).groupby("user_id").read.sum()
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(np.log10(pu + 1), bins=50, color=C[0])
ax.axvline(np.log10(1 + 0.5), color=C[1], ls="--"); ax.text(0.05, ax.get_ylim()[1] * 0.85, "0 read", color=C[1])
ax.set(title="Read-or-rated works per user (combined data)", xlabel="log10(1 + works read or rated)", ylabel="users")
plt.show()
print(f"users: {len(pu):,};  users with zero read/rated works: {(pu == 0).sum():,} ({(pu == 0).mean():.1%})")''',
'''md:**Found:** ≈ 1.2 k sample users have only want-to-read rows. They will leave the dataset when shelved-only rows are dropped, which is correct: there is nothing to learn about their taste.

## 5. Genre after combining (C6, C9)

`works_meta` sums the genre votes of all editions of a work. What happens if we label each work by its top-voted genre?''',
'''from gmba.ingest import GENRES
read_works = q("SELECT DISTINCT work_key FROM combined WHERE is_read = 1 OR rating > 0")
w = read_works.merge(pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "primary_genre", *GENRES]), on="work_key", how="left")
votes = w[GENRES].fillna(0)
naive = np.where(votes.sum(axis=1) == 0, "unknown", votes.idxmax(axis=1))
both = pd.DataFrame({"raw argmax (incl. fiction)": pd.Series(naive).value_counts(normalize=True),
                     "primary_genre (C6)": w.primary_genre.fillna("unknown").value_counts(normalize=True)}).fillna(0)
both = both.sort_values("primary_genre (C6)")
ax = (both * 100).plot.barh(figsize=(8, 4.2), color=[C[1], C[0]], width=0.8)
ax.set(title="Genre label of works users read: two ways", xlabel="% of works")
plt.show()''',
'''md:**Found:** a plain argmax labels ≈ 18 % of read works just **"fiction"** (vs ≈ 3 % with C6), which hides whether a novel is fantasy, romance or a thriller. Using the most-voted *specific* genre spreads them out properly and leaves "fiction" only for books with nothing more specific.

Genre is used for **analysis and re-ranking only** (diversity, cross-genre slices), never to build baskets, so this choice cannot bias the association rules.''',
'''neg = (w[GENRES] < 0).any(axis=1)
print(f"read works with at least one NEGATIVE genre vote: {neg.sum():,} ({neg.mean():.2%})")
w.loc[neg, ["work_key", *GENRES]].head(5)''',
'''md:**Supports C9:** a negative count cannot become a meaningful share, so votes are **clipped at 0** before row-normalising into genre shares (notebook 3).

## 6. Series after combining (C8)''',
'''wm_s = q("""SELECT wm.work_key, wm.title, len(wm.series_ids) AS n_series_ids, len(wm.series_keys) AS n_series_keys,
                    wm.series_ids, wm.series_keys
             FROM wm WHERE wm.title ILIKE 'Harry Potter and the%' AND wm.author_id = 1077326
             ORDER BY wm.pub_year LIMIT 7""")
wm_s[["title", "series_ids", "series_keys"]]''',
'''sx = q("""WITH r AS (SELECT DISTINCT work_key FROM combined WHERE is_read = 1 OR rating > 0)
         SELECT count(DISTINCT s_id) AS distinct_series_ids, (SELECT count(DISTINCT k) FROM
             (SELECT unnest(series_keys) k FROM wm JOIN r USING (work_key))) AS distinct_series_keys,
             (SELECT avg(in_series::INT) FROM wm JOIN r USING (work_key)) AS share_of_read_works_in_a_series
         FROM (SELECT unnest(series_ids) s_id FROM wm JOIN r USING (work_key))""").T[0]
sx.to_frame("value")''',
'''md:**Found:** each Harry Potter book carries **different** `series_id`s, so "same series" by ID never matches. The title + author key (`harry potter|1077326`) is the same for all seven. Many read works are in a series, so this matters for sequel recommendations.

**Supports C8:** series identity = normalised series title + author.

## 7. Language''',
'''lang = q("""SELECT coalesce(wm.language_code, 'missing') AS lang, count(*) AS n FROM combined c JOIN wm USING (work_key)
           WHERE c.is_read = 1 GROUP BY 1 ORDER BY 2 DESC""")
lang["share"] = lang.n / lang.n.sum()
top = pd.concat([lang.head(8), pd.DataFrame([{"lang": "other", "n": lang.n[8:].sum(), "share": lang.share[8:].sum()}])])
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(top.lang[::-1], top.share[::-1] * 100, color=C[0], height=0.6)
ax.set(title="Language of read works (best edition)", xlabel="% of read rows")
plt.show()''',
'''md:**Found:** ≈ 89 % of reads are English variants (`eng`, `en-US`, `en-GB`), ≈ 7 % have no language code, and every other language is small. A language filter would mostly remove books with *missing* language, not foreign books, so **we do not filter by language**.

## 8. Integrated Goodreads-wide data (Weeks 3–4)

For the books that end up recommendable (the catalog, ≈ 45 k works over 3 seeds), we also pulled fields the Week-1 ingest skipped: Goodreads-wide ratings (works file), and shelves, descriptions, page counts and years (books file). Before any transformation:''',
'''from gmba.w34 import bookmeta
bi = bookmeta.load(cfg)
print(json.loads((RES / "w3_integration.json").read_text()))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
axes[0].hist(np.log10(bi.gr_ratings_count.fillna(0) + 1), bins=50, color=C[0])
axes[0].set(title="Goodreads-wide ratings per work", xlabel="log10(1 + ratings)")
axes[1].hist(bi.gr_avg.dropna(), bins=50, color=C[0]); axes[1].set(title="Goodreads-wide average", xlabel="stars")
axes[2].hist(np.log10(bi.description.fillna("").str.len() + 1), bins=50, color=C[0])
axes[2].set(title="Description length", xlabel="log10(1 + characters)")
plt.tight_layout(); plt.show()
bi[["gr_ratings_count", "gr_avg", "gr_share5", "gr_share12", "num_pages", "pub_year"]].describe().T''',
'''md:**Found:** coverage is near-complete (≥ 95 % of catalog works have ratings, shelves and a description). Goodreads-wide counts are on a log scale (median in the thousands), which is far more evidence per book than our sample provides. Page counts and years still contain the extreme values from notebook 1.

**Supports (notebook 3):** log transforms for counts, clean-up of years, and using the Goodreads-wide average as a low-variance quality signal.

## Summary: what combining showed

| Finding in the combined data | Decision (applied in notebook 3) |
|---|---|
| 100 % of rows join through the ID map; 524 editions lack a work | C1 map; C7 own work key |
| ≈ 88 % of reads are of multi-edition books | C2 item = work |
| Tens of thousands of user–work duplicates, a few thousand conflicting | C3 one row per user–work, max rating |
| ≈ half of user–work pairs are want-to-read only | C5 drop from baskets; keep as TBR target |
| ~1.2 k users have no reads | they drop out (correct) |
| raw argmax genre ≈ "fiction"; negative votes | C6 specific primary genre; C9 clip |
| series IDs differ per volume | C8 title + author key |
| mostly English, many missing codes | no language filter |
| Goodreads-wide ratings available, heavy-tailed | integrate as features, log-transform |''',
]

# =============================================================================================
TRANSFORMED = [
'''md:# Data 3 of 3: after cleaning and transformation

[← 1. Raw](10_data_raw.ipynb) · [← 2. Combined](11_data_combined.ipynb) · **3. Transformed**

This is the data the models actually use. Each section shows the transformed table, plots it, and states the argument for the transformation (usually with a before/after).

| Step | Output | Section |
|---|---|---|
| Cleaning C1–C5 | `user_work.parquet`: one row per (user, work), read or rated only | 1 |
| User-level split | `user_split.parquet`: train / val / test per seed | 2 |
| Catalog (train only) | `catalog_s0.parquet`: recommendable works, popularity tiers | 3 |
| Baskets | sparse user × item matrix, 4 variants, P99 cap | 4 |
| Hold-outs | observed / hidden books per eval user | 5 |
| Weeks 3–4 data | read history, want-to-read shelf, user groups, rating hold-out | 6 |
| Weeks 3–4 features | book feature table (shrinkage, log transforms, genre shares, integrated data) | 7 |

Everything that describes taste uses **seed-0 training users only**. Test users are never plotted.''',
SETUP,
'''con.execute(f"CREATE TEMP VIEW uw AS SELECT * FROM '{P / 'user_work.parquet'}'")
con.execute(f"CREATE TEMP VIEW roles AS SELECT user_id, role_s0 AS role FROM '{P / 'user_split.parquet'}'")
con.execute("CREATE TEMP VIEW tr AS SELECT uw.* FROM uw JOIN roles USING (user_id) WHERE role = 'train'")
INTER = cfg["paths"].interim / "interactions.parquet"
pre = json.loads((RES / "preprocess.json").read_text())
q("SELECT * FROM uw LIMIT 5")''',
'''md:## 1. Cleaning: one row per (user, work)

### 1a. The funnel from raw rows to liked books''',
'''steps = pd.Series({"raw rows": pre["raw_rows"],
                   "one row per (user, work)\\n[C2, C3]": pre["user_work_pairs_all"],
                   "read or rated only\\n[C5]": pre["user_work_rows_read_or_rated"],
                   "liked (≥ 4★)": pre["positives_rating_ge_4"]})
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(steps.index[::-1], steps.values[::-1] / 1e6, color=C[0], height=0.55)
for i, v in enumerate(steps.values[::-1]):
    ax.text(v / 1e6 + 0.05, i, f"{v/1e6:.2f} M", va="center", fontsize=9)
ax.set(title="Cleaning funnel (3 % sample)", xlabel="rows (millions)")
plt.show()
pd.Series(pre).to_frame("value")''',
'''md:**Argument:** the biggest cut is C5 (want-to-read rows, −3.36 M). Grouping editions (C2/C3) removes only ≈ 49 k rows but fixes the item definition for 88 % of reads. Users drop from 26,316 to 25,150, exactly the users with nothing but want-to-read rows.

### 1b. Rating semantics after cleaning (C4)''',
'''rd = q("SELECT rating, count(*) AS n FROM tr GROUP BY 1 ORDER BY 1")
rd["share"] = rd.n / rd.n.sum()
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(rd.rating.astype(str).replace({"0": "unrated\\n(missing)"}), rd.share * 100,
       color=[C[3]] + [C[2]] * 3 + [C[0]] * 2, width=0.6)
for i, v in enumerate(rd.share * 100):
    ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
ax.set(title="Ratings of read works, train users (blue = 'liked')", ylabel="% of read works")
plt.show()
chk = q("SELECT count(*) FILTER (WHERE is_read = 0) AS not_read, count(*) FILTER (WHERE rating_conflict) AS conflicts, max(n_rows) AS max_editions_merged FROM uw").T[0]
chk.to_frame("value")''',
'''md:**Argument:**
- Every remaining row is read (`is_read = 1` for all rows: a positive rating now implies read).
- Unrated reads (≈ 6 %) stay as `rating = 0` = **missing**. They count as *read* for the "all read books" basket, but are never treated as a low score. Treating them as 0★ would create ≈ 220 k fake dislikes.
- Ratings skew high: ≈ 2/3 are 4★ or 5★, so **liked = ≥ 4★** keeps the clear positives, and 3★ ("it was ok") is not a like.

### 1c. Not every 4★ means the same thing''',
'''um = q("SELECT user_id, avg(rating) AS mean, count(*) AS n FROM tr WHERE rating > 0 GROUP BY 1 HAVING count(*) >= 5")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(um["mean"], bins=50, color=C[0])
for v in (3.5, 4.5):
    ax.axvline(v, color=C[1], ls="--")
ax.set(title="Each train user's average rating (≥ 5 rated)", xlabel="user mean rating", ylabel="users")
plt.show()
print(f"users averaging ≥ 4.5: {(um['mean'] >= 4.5).mean():.0%};  ≤ 3.5: {(um['mean'] <= 3.5).mean():.0%}")''',
'''md:**Argument:** for a generous rater, 4★ is lukewarm; for a harsh rater it is high praise. This motivated testing a **per-user normalised** basket ("≥ 4 and above the user's own mean", §4) and, in Model A, **user/item bias terms** and shrunk means (§7).

## 2. User-level split''',
'''split = pd.read_parquet(P / "user_split.parquet")
cnt = pd.DataFrame({s: split[f"role_s{s}"].value_counts() for s in cfg["seeds"]}).T[["train", "val", "test"]]
ax = cnt.plot.bar(stacked=True, figsize=(6, 3), color=[C[0], C[1], C[2]], rot=0, width=0.6)
ax.set(title="Users per role, three seeds (test never changes)", xlabel="seed", ylabel="users")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
plt.show()
same_test = (split.role_s0 == "test").equals(split.role_s1 == "test") and (split.role_s0 == "test").equals(split.role_s2 == "test")
print("test users identical in all seeds:", same_test)
cnt''',
'''md:**Argument:** splitting by **user**, not by row, means a user's whole history sits on one side, so the model can't have already seen part of an evaluation user's taste (leakage). Test users (20 %) are drawn once with a fixed seed and are the same in all three seeds; train/val is re-drawn three times to measure split-to-split variance.

**Is the split balanced?** Train vs. validation should look alike (test is deliberately not inspected):''',
'''tv = q("""SELECT r.role, uw.user_id, count(*) AS n_read, avg(NULLIF(uw.rating, 0)) AS mean_rating,
                 count(*) FILTER (WHERE uw.rating >= 4) AS n_liked
          FROM uw JOIN roles r USING (user_id) WHERE r.role IN ('train', 'val') GROUP BY 1, 2""")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
for role, col in (("train", C[0]), ("val", C[1])):
    d = tv[tv.role == role]
    axes[0].hist(np.log10(d.n_read), bins=40, density=True, histtype="step", lw=2, color=col, label=role)
    axes[1].hist(d.mean_rating.dropna(), bins=40, density=True, histtype="step", lw=2, color=col, label=role)
axes[0].set(title="Books read per user", xlabel="log10(books read)", ylabel="density"); axes[0].legend()
axes[1].set(title="User mean rating", xlabel="stars"); axes[1].legend()
plt.tight_layout(); plt.show()
tv.groupby("role")[["n_read", "n_liked", "mean_rating"]].median()''',
'''md:**Found:** the two distributions overlap almost exactly, so validation results describe the same kind of reader the model trained on.

## 3. The catalog: which works are recommendable (train only)

A work is recommendable if **≥ 5 train users liked it** (≥ 50 on the full data). Why 5?''',
'''pop = q("SELECT work_key, count(*) AS n_pos FROM tr WHERE rating >= 4 GROUP BY 1")
ms = np.array([1, 2, 3, 5, 10, 20, 50, 100])
size = [(pop.n_pos >= m).sum() for m in ms]
kept = [pop.n_pos[pop.n_pos >= m].sum() / pop.n_pos.sum() for m in ms]
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(np.array(size) / 1e3, np.array(kept) * 100, "o-", color=C[0])
for m, s, k in zip(ms, size, kept):
    ax.annotate(f"≥{m}", (s / 1e3, k * 100), textcoords="offset points", xytext=(5, -10), fontsize=8,
                color=C[1] if m == 5 else viz.INK2, weight="bold" if m == 5 else "normal")
ax.set_xscale("log")
ax.set(title="Catalog threshold: works kept vs. likes kept", xlabel="catalog size (thousand works, log)", ylabel="% of train likes covered")
plt.show()
cat = pd.read_parquet(P / "catalog_s0.parquet")
print(f"works with any train like: {len(pop):,} → catalog: {len(cat):,} ({len(cat)/len(pop):.0%} of works, "
      f"{cat.n_pos.sum()/pop.n_pos.sum():.0%} of likes)")''',
'''md:**Argument:** ≥ 5 keeps ≈ 76 % of all likes using only ≈ 16 % of the works. The 84 % of works dropped are liked by 1–4 people in train, which is too rare to ever support a rule or to be evaluated fairly. The threshold is computed from **train users only**, so validation/test readers never shape what can be recommended.

### 3a. Popularity inside the catalog: head / torso / tail''',
'''lor = np.sort(cat.n_pos.to_numpy())[::-1]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
axes[0].plot(np.arange(1, len(lor) + 1) / len(lor) * 100, np.cumsum(lor) / lor.sum() * 100, color=C[0])
for x in (1, 20):
    axes[0].axvline(x, color=C[1], ls="--", lw=1)
axes[0].set(title="Cumulative share of likes", xlabel="% of catalog works (most popular first)", ylabel="% of likes")
tier = cat.groupby("pop_tier").agg(works=("work_key", "size"), likes=("n_pos", "sum")).loc[["head", "torso", "tail"]]
(tier / tier.sum() * 100).T.plot.bar(ax=axes[1], stacked=True, color=[C[0], C[2], C[3]], rot=0)
axes[1].set(title="Head (top 1 %), torso (next 19 %), tail", ylabel="%")
plt.tight_layout(); plt.show()
tier.assign(works_pct=tier.works / tier.works.sum(), likes_pct=tier.likes / tier.likes.sum())''',
'''md:**Argument:** likes are very concentrated (the top 1 % of works collect a large share of all likes). A model can score well by recommending only bestsellers, so every model is also reported **per popularity tier** (and with catalog coverage/novelty), which makes that failure mode visible. The tier is a **high-cardinality ID → small category** transformation.

### 3b. Genre mix of the catalog''',
'''gm = cat.primary_genre.value_counts(normalize=True).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(gm.index, gm * 100, color=C[0], height=0.6)
ax.set(title="Primary genre of catalog works (C6)", xlabel="% of catalog")
plt.show()''',
'''md:## 4. Baskets: the matrix the rules are mined from

One basket per train user, items = catalog works. Four basket definitions were built and compared:''',
'''from gmba.transactions import build_baskets
B = {v: build_baskets(cfg, 0, v) for v in ["read", "pos", "five", "rel"]}
desc = {"read": "all read books", "pos": "rated ≥ 4 (primary)", "five": "5★ only", "rel": "≥ 4 and ≥ own mean"}
tab = pd.DataFrame({desc[v]: {"users": b.n, "items used": int((np.diff(b.X.tocsc().indptr) > 0).sum()),
                               "entries": b.X.nnz, "median basket": float(np.median(np.diff(b.X.indptr))),
                               "density %": b.X.nnz / (b.X.shape[0] * b.X.shape[1]) * 100} for v, b in B.items()}).T
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(tab.index[::-1], tab.entries[::-1] / 1e6, color=C[0], height=0.55)
ax.set(title="Basket variants: total (user, book) entries", xlabel="millions")
plt.show()
tab''',
'''md:**Argument:** the matrix is ≈ 99.9 % empty in every variant, which is why we use sparse matrices and support thresholds. The stricter definitions (5★ only, above own mean) are "purer" but throw away a lot of co-reading evidence. In Week 3–4 testing, **all read books** gave the best Recall@10 (+0.010, significant) and the per-user normalised basket did **not** help (0.292 vs 0.300). More evidence beat purity.

### 4a. The P99 basket cap (outlier treatment, mining only)''',
'''bc = build_baskets(cfg, 0, "pos", cap=True)
s0, s1 = np.diff(B["pos"].X.indptr), np.diff(bc.X.indptr)
pairs = lambda s: (s.astype(float) * (s - 1) / 2)
top = s0 >= bc.cap
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for s, col, lab in ((s0, C[1], "before cap"), (s1, C[0], f"after cap ({bc.cap})")):
    x = np.sort(s)
    axes[0].loglog(x[::-1], np.arange(1, len(x) + 1) / len(x), color=col, label=lab)
axes[0].set(title="Liked books per train user (CCDF)", xlabel="basket size", ylabel="share ≥ x"); axes[0].legend()
share_before = pairs(s0)[top].sum() / pairs(s0).sum()
share_after = pairs(s1)[top].sum() / pairs(s1).sum()
axes[1].bar(["before cap", "after cap"], [share_before * 100, share_after * 100], color=[C[1], C[0]], width=0.5)
axes[1].set(title=f"Share of all book PAIRS from the top 1 % of users", ylabel="%")
plt.tight_layout(); plt.show()
print(f"top-1 % users' share of pairs: {share_before:.0%} before → {share_after:.0%} after")
print(f"cap = P99 basket size = {bc.cap};  users capped: {top.sum():,} ({top.mean():.1%});  entries removed: {B['pos'].X.nnz - bc.X.nnz:,}")''',
'''md:**Argument:** a user with *n* books adds *n(n−1)/2* pairs, so before the cap the top 1 % of users produce ≈ 37 % of all liked-book pairs, a far bigger say in the rules than their share of users. The cap cuts that to ≈ 20 %. The cap randomly samples those baskets down to the 99th percentile; **the users stay** (only extra items are sampled away), and it applies to **mining only**: evaluation still uses the full history. It reduced over-fitting at low support (validation 0.278 → 0.286).

## 5. Hold-outs: how evaluation users are scored''',
'''hv = pd.read_parquet(P / "holdout_val_s0.parquet")
per = hv.groupby("user_id").hidden.agg(["size", "sum"])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].hist(np.log10(per["size"]), bins=40, color=C[0]); axes[0].set(title="Liked catalog books per eligible val user", xlabel="log10(books)")
axes[1].hist(per["sum"] / per["size"], bins=30, color=C[0]); axes[1].set(title="Share hidden per user", xlabel="hidden / liked")
plt.tight_layout(); plt.show()
h = json.loads((RES / "holdouts_s0.json").read_text())
pd.DataFrame({k: v for k, v in h.items() if isinstance(v, dict) and k != "test"}).T''',
'''md:**Argument:** for each validation user with ≥ 5 liked catalog books, a random 20 % (at least 1) is hidden; the model sees the rest and must find the hidden ones. Generated once and saved, so every model gets exactly the same input and answer key (paired comparisons). ≥ 5 guarantees ≥ 4 observed and ≥ 1 hidden. About 73 % of validation users' likes are in the train catalog; the rest are unrecoverable by any model, which caps the best possible recall.

## 6. Weeks 3–4 data: history, want-to-read and user groups''',
'''W = P / "w34" / "s0"
hist, tbr, users, rh = (pd.read_parquet(W / f) for f in ["hist.parquet", "tbr.parquet", "users.parquet", "rating_holdout.parquet"])
g = users.group.value_counts()[["fit", "stack", "val_tune", "val_report"]]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].bar(g.index, g.values, color=[C[0], C[4], C[1], C[2]], width=0.55)
axes[0].set(title="Weeks 3–4 user groups (seed 0)", ylabel="users")
comp = pd.Series({"read history\\n(hist)": len(hist), "want-to-read\\n(tbr)": len(tbr)})
axes[1].bar(comp.index, comp / 1e6, color=[C[0], C[1]], width=0.5)
axes[1].set(title="Rows (catalog books, train + val users)", ylabel="millions")
plt.tight_layout(); plt.show()
pd.Series(json.loads((RES / "w34_data_s0.json").read_text())).to_frame("value")''',
'''md:**Argument:**
- **Want-to-read comes back as a target.** The shelved-only rows dropped by C5 are kept here (only for catalog books the user never read), so Model B can also be tested on *"what do people want to read next?"*.
- **Four groups prevent leakage.** `fit` trains the base models; `stack` (3,000 train users) is **kept out** of every base fit, and its hidden ratings train the stacked models, so they don't learn from predictions on ratings the base models had already seen. Validation is split into `val_tune` (all hyper-parameters chosen here) and `val_report` (all reported numbers), so reported numbers are not tuned on.

### 6a. Rating hold-out for Model A''',
'''hid = rh[rh.hidden].rating.value_counts(normalize=True).sort_index()
allr = hist[(hist.rating > 0) & hist.user_id.isin(users.user_id[users.group == "fit"])].rating.value_counts(normalize=True).sort_index()
ax = pd.DataFrame({"fit users' ratings": allr, "hidden ratings (target)": hid}).mul(100).plot.bar(
    figsize=(7, 3), color=[C[0], C[1]], rot=0, width=0.75)
ax.set(title="Model A target: hidden star ratings", xlabel="stars", ylabel="%")
plt.show()''',
'''md:**Argument:** Model A hides a random 20 % of **rated** books of any star value (not just likes), so it is tested on low ratings too. The hidden mix matches the fit users' mix, so the test is representative. Note the skew: always predicting ≈ 4★ is already a strong baseline, which is why every model is compared against the bias baseline.

## 7. Weeks 3–4 book features (the transformed feature table)

`Books.table` builds one row per catalog work from **fit users only** plus the integrated data.''',
'''from gmba.w34.data import Prep
from gmba.w34.features import Books, GCOLS
bk = Books(Prep(cfg, 0))
T = bk.table
T.describe().T[["count", "mean", "std", "min", "50%", "max"]]''',
'''md:### 7a. Shrinking noisy averages''',
'''t = T[T.fit_n_rated > 0]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].scatter(t.fit_n_rated, t.fit_mean, s=3, alpha=0.25, color=C[1], label="raw mean")
axes[0].scatter(t.fit_n_rated, t.fit_mean_shr, s=3, alpha=0.25, color=C[0], label="shrunk mean")
axes[0].set_xscale("log"); axes[0].legend(markerscale=4)
axes[0].set(title="Book average vs. number of ratings", xlabel="ratings from fit users (log)", ylabel="stars")
axes[1].hist(t.fit_mean, bins=40, histtype="step", lw=2, color=C[1], label="raw")
axes[1].hist(t.fit_mean_shr, bins=40, histtype="step", lw=2, color=C[0], label=f"shrunk (k = {bk.shrink:g})")
axes[1].set(title="Distribution of book averages", xlabel="stars"); axes[1].legend()
plt.tight_layout(); plt.show()
print(f"books with < 10 fit ratings: {(t.fit_n_rated < 10).mean():.0%};  raw means of exactly 1.0 or 5.0: {t.fit_mean.isin([1, 5]).sum():,}")''',
'''md:**Argument:** almost half the catalog books have fewer than 10 ratings in the sample, and their raw averages hit the extremes (exactly 1★ or 5★ from a couple of readers). The shrunk mean `(sum + k·μ) / (n + k)` pulls small-sample books toward the global mean and leaves well-rated books almost unchanged. That is **normalisation for reliability**.

### 7b. Integrated Goodreads-wide average vs. our sample''',
'''fig, ax = plt.subplots(figsize=(5.5, 4.2))
sc = ax.scatter(t.gr_avg, t.fit_mean_shr, s=3, alpha=0.3, c=np.log10(t.fit_n_rated), cmap=viz.SEQ)
ax.plot([2.5, 5], [2.5, 5], color=viz.INK2, lw=1, ls="--")
ax.set(title="Goodreads-wide avg vs. sample (shrunk)", xlabel="gr_avg (all of Goodreads)", ylabel="fit_mean_shr (our fit users)", xlim=(2.5, 5), ylim=(2.5, 5))
plt.colorbar(sc, label="log10(fit ratings)")
plt.show()
print(f"correlation: {t[['gr_avg', 'fit_mean_shr']].corr().iloc[0, 1]:.2f};  median Goodreads ratings per book: {np.expm1(T.log_gr_count).median():,.0f}")''',
'''md:**Argument:** the two agree (points follow the diagonal, tighter for well-rated books), but the Goodreads-wide number is based on thousands of ratings per book instead of a handful, so it is a **lower-variance quality signal**, especially for the many books our sample barely covers.

### 7c. Log transforms for heavy-tailed counts''',
'''raw_ct = {"Goodreads ratings": np.expm1(T.log_gr_count), "liked by fit users": np.expm1(T.log_pop), "pages": np.expm1(T.log_pages)}
fig, axes = plt.subplots(2, 3, figsize=(13, 5.2))
for j, (name, x) in enumerate(raw_ct.items()):
    x = x.dropna()
    axes[0, j].hist(x, bins=50, color=C[1]); axes[0, j].set(title=f"{name}: raw")
    axes[1, j].hist(np.log1p(x), bins=50, color=C[0]); axes[1, j].set(title=f"log(1 + {name})")
    print(f"{name:20s} skew raw {pd.Series(x).skew():6.1f}  →  log {pd.Series(np.log1p(x)).skew():5.2f}")
plt.tight_layout(); plt.show()''',
'''md:**Argument:** raw counts are extremely right-skewed (one bestseller can have 1000× the ratings of a typical catalog book), so a few books would dominate any distance- or gradient-based model. After `log1p` the skew drops from 8–23 to under 2 (see the printout), and the features are on comparable scales.

### 7d. Cleaned publication years''',
'''yrs = bk.integ.pub_year
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].hist(yrs.dropna().clip(0, 2100), bins=60, color=C[1]); axes[0].set(title="pub_year before (clipped for display)", xlabel="year")
axes[1].hist(T.pub_year.dropna(), bins=60, color=C[0]); axes[1].set(title="pub_year after (< 1000 or > 2018 → missing)", xlabel="year")
plt.tight_layout(); plt.show()
print(f"years set to missing: {(yrs.notna() & T.pub_year.isna().to_numpy()).sum():,}")''',
'''md:**Argument:** inside the catalog only a handful of years are impossible (most crazy values were on obscure editions that never reached the catalog), so this is a safety rule; setting them to missing lets the model treat them as unknown instead of as a book from year 15 or 2103.

### 7e. Genre votes → genre shares (C9)''',
'''fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
sh = T[GCOLS].mean().sort_values()
axes[0].barh([c[2:] for c in sh.index], sh * 100, color=C[0], height=0.6)
axes[0].set(title="Mean genre share across catalog books", xlabel="%")
axes[1].hist(T[GCOLS].max(axis=1), bins=30, color=C[0])
axes[1].set(title="Largest genre share per book", xlabel="share of the top genre")
plt.tight_layout(); plt.show()
print(f"every row sums to 1 (or 0 if no votes): {np.allclose(T[GCOLS].sum(axis=1).round(6).isin([0, 1]), True)}")''',
'''md:**Argument:** raw votes scale with how popular a book is (a bestseller has thousands of votes, a niche book a few), so raw counts mostly measure popularity again. Row-normalising to **shares** describes *what kind of book it is* independently of popularity, and clipping negatives (C9) keeps every share in [0, 1]. Most books are a mix of genres (top share well below 1), so shares carry more information than one primary-genre label.

### 7f. How the final features relate to each other''',
'''feat = ["fit_mean_shr", "fit_std", "fit_like_share", "log_pop", "gr_avg", "log_gr_count", "gr_share5", "gr_share12",
        "log_pages", "pub_year", "in_series"]
cm = T[feat].corr()
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(feat)), feat, rotation=60, ha="right"); ax.set_yticks(range(len(feat)), feat)
for i in range(len(feat)):
    for j in range(len(feat)):
        ax.text(j, i, f"{cm.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if abs(cm.iloc[i, j]) > 0.6 else viz.INK)
ax.grid(False); plt.colorbar(im, fraction=0.046)
ax.set_title("Correlation of book features")
plt.show()''',
'''md:**Argument:**
- **Integration adds information:** the sample's quality signal (`fit_mean_shr`) and the Goodreads-wide one (`gr_avg`) correlate at only ≈ 0.67, so the integrated data is not just a copy of what we already had.
- **Some features overlap on purpose:** `gr_avg` vs `gr_share5` (≈ 0.94), `log_pop` vs `log_gr_count` (≈ 0.87), `fit_mean_shr` vs `fit_like_share` (≈ 0.84). They describe the same thing from different angles (average vs. share of 5★, sample vs. Goodreads popularity). The model that uses them is gradient-boosted trees, whose predictions are not harmed by correlated inputs (only the importance gets split between them), so we kept them; the ablation in `docs/WEEK3.md` checks each group's contribution.
- **Metadata is nearly independent** of quality and popularity (pages, year, series all |r| < 0.25), so it gives the model genuinely different signals.

## Summary: every transformation and its evidence

| Transformation | Evidence in these notebooks |
|---|---|
| C1 ID map | NB1 §1e wrong-title join; NB2 §2 100 % coverage |
| C2/C3 editions → works, dedupe (max rating) | NB1 §3b; NB2 §3 (88 % multi-edition reads, conflicts rare) |
| C4 rating 0 = missing | NB1 §1b; NB3 §1b |
| C5 drop want-to-read from baskets, keep as TBR target | NB1 §1b; NB2 §4; NB3 §6 |
| C6 specific primary genre / C9 clip negatives | NB1 §5; NB2 §5; NB3 §7e |
| C7 own work for missing work_id | NB1 §3a; NB2 §2 |
| C8 series = title + author | NB1 §6; NB2 §6 |
| liked = ≥ 4★ | NB1 §1b; NB3 §1b |
| user-level split, sealed test | NB1 §1c; NB3 §2 |
| catalog ≥ 5 train likes; popularity tiers | NB1 §1c; NB3 §3 |
| basket variants; all-read best | NB3 §4 |
| P99 cap (mining only) | NB1 §1c; NB3 §4a |
| hold-outs (20 % hidden, ≥ 5 likes) | NB3 §5 |
| Weeks 3–4 groups, TBR, rating hold-out | NB3 §6 |
| shrunk means, Goodreads integration, log transforms, year cleaning, genre shares | NB1 §3c–5; NB2 §8; NB3 §7 |''',
]


if __name__ == "__main__":
    for name, cells in (("10_data_raw", RAW), ("11_data_combined", COMBINED), ("12_data_transformed", TRANSFORMED)):
        nbf.write(nb(cells), HERE / f"{name}.ipynb")
        print("wrote", HERE / f"{name}.ipynb")
