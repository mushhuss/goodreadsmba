CELLS = [
r'''md:# 2. Cleaning and splitting the data

Starting point: the 3% sample from notebook 1 (26,316 readers, 6.78 million rows).

**This notebook, in order:**
1. validity checks, before changing anything
2. map the file's row indexes to real Goodreads book IDs
3. merge editions of the same book into one *work*
4. merge the duplicates that creates
5. rating 0 means "not rated"
6. drop shelved-only rows → the cleaning funnel
7. give each book a genre, and fix negative genre votes
8. fix the series IDs
9. split readers into training, validation and test
10. hide 20% of each evaluation reader's liked books

The cleaning itself runs in `src/gmba/metadata.py` and `src/gmba/preprocess.py`; this notebook shows what each step does and why.''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *

import json
from gmba.config import load_config, connect, META

config = load_config("sample")
duck = connect(config)                                   # DuckDB, as in notebook 1

# File locations, so the SQL below stays readable
INTERACTIONS = config["paths"].interim / "interactions.parquet"   # the 3% sample, as converted
BOOKS = META / "books.parquet"                                     # one row per edition
BOOK_ID_MAP = META / "book_id_map.parquet"                         # row index -> Goodreads book ID
BOOK_TO_WORK = META / "book2work.parquet"                          # row index -> work
WORKS = META / "works_meta.parquet"                                # one row per work
USER_WORK = DATA / "user_work.parquet"                             # the cleaned table''',

r'''md:## 1. Validity checks (before changing anything)''',

r'''checks = json.loads((RESULTS / "inspection.json").read_text())
pd.Series({
    "rows": checks["rows"],
    "missing values": checks["null_cells"],
    "ratings outside 0-5": checks["rating_out_of_range"],
    "rated but not marked as read": checks["rated_but_not_read"],
    "duplicate (user, book) rows": checks["duplicate_user_book_pairs"],
    "book indexes missing from the ID map": checks["interaction_books_missing_from_map"],
    "mapped books with no metadata": checks["mapped_books_missing_metadata"],
}, name="count").to_frame()''',

r'''md:No missing values, no impossible values, no duplicate rows, and every book index matches a real book. The data is clean in that sense; the problems below are about what the values *mean*.

## 2. The `book_id` column is not a Goodreads book ID

The interactions file numbers books by their **row index** in `book_id_map.csv`. Joining it straight to the books file gives **no error** but attaches the wrong titles. Here is one reader's 5★ books both ways:''',

r'''first_reader = duck.execute(f"SELECT min(user_id) FROM '{INTERACTIONS}'").fetchone()[0]

duck.execute(f"""
    SELECT
        i.book_id     AS index_in_file,
        wrong.title   AS "joined directly (WRONG)",
        correct.title AS "joined through the ID map (correct)"
    FROM '{INTERACTIONS}' AS i
    LEFT JOIN '{BOOKS}'   AS wrong   ON wrong.book_id = i.book_id          -- the mistake
    JOIN '{BOOK_ID_MAP}'  AS map     ON map.book_id_csv = i.book_id        -- index -> real ID
    JOIN '{BOOKS}'        AS correct ON correct.book_id = map.book_id
    WHERE i.user_id = {first_reader} AND i.rating = 5
    LIMIT 6
""").df()''',

r'''md:The direct join either finds nothing or silently picks an unrelated book (*The Road to Serfdom* instead of a *Darkest Powers* novel). **Every join in the project goes through the map.**

## 3. Merge editions into works

Goodreads lists the hardcover, paperback, Kindle and every translation of a book as separate **editions**. The works file groups them into one **work**. Without merging, a reader of the paperback and a reader of the Kindle edition would look like readers of two different books, and their patterns would never connect.''',

r'''sizes = duck.execute(f"""
    SELECT count(DISTINCT i.book_id) AS editions, count(DISTINCT map.work_key) AS works
    FROM '{INTERACTIONS}' AS i
    JOIN '{BOOK_TO_WORK}' AS map ON map.book_id_csv = i.book_id
""").df()
print(f"distinct editions in the sample: {sizes.editions[0]:,}  ->  distinct works: {sizes.works[0]:,}")

# The works our readers reached through the most different editions
duck.execute(f"""
    SELECT w.title, count(DISTINCT i.book_id) AS editions_seen, count(*) AS rows
    FROM '{INTERACTIONS}' AS i
    JOIN '{BOOK_TO_WORK}' AS map ON map.book_id_csv = i.book_id
    JOIN '{WORKS}'        AS w   ON w.work_key = map.work_key
    GROUP BY w.title
    ORDER BY editions_seen DESC
    LIMIT 5
""").df()''',

r'''md:Readers in our sample reached *Harry Potter and the Sorcerer's Stone* through 127 different editions. 88% of read rows are of books that exist in more than one edition, so this step matters for almost everything.

## 4. Merge the duplicates that creates

If a reader logged two editions of the same book, they now have two rows for one work. A basket is a **set**, so a book can only be in it once. Rule used (`preprocess.py`): one row per (reader, work); **read** if any edition was read; the **highest rating** if they rated more than one edition.''',

r'''cleaning = json.loads((RESULTS / "preprocess.json").read_text())
print(f"(reader, work) pairs merged from several editions: {cleaning['pairs_merged_from_multiple_editions']:,}")
print(f"  of which the editions had different ratings:     {cleaning['rating_conflicts']:,}")

# One real example: the same reader rated two editions of the same book differently
duck.execute(f"""
    SELECT i.user_id, b.title, b.language_code, i.rating
    FROM '{INTERACTIONS}' AS i
    JOIN '{BOOK_TO_WORK}' AS map ON map.book_id_csv = i.book_id
    JOIN '{BOOKS}'        AS b   ON b.book_id = map.book_id
    WHERE (i.user_id, map.work_key) IN (
        SELECT (i2.user_id, m2.work_key)
        FROM '{INTERACTIONS}' AS i2 JOIN '{BOOK_TO_WORK}' AS m2 ON m2.book_id_csv = i2.book_id
        WHERE i2.rating > 0
        GROUP BY i2.user_id, m2.work_key
        HAVING count(DISTINCT i2.rating) > 1
        LIMIT 1)
""").df()''',

r'''md:## 5. A rating of 0 means "not rated"

`rating = 0` with `is_read = 1` means the reader marked the book as read but didn't rate it. Treating it as zero stars would turn all of these into strong dislikes:''',

r'''print(f"read but not rated (after merging): {cleaning['read_unrated']:,} (reader, work) pairs")''',

r'''md:So rating 0 is kept as **missing**. These books still count as *read* (and the final baskets use every book read, notebook 5), but they're never treated as a score.

## 6. Drop shelved-only rows: the cleaning funnel

A shelved-only row (`is_read = 0`, no rating) means the reader saved the book for later. They didn't read it, and many shelved books are never read. Recommending books people have already shelved would also be "too easy". So these rows are **dropped from the baskets**. They're kept separately and used later as an independent check (the *want-to-read* test in notebooks 6 and 7).''',

r'''funnel = pd.Series({
    "raw rows in the sample": cleaning["raw_rows"],
    "one row per (reader, work)": cleaning["user_work_pairs_all"],
    "read or rated (shelved-only dropped)": cleaning["user_work_rows_read_or_rated"],
    "liked (rated 4 or 5 stars)": cleaning["positives_rating_ge_4"],
})
print(f"shelved-only pairs dropped: {cleaning['shelved_only_pairs_dropped']:,}")
bar_chart(funnel.index, funnel.values / 1e6, "The cleaning funnel", "millions of rows", colors=[GREY, BLUE, BLUE, BLUE],
          number_format="{:.2f} M")''',

r'''md:## 7. Genre: one label per book, and the negative votes

Each book has **votes** for 10 broad genres, counted from the shelves readers put it on. To give each book one label, the obvious choice is the genre with the most votes. But **"fiction" is on more than half of all books** whatever they are, so it says nothing. Rule used (`metadata.py`): the **most-voted specific genre**, with "fiction" only as a last resort.''',

r'''from gmba.ingest import GENRES

read_works = duck.execute(f"""
    SELECT DISTINCT w.*
    FROM '{USER_WORK}' AS uw JOIN '{WORKS}' AS w ON w.work_key = uw.work_key
""").df()

votes = read_works[GENRES].fillna(0)
naive_label = np.where(votes.sum(axis=1) == 0, "unknown", votes.idxmax(axis=1))

genre_labels = pd.DataFrame({
    "most votes overall (fiction wins)": pd.Series(naive_label).value_counts(normalize=True),
    "most votes, specific genre (used)": read_works.primary_genre.fillna("unknown").value_counts(normalize=True),
}).fillna(0).sort_values("most votes, specific genre (used)", ascending=False)
genre_labels''',

r'''md:With the plain "most votes" rule, **fiction** is the label for a large share of the books our readers read; with the specific-genre rule it almost disappears and the real genres show up.

**Negative votes:** a vote count can't be below zero, but some are (for example "mystery: −1"). That would break the genre *shares* used as features in Model A (a share must be between 0 and 1), so negative votes are **clipped to 0**.''',

r'''all_works = pd.read_parquet(WORKS, columns=["work_key", *GENRES])
has_negative = (all_works[GENRES] < 0).any(axis=1)
catalog = pd.read_parquet(DATA / "catalog_s0.parquet", columns=["work_key"])

print(f"works with at least one negative genre vote: {has_negative.sum():,} ({has_negative.mean():.2%} of all works)")
print(f"  of which in the recommendable catalog:      {all_works[has_negative].work_key.isin(catalog.work_key).sum()}")
all_works[has_negative].head(3)''',

r'''md:Only 5 of them are in the catalog the models recommend from, so this is a correctness fix rather than one that moves results. (Genre is never used to build baskets; it's used in Model A's features, the genre-variety option and the analysis.)

## 8. Series: the series IDs don't group anything

In the raw data each book points to its **own** series record, so every Harry Potter volume has a *different* `series_id`, even though all those records have the same title:''',

r'''series = pd.read_parquet(META / "series.parquet")
harry_potter = series[series.series_title == "Harry Potter"]
print(f"series records titled exactly 'Harry Potter': {len(harry_potter)}")
harry_potter[["series_id", "series_title", "series_works_count"]].head(5)''',

r'''md:Matching on `series_id` therefore found almost no sequels (about 0%). The fix (made in Week 3, in `metadata.py`): identify a series by its **normalised title + the author's ID**:

    lowercase(trim(title with repeated spaces collapsed)) + "|" + author_id   ->   "harry potter|1077326"

The title brings the volumes back together, and the author keeps two different series with the same name apart. Books whose keys are *identical text* are one series.''',

r'''duck.execute(f"""
    SELECT title, series_ids AS "raw series IDs (all different)", series_keys AS "new series key (identical)"
    FROM '{WORKS}'
    WHERE title LIKE 'Harry Potter and the%' AND author_id = 1077326 AND len(series_ids) > 0
    ORDER BY pub_year
    LIMIT 5
""").df()''',

r'''md:**Limit:** it's exact text matching, so "The Hunger Games" and "Hunger Games" would still be two series.

## 9. Split the readers: training, validation, test

This was done **before any EDA**, so nothing we looked at could leak into the test set.

- **Split by reader, not by row.** Each reader's whole history goes to one side. If one person's books were split between training and testing, the model would already know their taste (leakage).
- **20% of readers → the test set**, drawn with a fixed seed. Their data sits in a sealed folder that only the `final` command can read, and it locks itself after one run (notebook 8).
- **The other 80% → 60% training / 20% validation**, re-drawn with 3 different seeds, so we can check that results don't depend on one lucky split.''',

r'''splits = pd.read_parquet(DATA / "user_split.parquet")
counts = pd.DataFrame({f"seed {s}": splits[f"role_s{s}"].value_counts() for s in (0, 1, 2)}).loc[["train", "val", "test"]]
counts.loc["total"] = counts.sum()
print("Readers per group (readers with at least one read or rated book):")
counts''',

r'''md:The test readers are the same 5,082 for every seed; only the train/validation split changes.

## 10. How evaluation readers are scored: hide 20% of their liked books

For every validation and test reader with **at least 5 liked books in the catalog**, a random 20% of their liked books are **hidden**. The model sees the other 80%, and the hidden books are what it should find. (At least 5, so there's always at least 1 to hide and 4 to show.) The split is drawn once and saved, so every model is scored on exactly the same hidden books.''',

r'''holdouts = json.loads((RESULTS / "holdouts_s0.json").read_text())
pd.DataFrame({group: holdouts[group] for group in ["val", "test"]}).rename(index={
    "candidate_users": "readers with any liked catalog book",
    "eligible_users": "readers with 5+ (scored)",
    "observed_items": "liked books shown to the model",
    "hidden_items": "liked books hidden (the target)",
})''',

r'''md:## Summary

| Step | Rule | Why |
|---|---|---|
| ID map | every join goes through `book_id_map` | the file's `book_id` is a row index; a direct join silently gives wrong titles |
| Editions → works | replace each edition with its work | otherwise each edition of the same book counts as a different book |
| Duplicates | one row per (reader, work): read if any edition was read, highest rating | a basket is a set; 35,448 pairs merged |
| Rating 0 | missing, not zero stars | 220,045 read-but-unrated books would otherwise become strong dislikes |
| Shelved only | dropped from baskets, kept for the want-to-read test | intent, not reading: 6.73 M → 3.38 M rows; 2.20 M liked |
| Genre | most-voted *specific* genre; negative votes clipped to 0 | "fiction" is on everything; 12,917 works had impossible negative counts |
| Series | normalised title + author ID | raw series IDs differ for every volume |
| Split | by reader: 20% sealed test; 60/20 train/validation over 3 seeds | no reader's taste leaks between sides |
| Hold-out | hide 20% of liked books of readers with 5+ | every model faces the same hidden books |''',
]
