CELLS = [
r'''md:# 3. Exploratory data analysis

**Only training readers of seed 0 are used here.** Validation and test readers stay unseen, so nothing learned from looking at the data can leak into the scores.

Each section asks one question, and each answer led to a decision used in the models:

| Question | Decision it led to |
|---|---|
| 1. What do the ratings look like? | "liked" = 4 or 5 stars |
| 2. How big are the baskets? | cap baskets at the 99th percentile |
| 3. How concentrated is popularity? | popularity is the baseline to beat |
| 4. How many books can we recommend? | only books liked by at least 5 training readers |
| 5. Do readers rate on the same scale? | Model A needs a per-reader bias |
| 6. How much of reading is series? | report results with and without sequels |''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *

from gmba.config import load_config, connect, META
from gmba.split import roles

config = load_config("sample")
duck = connect(config)

# Make a table "train" that holds only the training readers' cleaned rows (seed 0)
duck.register("reader_roles", roles(config, 0))
duck.execute(f"""
    CREATE TEMP VIEW train AS
    SELECT uw.*
    FROM '{DATA / "user_work.parquet"}' AS uw
    JOIN reader_roles USING (user_id)
    WHERE reader_roles.role = 'train'
""")
print(f"training readers: {duck.execute('SELECT count(DISTINCT user_id) FROM train').fetchone()[0]:,}")''',

r'''md:## 1. What do the ratings look like?''',

r'''ratings = duck.execute("""
    SELECT rating, count(*) AS books
    FROM train
    WHERE is_read = 1
    GROUP BY rating
    ORDER BY rating
""").df()
ratings["share"] = ratings.books / ratings.books.sum()
ratings["rating"] = ratings.rating.astype(str).replace({"0": "not rated"})

bar_chart(ratings.rating, ratings.share, "Ratings of books read by training readers", "share of read books",
          colors=[GREY] + [BLUE] * 5, number_format="{:.0%}")''',

r'''md:Ratings are **skewed high**: 4 and 5 stars are about two thirds of all read books, and 1–2 stars are under 10%. People mostly finish and rate books they chose because they expected to like them.

**Decision: "liked" = 4 or 5 stars.** That splits rated books into a large *liked* group and a smaller *not liked* group (3 stars and below). The baskets for Model B version 1 are each reader's liked books.

## 2. How big are the baskets?''',

r'''# Number of liked books per reader = the size of each reader's basket
basket_sizes = duck.execute("""
    SELECT user_id, count(*) AS liked_books
    FROM train
    WHERE is_read = 1 AND rating >= 4
    GROUP BY user_id
""").df().liked_books

print(f"readers with at least one liked book: {len(basket_sizes):,}")
basket_sizes.describe(percentiles=[0.5, 0.9, 0.99]).to_frame("liked books per reader")''',

r'''md:A typical reader likes about 41 books, but the largest basket has over 7,000. Association rules count **book pairs** inside each basket, and a basket of *n* books contains *n × (n − 1) / 2* pairs:''',

r'''for n in [10, 41, 733, 7221]:
    print(f"a basket of {n:>5,} books contains {n * (n - 1) // 2:>12,} pairs")''',

r'''# How many of ALL pairs come from the 1% of readers with the biggest baskets?
pairs = basket_sizes.astype(float) * (basket_sizes - 1) / 2
p99 = basket_sizes.quantile(0.99)
biggest_1_percent = basket_sizes >= p99

print(f"99th percentile of basket size: {p99:.0f} books")
print(f"share of all book pairs that come from the top 1% of readers: {pairs[biggest_1_percent].sum() / pairs.sum():.0%}")''',

r'''sorted_sizes = np.sort(basket_sizes.to_numpy())
share_at_least = 1 - np.arange(len(sorted_sizes)) / len(sorted_sizes)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.loglog(sorted_sizes, share_at_least, color=BLUE)
ax.axvline(p99, color=ORANGE, linestyle="--")
ax.text(p99 * 1.1, 0.3, f"cap = {p99:.0f}", color=ORANGE)
ax.set(title="Basket sizes: a few readers have huge baskets", xlabel="liked books per reader (log scale)",
       ylabel="share of readers with at least x (log)")
plt.show()''',

r'''md:**1% of readers produce about half of all book pairs.** Without a cap, the rules would mostly describe what these few heavy readers do.

**Decision: cap baskets at the 99th percentile (733 books).** A reader with more liked books than that keeps a random 733 of them. Only 1% of readers are affected, and no reader is removed.

## 3. How concentrated is popularity?''',

r'''# Number of training readers who liked each book, most liked first
likes_per_book = duck.execute("""
    SELECT work_key, count(*) AS readers
    FROM train
    WHERE is_read = 1 AND rating >= 4
    GROUP BY work_key
""").df().readers.sort_values(ascending=False).to_numpy()

cumulative_share = np.cumsum(likes_per_book) / likes_per_book.sum()
n_books = len(likes_per_book)


def gini(values):
    """0 = every book liked equally often, 1 = all likes go to one book."""
    values = np.sort(values)
    n = len(values)
    return (2 * np.arange(1, n + 1) - n - 1).dot(values) / (n * values.sum())


print(f"books liked by at least one training reader: {n_books:,}")
print(f"the top 1% of books get {cumulative_share[n_books // 100 - 1]:.0%} of all likes")
print(f"the top 10% of books get {cumulative_share[n_books // 10 - 1]:.0%} of all likes")
print(f"books liked by only ONE reader: {(likes_per_book == 1).mean():.0%}")
print(f"Gini coefficient: {gini(likes_per_book):.2f}")''',

r'''fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(np.arange(1, n_books + 1) / n_books * 100, cumulative_share * 100, color=BLUE, label="actual")
ax.plot([0, 100], [0, 100], color=GREY, label="if every book were equally liked")
ax.set(title="A few books get most of the likes", xlabel="% of books (most liked first)", ylabel="% of all likes")
ax.legend()
plt.show()''',

r'''md:Likes are very concentrated (Gini 0.73). So "recommend the most popular books" is a **strong, simple baseline**: every model has to beat it, and it is the grey bar in every results chart.

## 4. How many books can we recommend?

57% of liked books were liked by only one training reader. A model can't learn anything about a book from a single reader, and rules need a book to appear in many baskets. So the models only recommend books liked by at least *m* training readers. Choosing *m* is a trade-off:''',

r'''thresholds = [2, 5, 10, 20, 50, 100]
catalog_options = pd.DataFrame({
    "books kept": [(likes_per_book >= m).sum() for m in thresholds],
    "share of all likes kept": [likes_per_book[likes_per_book >= m].sum() / likes_per_book.sum() for m in thresholds],
}, index=[f"liked by {m}+ readers" for m in thresholds])
catalog_options''',

r'''md:**Decision: m = 5.** It keeps **38,744 books** (16% of them) but **76% of all likes**, because the books it drops are the rarely liked ones. Going to m = 10 would halve the catalog and lose another 10% of likes.

## 5. Do readers rate on the same scale?''',

r'''# Average rating of each reader with at least 10 rated books
reader_means = duck.execute("""
    SELECT user_id, avg(rating) AS mean_rating
    FROM train
    WHERE rating > 0
    GROUP BY user_id
    HAVING count(*) >= 10
""").df().mean_rating

print(f"readers with 10+ ratings: {len(reader_means):,}")
print(f"readers who average 4.5 stars or more: {(reader_means >= 4.5).mean():.0%}")
print(f"readers who average 3.5 stars or less: {(reader_means <= 3.5).mean():.0%}")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(reader_means, bins=40, color=BLUE)
ax.set(title="Each reader's average rating", xlabel="average stars given", ylabel="readers")
plt.show()''',

r'''md:Readers use the scale differently: for some, 4 stars is a *bad* book; for others it's a great one. **Decision:** Model A starts from a **bias model**, which learns each reader's and each book's offset from the overall average before anything else (notebook 6).

## 6. How much of reading is series?''',

r'''liked_with_info = duck.execute(f"""
    SELECT w.in_series, w.primary_genre
    FROM train
    JOIN '{META / "works_meta.parquet"}' AS w USING (work_key)
    WHERE train.is_read = 1 AND train.rating >= 4
""").df()

print(f"liked books that are part of a series: {liked_with_info.in_series.mean():.0%}")
genre_share = liked_with_info.primary_genre.fillna("unknown").value_counts(normalize=True)
bar_chart(genre_share.index[::-1], genre_share.values[::-1], "Liked books by genre", "share of liked books",
          number_format="{:.0%}")''',

r'''md:**57% of liked books are in a series.** Recommending book 2 to someone who liked book 1 is easy and correct, but it isn't much of a discovery. **Decision:** report every Model B result both with and without sequels (notebooks 5 and 8).

Genres are spread out (fantasy is the largest at 28%), and most readers like books from several genres, so the models aren't split by genre.

## Summary

| Finding | Number | Decision |
|---|---|---|
| Ratings skew high | about two thirds of read books are 4–5 stars | "liked" = 4 or 5 stars |
| Basket sizes are heavy-tailed | median 41, max 7,221; top 1% of readers make 52% of pairs | cap baskets at the 99th percentile (733) |
| Popularity is concentrated | Gini 0.73; top 10% of books get 70% of likes | popularity is the baseline to beat |
| Most books are rarely liked | 57% liked by one reader | catalog = books liked by 5+ readers: 38,744 books, 76% of likes |
| Readers rate differently | 18% average 4.5+, 11% average 3.5 or less | per-reader bias in Model A |
| Series are common | 57% of liked books | report results with and without sequels |''',
]
