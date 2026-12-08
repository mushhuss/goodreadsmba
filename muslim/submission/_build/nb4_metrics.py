CELLS = [
r'''md:# 4. How the models are scored

Each metric below is worked out on a **tiny made-up example**, so you can check the arithmetic by hand. The top-10 metrics use the project's own code (`src/gmba/evaluate/metrics.py`), the same function that scored every model.

| Model | Question | Main metric | Also reported |
|---|---|---|---|
| **A**: star rating | How many stars will this reader give this book? | **RMSE** | MAE, AUC |
| **B**: top 10 | Which 10 books should this reader read next? | **Recall@10** | Hit@10, NDCG@10, coverage, want-to-read hit |''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *

from sklearn.metrics import roc_auc_score
from gmba.evaluate.metrics import user_metrics, catalog_coverage''',

r'''md:## Part 1: Model A (star ratings)

Model A predicts a number of stars for books whose rating we hid. We compare the predictions with the real ratings.''',

r'''# A made-up example: 5 hidden ratings and the model's predictions
example = pd.DataFrame({
    "book": ["Book 1", "Book 2", "Book 3", "Book 4", "Book 5"],
    "real stars": [5, 4, 3, 5, 2],
    "predicted stars": [4.6, 4.1, 3.8, 3.4, 3.5],
})
example["error"] = example["predicted stars"] - example["real stars"]
example''',

r'''md:### MAE: mean absolute error
The average size of the miss, in stars. *"On average the prediction is off by this many stars."*''',

r'''mae = example.error.abs().mean()
print(f"MAE = average of |error| = {mae:.2f} stars")''',

r'''md:### RMSE: root mean squared error (the main Model A metric)
Square each error, average them, then take the square root. Squaring makes **big misses count much more** than small ones: predicting 3.5 for a 2-star book (off by 1.5) costs 2.25, while being off by 0.5 three times costs only 0.75. RMSE is the standard metric for rating prediction, so we can compare with other work.''',

r'''rmse = np.sqrt((example.error ** 2).mean())
print(f"RMSE = sqrt(average of error squared) = {rmse:.2f} stars")
print("RMSE is always at least as large as MAE; the gap grows when there are a few large misses.")''',

r'''md:**What to compare it with:** predicting the overall average rating for every book gives RMSE 0.98 on our data (notebook 6). Every model has to beat that.

### AUC: does it rank liked books above not-liked ones?
A reader mostly cares whether they'll *like* a book (4–5 stars), not whether it's 4.2 or 4.4. AUC answers: *pick one liked book and one not-liked book at random; how often does the model give the liked one the higher score?* 0.5 is a coin flip, 1.0 is perfect.''',

r'''example["liked (4+ stars)"] = (example["real stars"] >= 4).astype(int)
auc = roc_auc_score(example["liked (4+ stars)"], example["predicted stars"])
print(f"AUC = {auc:.2f}")

# The same thing by hand: compare every (liked, not liked) pair of books
liked = example[example["liked (4+ stars)"] == 1]["predicted stars"]
not_liked = example[example["liked (4+ stars)"] == 0]["predicted stars"]
pairs_right = sum(l > n for l in liked for n in not_liked)
print(f"by hand: {pairs_right} of {len(liked) * len(not_liked)} pairs ranked the right way")''',

r'''md:## Part 2: Model B (top-10 lists)

For every evaluation reader, 20% of their liked books are hidden (notebook 2). The model sees the rest and returns 10 books. A hidden book that shows up in the 10 is a **hit**.''',

r'''# A made-up reader with 4 hidden liked books (books are just numbers here)
hidden = np.array([12, 40, 77, 90])

# The model's top 10, best first. Books 40 and 90 are hits (positions 2 and 7).
top_10 = np.array([5, 40, 8, 13, 21, 33, 90, 64, 2, 11])

scores = user_metrics(top_10, hidden, k=10)
pd.Series(scores, name="this reader").to_frame()''',

r'''md:### Recall@10 (the main Model B metric)
*Of the hidden books this reader could have been shown, what share did we find?*

    Recall@10 = hits / min(10, number of hidden books) = 2 / min(10, 4) = 0.50

**Why `min(10, hidden)`?** A reader with 30 hidden books can get at most 10 of them in a list of 10. Dividing by 30 would cap their recall at 0.33 even for a perfect list. With the `min`, 1.0 is always reachable. (`recall_raw` above is the version without the `min`.)

### Hit@10
*Did the list contain at least one hidden book?* 1 or 0 for each reader. Averaged over readers, it's the share of readers who got something useful.

### Precision@10
*Of the 10 books shown, what share were hidden books?* = 2 / 10 = 0.20. **We don't use it as a main metric:** a reader with only 1 hidden book can score at most 0.1, so it mostly measures how many books were hidden, not how good the list is.

### NDCG@10: are the hits near the top?
Recall doesn't care whether a hit is in position 1 or 10. NDCG gives each hit a weight that falls with its position (1 / log₂(position + 1)), then divides by the best score possible:''',

r'''positions = np.arange(1, 11)
weight = 1 / np.log2(positions + 1)
is_hit = np.isin(top_10, hidden)

dcg = weight[is_hit].sum()               # what this list earned
ideal = weight[:min(10, len(hidden))].sum()   # best possible: all 4 hidden books in positions 1-4
print(f"position weights: {np.round(weight, 2)}")
print(f"DCG = {dcg:.3f},  best possible = {ideal:.3f},  NDCG = {dcg / ideal:.3f}")

# Moving the same two hits to the top raises NDCG, while Recall stays 0.50
better_order = np.array([40, 90, 5, 8, 13, 21, 33, 64, 2, 11])
print(f"same hits at positions 1 and 2: NDCG = {user_metrics(better_order, hidden, 10)['ndcg']:.3f}")''',

r'''md:### Averaging over readers
Every metric is computed **per reader, then averaged**, so each reader counts equally whether they read 10 books or 1,000.''',

r'''readers = {
    "reader A": (np.array([12, 40, 77, 90]), top_10),           # 2 hits of 4
    "reader B": (np.array([3]), np.array([3, 1, 4, 5, 9, 26, 53, 58, 97, 93])),   # 1 hit of 1
    "reader C": (np.array([100, 101, 102]), np.arange(1, 11)),  # no hits
}
per_reader = pd.DataFrame({name: user_metrics(recs, hid, 10) for name, (hid, recs) in readers.items()}).T
per_reader.loc["AVERAGE (what we report)"] = per_reader.mean()
per_reader[["hits", "recall", "hit", "ndcg"]]''',

r'''md:### Coverage
*What share of the catalog shows up in anyone's top 10?* A model that recommends the same 10 bestsellers to everyone has very low coverage, even if its recall is decent.''',

r'''catalog_size = 200   # pretend the catalog has 200 books
all_lists = np.stack([recs for _, recs in readers.values()])
print(f"distinct books recommended: {len(np.unique(all_lists))} of {catalog_size}")
print(f"coverage = {catalog_coverage(all_lists, catalog_size):.2f}")''',

r'''md:### Want-to-read hit@10: a second, independent check
Shelved-only books (the reader's *want to read* list) were **never** used for training or for the hidden books. So: *does the top 10 contain at least one book the reader already planned to read?* If a model is good, it should also find these, without ever having been told about them.

### Bootstrap 95% interval: is a difference real?
Scores are averages over a few thousand readers, so they'd change a bit with different readers. To get a range, we **resample the readers with replacement** many times and recompute the average each time. The middle 95% of those averages is the interval. To compare two models, we do the same on the **per-reader difference** (a *paired* bootstrap). If the interval doesn't include 0, the gain is real.''',

r'''rng = np.random.default_rng(0)

# Made-up per-reader recall for 500 readers: model vs popularity on the SAME readers
popularity_recall = rng.binomial(10, 0.10, 500) / 10
model_recall = np.clip(popularity_recall + rng.normal(0.2, 0.25, 500), 0, 1)
difference = model_recall - popularity_recall

resampled_means = [rng.choice(difference, size=len(difference), replace=True).mean() for _ in range(1000)]
low, high = np.percentile(resampled_means, [2.5, 97.5])
print(f"average gain {difference.mean():.3f}, 95% interval [{low:.3f}, {high:.3f}]  ->  interval excludes 0: {low > 0}")''',

r'''md:## What *didn't* make sense to use

| Metric | Why not |
|---|---|
| **Accuracy** (exact star right?) | Ratings are close calls: predicting 4.4 for a 5 isn't "wrong" the way predicting 2 is. RMSE and MAE measure *how far* off. |
| **Precision@10** as the main metric | Its maximum depends on how many books were hidden (a reader with 1 hidden book can't score above 0.1). |
| **Rule confidence / lift** as a model score | They describe one rule, not whether the recommendations help a reader. A rule can have huge lift but apply to 15 readers. We used them to *build* lists, and recall to *judge* them. |
| **Raw recall (÷ hidden)** | Heavy readers can't reach 1.0, so it mixes list quality with basket size. |

## Disclaimer: what offline scores can and can't tell us

- **They're a lower bound.** A recommended book that the reader hasn't read yet counts as a miss, even if they'd love it. We only know about books they already read.
- **Popular books are easier to "hit"**, because they're more likely to be among the hidden ones. That's why coverage and the popularity baseline are always reported alongside recall.
- **Hiding a random 20% ignores time.** A real recommender predicts the *next* book; we predict *any* hidden book, so sequels before and after the hidden one both help.
- **Settings were chosen on val-tune readers and reported on val-report readers.** The sealed test (notebook 8) was opened once at the end, to check that the reported numbers weren't inflated by tuning.''',
]
