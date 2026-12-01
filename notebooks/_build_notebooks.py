"""Generate the three course notebooks from this script (run from the repo root):

    python notebooks/_build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb

Keeping the source here means the notebooks can be regenerated after a pipeline re-run.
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
from gmba import viz                      # shared report style (colours, fonts)
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams["figure.dpi"] = 100
from gmba.config import load_config, connect, META

cfg = load_config("sample")               # 3 % user sample, seed 0
P = cfg["paths"].processed                # data/processed/sample
RES = ROOT / "docs" / "results" / "sample"
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 160)
C = viz.SERIES'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "gmba", "display_name": "Python (gmba)", "language": "python"}
    n.metadata["language_info"] = {"name": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
               for c in cells]
    return n


# =============================================================================================
W12 = [
'''md:# Weeks 1–2: Data, cleaning, EDA and baselines

This notebook works directly on the data. Every chart below is computed from the processed parquet files, not loaded from a picture.

- **Data:** the UCSD Goodreads Book Graph (228 M user–book interactions). This notebook uses the **3 % user sample** (≈ 26 k readers, 6.8 M raw rows), which is the same profile used for every result in `docs/`.
- **How each section works:** a question → the code and chart → what we found → **what we decided because of it**.
- **Full write-up:** [`docs/WEEK1_WEEK2.md`](../docs/WEEK1_WEEK2.md).
- **Recompute the data:** `python -m gmba --profile sample ingest metadata inspect preprocess split eda x0`.''',
SETUP,
'''md:## 1. What is in the raw interactions file?

Each row is a (user, book) pair with `is_read`, `rating` (0–5) and `is_reviewed`. Before cleaning anything, we checked the file was valid and looked at what the rows actually mean.''',
'''insp = json.loads((RES / "inspection.json").read_text())
print({k: insp[k] for k in ["rows", "users", "books", "null_cells", "rating_out_of_range",
                            "duplicate_user_book_pairs", "interaction_books_missing_from_map"]})
st = pd.Series(insp["status_counts"])
labels = {"is_read=0_rating=0": "shelved only\\n(want to read)", "is_read=1_rating=0": "read,\\nunrated"}
labels.update({f"is_read=1_rating={r}": f"read,\\n{r}★" for r in range(1, 6)})
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar([labels[k] for k in st.index], st / st.sum() * 100, color=[C[1]] + [C[0]] * 6, width=0.6)
ax.set(title="What a row means (raw 3 % sample)", ylabel="% of raw rows")
plt.show()''',
'''md:**What we found:** the file is clean in the technical sense: no nulls, no out-of-range ratings, no duplicate pairs, and every book maps to metadata. But **half the rows (50 %) are "shelved only"**: the reader put the book on a *want-to-read* list and never read or rated it. Another ≈ 3 % are read but unrated, stored as rating = 0.

**Decisions:**
- **C5:** drop shelved-only rows from the "what you read" data. They show intent, not taste.
- **C4:** treat rating 0 as *missing*, never as a dislike.
- **Later (Weeks 3–4):** we kept the shelved-only rows separately as the **want-to-read (TBR) shelf**, because the professor asked us to predict what readers *want to read*.''',
'''md:## 2. Cleaning funnel

The full table of cleaning steps C1–C9 (ID mapping, merging editions into works, de-duplication, rating semantics) is in the [Weeks 1–2 report](../docs/WEEK1_WEEK2.md#6-cleaning-what-we-changed-about-the-data). The counts below come from `preprocess.json`.''',
'''pre = json.loads((RES / "preprocess.json").read_text())
steps = pd.Series({"raw rows": pre["raw_rows"],
                   "one row per\\n(user, work)": pre["user_work_pairs_all"],
                   "read or rated\\n(shelved-only dropped)": pre["user_work_rows_read_or_rated"],
                   "liked (≥ 4★)": pre["positives_rating_ge_4"]})
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(steps.index[::-1], steps.values[::-1] / 1e6, color=C[0], height=0.55)
for i, v in enumerate(steps.values[::-1]):
    ax.text(v / 1e6 + 0.05, i, f"{v/1e6:.2f} M", va="center", fontsize=9)
ax.set(title="Cleaning funnel", xlabel="rows (millions)")
plt.show()
pd.Series(pre)''',
'''md:**Merging editions (C2/C3):** 35,448 user–work pairs came from the same reader logging several editions of one book. 4,617 of those (0.14 %) had conflicting ratings, and we kept the highest.

From here on, everything uses **seed-0 training users only**. Validation and test users stay unseen during EDA, so nothing we learn here leaks into evaluation.''',
'''import duckdb
con = duckdb.connect()   # gmba.config.connect disables a progress bar, which needs ipywidgets in Jupyter
con.execute(f"""CREATE TEMP VIEW roles AS SELECT user_id, role_s0 AS role FROM '{P / "user_split.parquet"}'""")
con.execute(f"""CREATE TEMP VIEW tr AS SELECT uw.* FROM '{P / "user_work.parquet"}' uw
                JOIN roles r USING (user_id) WHERE r.role = 'train'""")
con.execute(f"CREATE TEMP VIEW wm AS SELECT * FROM '{META / 'works_meta.parquet'}'")
con.sql("SELECT role, count(*) AS users FROM roles GROUP BY 1 ORDER BY 2 DESC").df()''',
'''md:## 3. EDA

### E1. Is "rated ≥ 4★" a sensible definition of *liked*?''',
'''rd = con.sql("SELECT rating, count(*) n FROM tr WHERE is_read = 1 GROUP BY 1 ORDER BY 1").df()
rd["share"] = rd.n / rd.n.sum()
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.bar(rd.rating.astype(str).replace({"0": "unrated"}), rd.share * 100, color=C[0], width=0.6)
ax.set(title="Ratings of read books (train users)", xlabel="rating", ylabel="% of read books")
plt.show()
rd''',
'''md:**Found:** ratings skew high. About 65 % are 4★ or 5★, only ≈ 8 % are 1–2★, and 3★ ("it was ok") is about 21 %.
**Decision:** *liked* = rating ≥ 4. This keeps the clearly positive reads and treats 3★ as not liked.

### E2. Do a few heavy readers dominate?

A reader with *n* liked books contributes *n(n−1)/2* book pairs to association-rule mining, so a few heavy readers could dictate the rules.''',
'''bs = con.sql("SELECT user_id, count(*) n FROM tr WHERE is_read = 1 AND rating >= 4 GROUP BY 1").df().n.to_numpy()
q = np.quantile(bs, [0.5, 0.9, 0.99])
pairs = bs.astype(float) * (bs - 1) / 2
top1 = bs >= q[2]
xs = np.sort(bs)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.loglog(xs, 1 - np.arange(len(xs)) / len(xs), color=C[0])
ax.axvline(q[2], color=viz.INK2, lw=1, ls="--"); ax.text(q[2] * 1.1, 0.3, f"P99 = {q[2]:.0f}", color=viz.INK2)
ax.set(title="Liked books per reader: heavy tail", xlabel="liked books per user (log)", ylabel="share of users ≥ x (log)")
plt.show()
print(f"median {q[0]:.0f}, P90 {q[1]:.0f}, P99 {q[2]:.0f}, max {bs.max()}")
print(f"top 1 % of users -> {pairs[top1].sum() / pairs.sum():.0%} of all book pairs, {bs[top1].sum() / bs.sum():.0%} of liked books")''',
'''md:**Found:** the median reader has 41 liked books, the 99th percentile 733, and the maximum is over 7,000. **The top 1 % of readers produce about half of all book pairs.**
**Decision:** cap each basket at the 99th percentile *for mining only*. We sample the reader's books down rather than deleting the reader (outlier treatment).

### E3. How concentrated is liking? (Lorenz curve)''',
'''pop = con.sql("SELECT work_key, count(*) n FROM tr WHERE is_read = 1 AND rating >= 4 GROUP BY 1").df().n.to_numpy()
ps = np.sort(pop)[::-1]; cum = np.cumsum(ps) / ps.sum()
xs_ = np.sort(pop.astype(float)); n = len(xs_)
gini = (2 * np.arange(1, n + 1) - n - 1).dot(xs_) / (n * xs_.sum())
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(np.arange(1, len(ps) + 1) / len(ps) * 100, cum * 100, color=C[0])
ax.plot([0, 100], [0, 100], color=viz.GRID, lw=1)
ax.set(title=f"Liking concentrates on few books (Gini {gini:.2f})", xlabel="% of books (most liked first)",
       ylabel="% of all 'liked' ratings")
plt.show()
print(f"top 1 % of books: {cum[len(ps)//100 - 1]:.0%} of likes;  top 10 %: {cum[len(ps)//10 - 1]:.0%};  "
      f"books liked by exactly one person: {(ps == 1).mean():.0%}")''',
'''md:**Found:** Gini ≈ 0.73. The top 1 % of books collect ≈ 40 % of all likes, and **57 % of books are liked by only one person**.
**Decisions:** popularity is the obvious single-feature baseline. Most books can never be "frequent", so we need a catalog threshold (E4). Evaluation must report popular vs. niche hits separately.

### E4. Where do we cut rare books?''',
'''grid = [2, 5, 10, 20, 50, 100, 200, 500]
sens = pd.DataFrame({"min_users": grid,
                     "catalog_size": [(ps >= m).sum() for m in grid],
                     "share_of_likes_kept": [ps[ps >= m].sum() / ps.sum() for m in grid]})
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogx(sens.min_users, sens.share_of_likes_kept * 100, marker="o", color=C[0])
for _, r in sens.iterrows():
    ax.annotate(f"{int(r.catalog_size):,}", (r.min_users, r.share_of_likes_kept * 100), textcoords="offset points",
                xytext=(0, 6), ha="center", fontsize=7, color=viz.INK2)
ax.axvline(cfg["catalog"]["min_pos_users"], color=viz.INK2, lw=1, ls="--")
ax.set(title="Catalog threshold: likes kept vs catalog size (labels)", xlabel="minimum users who liked the book (log)",
       ylabel="% of likes kept")
plt.show()
sens''',
'''md:**Found:** there is no natural "knee". A threshold of ≥ 5 users keeps 76 % of likes with ≈ 38.7 k books.
**Decision:** catalog = books liked by ≥ 5 training users on the 3 % sample (roughly ≥ 50 at full scale). That is the dashed line.

### E5. Does merging editions into works matter?''',
'''ed = con.sql("""SELECT w.n_editions, count(*) n FROM tr JOIN wm w USING (work_key) WHERE tr.is_read = 1 GROUP BY 1""").df()
multi = ed[ed.n_editions > 1].n.sum() / ed.n.sum()
ed = ed.sort_values("n_editions"); wmed = ed.n_editions[ed.n.cumsum() >= ed.n.sum() / 2].iloc[0]
print(f"reads of books with several editions: {multi:.0%};  read-weighted median editions per book: {wmed}")''',
'''md:**Found:** about 88 % of reads are of books that exist in several editions.
**Decision:** merging editions into works (C2) is essential. Without it, one book's popularity is split across its paperback, Kindle and translated editions.

### E6–E8. Genres and series''',
'''meta = con.sql("""SELECT w.primary_genre, w.in_series, w.language_code, count(*) n
                  FROM tr JOIN wm w USING (work_key) WHERE tr.is_read = 1 AND tr.rating >= 4 GROUP BY ALL""").df()
g = meta.groupby("primary_genre").n.sum().sort_values(); g = g / g.sum()
gpu = con.sql("""SELECT user_id, count(DISTINCT w.primary_genre) g FROM tr JOIN wm w USING (work_key)
                 WHERE tr.is_read = 1 AND tr.rating >= 4 AND w.primary_genre <> 'unknown'
                 GROUP BY 1 HAVING count(*) >= 10""").df()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].barh(g.index, g * 100, color=C[0], height=0.6); axs[0].set(title="E6. Liked books by primary genre", xlabel="%")
vc = gpu.g.value_counts().sort_index()
axs[1].bar(vc.index.astype(str), vc / vc.sum() * 100, color=C[0], width=0.6)
axs[1].set(title="E7. Distinct genres per reader (≥10 liked)", xlabel="genres", ylabel="% of readers")
plt.tight_layout(); plt.show()
print(f"E7 median genres per reader: {gpu.g.median():.0f};  share with ≥3 genres: {(gpu.g >= 3).mean():.0%}")
print(f"E8 share of liked books that are in a series: {meta[meta.in_series].n.sum() / meta.n.sum():.0%}")''',
'''md:**Found:**
- Fantasy is the largest genre (≈ 28 %) and romance is next (≈ 17 %).
- The median reader spans **7 genres**, and ≈ 96 % span 3 or more.
- **57 % of liked books are in a series.**

**Decisions:**
- **Mine all genres together.** Splitting by genre would throw away the cross-genre patterns readers actually show.
- Expect many obvious "Book 1 → Book 2" rules, so measure the **sequel share** of every recommendation list.

### E9. Do readers use the star scale differently?''',
'''um = con.sql("SELECT user_id, avg(rating) m, count(*) n FROM tr WHERE rating > 0 GROUP BY 1 HAVING n >= 10").df()
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(um.m, bins=40, color=C[0])
ax.set(title="Each reader's average rating (≥10 ratings)", xlabel="user's mean rating", ylabel="users")
plt.show()
print(f"median {um.m.median():.2f};  mean ≥ 4.5: {(um.m >= 4.5).mean():.0%};  mean ≤ 3.5: {(um.m <= 3.5).mean():.0%}")''',
'''md:**Found:** the median reader averages ≈ 4.05★. But 18 % of readers average 4.5★ or more, so a 4★ from them is lukewarm, while 11 % average 3.5★ or less.
**Decisions:** in Week 2 we tested a per-user normalised basket, which turned out *worse*. In Week 3 this became the **user-bias term** in Model A, and it is one of the largest single improvements (see notebook 02).

### E10–E11. Sparsity, support levels, language''',
'''n_b = len(bs)
sup = pd.Series({s: int((pop >= np.ceil(s * n_b)).sum()) for s in cfg["mining"]["supports"]}, name="frequent_books")
print(f"user x book matrix density: {bs.sum() / (n_b * len(ps)):.4%}  (i.e. {1 - bs.sum() / (n_b * len(ps)):.2%} empty)")
lang = meta.groupby(meta.language_code.fillna("missing")).n.sum().sort_values(ascending=False)
print("language share of likes:", (lang.head(6) / lang.sum()).round(3).to_dict())
sup.rename_axis("min support").to_frame()''',
'''md:**Found:** the matrix is **99.96 % empty**. Only a few hundred to a few thousand books clear the support levels we could mine. The data is ≈ 87 % English variants.
**Decision:** use a support grid from 2 % down to 0.1 %. Below that, itemset counts explode.

## 4. Baselines (Week 2)

The rubric's sequence is random → single best feature → simplest "version 1". These numbers come from the experiment run (`x0`) and are averaged over three train/validation splits.''',
'''x0 = pd.read_csv(RES / "x0_baselines_summary.csv", header=[0, 1], index_col=[0, 1, 2])
x0 = x0.xs("pure", level="lists")
tab = pd.DataFrame({"train recall@10": x0.xs("trainsample", level="split")[("recall@10", "mean")],
                    "val recall@10": x0.xs("val", level="split")[("recall@10", "mean")],
                    "val ± sd": x0.xs("val", level="split")[("recall@10", "std")],
                    "val hit@10": x0.xs("val", level="split")[("hit@10", "mean")],
                    "val coverage": x0.xs("val", level="split")[("coverage", "mean")]})
names = {"R0_random": "R0 Random", "R1_popularity": "R1 Popularity", "R2_cooccur": "R2 Co-occurrence",
         "V1_rules_conf_a1": "V1 Association rules"}
tab = tab.rename(index=names)
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(tab)); w = 0.38
ax.bar(x - w/2, tab["train recall@10"], w, color=C[1], label="train users")
ax.bar(x + w/2, tab["val recall@10"], w, yerr=tab["val ± sd"], color=C[0], label="validation users")
ax.set_xticks(x, tab.index); ax.set(title="Baselines: share of hidden liked books found in top 10", ylabel="recall@10")
ax.legend(); plt.show()
tab''',
'''md:**What the baselines tell us:**
- **Random ≈ 0.** With ≈ 39 k books, guessing is hopeless, so anything above it is real signal.
- **Popularity is ≈ 200× random,** but it gives everyone the same few dozen books (coverage 0.09 %).
- **The simplest association rules beat popularity by ≈ 2.8×.** The split-to-split spread (± 0.007) is tiny next to that gap.
- **Train–validation gap:** small for the rules, larger for unthresholded co-occurrence. The support threshold acts as regularisation.

→ Notebook **02** builds Model A (rating prediction) and notebook **03** builds Model B (top-N recommendation) on top of this.''',
]

# =============================================================================================
W3 = [
'''md:# Week 3: Model A, "How much would I like this book?"

**What the product does:** a reader uploads their Goodreads history (ratings), picks a book they are thinking of reading next, and gets back **predicted stars**, a **probability they'll like it (≥ 4★)**, and the most similar book they already rated as the reason.

**How it's evaluated (professor's suggestion):** for each validation reader we hide 20 % of their *rated* books, good and bad, and predict those ratings from the rest. The model never sees these readers during training.

This notebook covers:
1. The new data sources we integrated.
2. The engineered features, explored against the target.
3. **Retraining the final model live** to show it reproduces the reported numbers.
4. All model variants compared (from the saved run).
5. The want-to-read test.

Full write-up: [`docs/WEEK3.md`](../docs/WEEK3.md). Recompute: `python -m gmba --profile sample w34data w3`.''',
SETUP,
'''from gmba.w34.data import Prep
from gmba.w34 import rating as R
prep = Prep(cfg, 0)
d = json.loads((RES / "w34_data_s0.json").read_text())
print("user groups:", d["groups"])
print("hidden ratings to predict:", d["rating_holdout_hidden"], "from", d["rating_holdout_users"], "validation readers")
pd.Series(d["hidden_rating_dist"], name="share of hidden ratings")''',
'''md:**Why four user groups?**
- **fit:** used to learn the base models (bias, kNN, matrix factorisation, content).
- **stack:** 3,000 readers never seen by the base models. The combining model is trained on their predictions, which prevents the leakage you'd get from training on fitted values.
- **val_tune:** every hyperparameter choice is made here.
- **val_report:** every number we report comes from here, so the reported numbers are not tuned on.

## 1. Data integration: two new sources from the raw JSON

1. **Goodreads-wide rating statistics** for each work: the average rating, the number of ratings, and the share of 5★ and 1–2★ ratings across *all* Goodreads users, not just our sample.
2. **Shelf tags and descriptions** for each book: the free-text shelves users put it on ("dystopian", "made-me-cry", …), used to build content embeddings.''',
'''gr = pd.read_parquet(META / "works_gr_ratings.parquet")
cat = prep.cat[["work_key", "item_idx", "title"]]
fh = prep.fit_hist[prep.fit_hist.rating > 0]
bm = fh.groupby("item_idx").rating.agg(["mean", "count"]).reset_index()
m = cat.merge(gr, on="work_key").merge(bm, on="item_idx")
m = m[m["count"] >= 20]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
sc = axs[0].scatter(m.gr_avg, m["mean"], s=4, c=np.log10(m.gr_ratings_count), cmap="Blues", alpha=0.6)
axs[0].plot([2.5, 5], [2.5, 5], color=viz.INK2, lw=1)
axs[0].set(title="Book's mean in our sample vs Goodreads-wide average", xlabel="Goodreads average (all users)",
           ylabel="mean in our sample (≥20 ratings)")
plt.colorbar(sc, ax=axs[0], label="log10 Goodreads ratings")
axs[1].hist(np.log10(gr.gr_ratings_count.clip(lower=1)), bins=50, color=C[0])
axs[1].set(title="How many Goodreads ratings each catalog book has", xlabel="log10(ratings)", ylabel="books")
plt.tight_layout(); plt.show()
print(f"correlation sample-mean vs Goodreads-avg: {m[['gr_avg', 'mean']].corr().iloc[0, 1]:.2f};  "
      f"median Goodreads ratings per catalog book: {cat.merge(gr, on='work_key').gr_ratings_count.median():,.0f}")''',
'''md:**Why integrate it:** our sample has few ratings for most books, so a book's sample average is noisy. The Goodreads-wide average is based on thousands of ratings (see the median printed above), and it lines up with our sample (the diagonal). It's a **lower-variance estimate of quality**.

Used alone it is barely better than the sample book mean (RMSE 0.950 vs. 0.955). Its value is as a feature for books that have few ratings in our sample.

**New cleaning issue found (C9):** some raw genre vote counts are negative. They're clipped to 0 before computing genre shares.''',
'''wm = pd.read_parquet(META / "works_meta.parquet")
gcols = [c for c in wm.columns if c not in {"work_key", "n_editions", "title", "author_id", "language_code", "pub_year",
                                            "series_ids", "series_keys", "in_series", "primary_genre"}]
neg = (wm[gcols] < 0).any(axis=1)
print(f"works with a negative genre vote: {neg.sum():,} ({neg.mean():.2%})")
wm.loc[neg, ["title"] + gcols].head(5)''',
'''bt = pd.read_parquet(META / "book_text.parquet").merge(cat, on="work_key")
for t in ["The Hunger Games (The Hunger Games, #1)", "Pride and Prejudice", "The Martian"]:
    r = bt[bt.title == t]
    if len(r):
        print(f"{t}\\n   shelves: {r.shelves.iloc[0][:160]}...\\n")''',
'''md:The shelf tags are turned into TF-IDF vectors and compressed to 64 dimensions with SVD. That gives every book a **content embedding**, so "books like the ones you rated well" works even for books with little co-reading data.

## 2. Feature engineering: 48 features, explored against the target

For every (reader, candidate book) pair we compute 48 features in six groups:
- **Book:** popularity, Goodreads stats, pages, year, genre shares.
- **User:** number of ratings, mean, spread, share liked.
- **Collaborative filtering:** predictions from the bias baseline, item-kNN and matrix factorisation.
- **Content:** content-kNN prediction and similarity to liked and disliked books.
- **Personal:** how this reader rated the same author, series and genre.
- **Basket:** the Week 2 co-occurrence signal.

Below, the features are computed for the report readers' hidden books, alongside the true rating.''',
'''fr = {g: pd.read_parquet(prep.dir / f"w3_frame_{g}.parquet") for g in ["stack", "val_report"]}
vr = fr["val_report"]
print("rows (reader x hidden book):", {g: len(f) for g, f in fr.items()}, "  features:", len(R.FEATURES))
corr = vr[R.FEATURES].corrwith(vr.rating).dropna().sort_values(key=abs, ascending=False).head(15)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(corr.index[::-1], corr.values[::-1], color=[C[0] if v > 0 else C[1] for v in corr.values[::-1]], height=0.6)
ax.set(title="Top 15 features by correlation with the true rating", xlabel="Pearson r with actual stars")
plt.show()''',
'''fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
for ax, col, name in zip(axs, ["base_pred", "knn_pred", "auth_resid"],
                         ["bias baseline prediction", "item-kNN prediction", "how they rated this author vs usual"]):
    b = pd.qcut(vr[col], 10, duplicates="drop")
    s = vr.groupby(b, observed=True).rating.mean()
    ax.plot([i.mid for i in s.index], s.values, marker="o", color=C[0])
    ax.set(title=name, xlabel=f"{col} (decile midpoint)", ylabel="mean actual stars")
plt.tight_layout(); plt.show()''',
'''md:**What this shows:**
- The collaborative-filtering predictions (`knn_pred`, `base_pred`) carry most of the signal, and actual stars rise steadily with them.
- *Personal* features add something new: how a reader rated the **same author** before (`auth_resid`) shifts the expected rating even after the other predictions. This is the main "use a feature left out of the simpler models" step.
- The user's own average (`u_mean`) is the E9 finding from Week 2 turned into a feature.

## 3. Retraining the final model live

The final model is a gradient-boosted tree regressor (HistGradientBoosting) on all 48 features. It's trained on the **stack** readers with the hyperparameters chosen on val_tune, then scored on **val_report**. Training takes about a minute.''',
'''from gmba.w34.exp_w3 import gbr, gbc
from sklearn.metrics import roc_auc_score
sel = json.loads((RES / "w3_selected.json").read_text())["gbm"]
st = fr["stack"]
model = gbr(**sel).fit(st[R.FEATURES], st.rating)
pred = np.clip(model.predict(vr[R.FEATURES]), 1, 5)
rmse = lambda p: float(np.sqrt(np.mean((vr.rating - np.clip(p, 1, 5)) ** 2)))
liked = (vr.rating >= 4).astype(int)
live = pd.DataFrame({
    "A0 global mean (always predict the average)": [rmse(np.full(len(vr), st.rating.mean())), 0.5],
    "A2 bias baseline (book + reader adjustments)": [rmse(vr.base_pred), roc_auc_score(liked, vr.base_pred)],
    "A4 matrix factorisation": [rmse(vr.mf_pred), roc_auc_score(liked, vr.mf_pred)],
    "A5 content kNN (shelf-tag embeddings)": [rmse(vr.cnt_pred), roc_auc_score(liked, vr.cnt_pred)],
    "A3 item kNN (similar books you rated)": [rmse(vr.knn_pred), roc_auc_score(liked, vr.knn_pred)],
    "A9 gradient boosting, 48 features (final)": [rmse(pred), roc_auc_score(liked, pred)],
}, index=["RMSE (stars)", "AUC liked"]).T
live''',
'''md:These match the saved report (`w3_models.csv`) to three decimal places: baseline 0.849, item-kNN 0.797, GBM 0.763. So the reported numbers come from exactly this pipeline.

**Probability of liking (the score a reader sees).** A separate classifier predicts P(rating ≥ 4). We check whether its probabilities are *calibrated*: if it says 80 %, do readers like the book about 80 % of the time?''',
'''clf = gbc(**sel).fit(st[R.FEATURES], (st.rating >= 4).astype(int))
p = clf.predict_proba(vr[R.FEATURES])[:, 1]
b = pd.cut(p, np.linspace(0, 1, 11))
cal = pd.DataFrame({"pred": p, "actual": liked}).groupby(b, observed=True).agg(pred=("pred", "mean"), actual=("actual", "mean"), n=("pred", "size"))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot([0, 1], [0, 1], color=viz.GRID); axs[0].plot(cal.pred, cal.actual, marker="o", color=C[0])
axs[0].set(title=f"Calibration of P(like): AUC {roc_auc_score(liked, p):.3f}", xlabel="predicted P(like)", ylabel="actual share liked")
err = vr.rating - pred
axs[1].hist([err[vr.rating == r] for r in range(1, 6)], bins=30, stacked=True, color=C[:5], label=[f"{r}★" for r in range(1, 6)])
axs[1].set(title="Prediction error by true rating", xlabel="actual − predicted stars", ylabel="hidden ratings"); axs[1].legend()
plt.tight_layout(); plt.show()
cal''',
'''md:**Reading the charts:**
- **Calibration (left):** the curve hugs the diagonal, so the probability shown to the reader can be taken at face value.
- **Errors (right):** the model is weakest on **1–2★ ratings**. They are rare (≈ 7 % of ratings) and predictions get pulled toward the reader's average. That is the main limitation of rating prediction on positively skewed data.

## 4. All variants compared (saved run, val_report)''',
'''wm3 = pd.read_csv(RES / "w3_models.csv").set_index("model")
show = wm3[["rmse", "mae", "auc_like", "concordance", "call_precision", "call_dislike_recall", "rmse_train"]]
fig, ax = plt.subplots(figsize=(8, 4.2))
r = wm3.rmse.dropna().sort_values(ascending=False)
ax.barh(r.index, r.values, color=[C[1] if i.startswith(("A0", "A1")) else C[0] for i in r.index], height=0.6)
ax.set_xlim(0.7, 1.0); ax.set(title="Rating error by model (lower is better; orange = baselines)", xlabel="RMSE (stars)")
for i, v in enumerate(r.values): ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
plt.show()
show''',
'''md:**Comparison:**
- **Baselines → personalised models:** the book's average (0.955) barely beats predicting the global mean (0.986). Adjusting for each reader's rating habits (A2, 0.849) is the biggest single step.
- **Among single models:** item-kNN (0.797) > content kNN (0.815) > matrix factorisation (0.831). On this sparse sample, "books like the ones you rated" beats latent factors.
- **Stacking:** averaging the three base models gives only 0.796. Learning how to combine them with extra features is what gets to 0.763. Ridge, random forest and GBM land within 0.005 of each other, so the *features* matter more than the learner.
- **Overfitting:** `rmse_train` vs. `rmse` shows the random forest fits its training rows much better (0.665 vs. 0.766). The GBM gap is smaller (0.713 vs. 0.763) and it generalises best.''',
'''abl = pd.read_csv(RES / "w3_ablation.csv")
imp = pd.read_csv(RES / "w3_importance.csv").head(12)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
a = abl.sort_values("delta_vs_full")
axs[0].barh(a.variant, a.delta_vs_full, color=C[0], height=0.6)
axs[0].set(title="Ablation: RMSE increase when a feature group is removed", xlabel="Δ RMSE vs full model")
axs[1].barh(imp.feature[::-1], imp.rmse_increase[::-1], color=C[0], height=0.6)
axs[1].set(title="Permutation importance (top 12)", xlabel="RMSE increase when shuffled")
plt.tight_layout(); plt.show()''',
'''md:## 5. Who does it work for? (slices)''',
'''sl = pd.read_csv(RES / "w3_slices.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, s in zip(axs, sl.slice.unique()[:2]):
    t = sl[sl.slice == s].pivot(index="value", columns="model", values="rmse")
    t = t.reindex(sl[sl.slice == s].value.drop_duplicates())
    for i, mname in enumerate(t.columns):
        ax.plot(t.index.astype(str), t[mname], marker="o", label=mname, color=C[i % len(C)])
    ax.set(title=f"RMSE by {s}", ylabel="RMSE")
axs[0].legend(fontsize=7)
plt.tight_layout(); plt.show()''',
'''md:## 6. The want-to-read test (professor's suggestion)

**Question:** can Model A tell the books a reader *wants to read* apart from books they ignored? We score each reader's want-to-read shelf against (a) unseen books of **matched popularity** and (b) random unseen books. An AUC of 0.5 means no better than chance.''',
'''tb = pd.read_csv(RES / "w3_tbr.csv").set_index("model")
fig, ax = plt.subplots(figsize=(8, 3.8))
y = np.arange(len(tb))
ax.scatter(tb.auc_vs_matched, y, color=C[0], label="vs popularity-matched books", zorder=3)
ax.scatter(tb.auc_vs_random, y, color=C[1], label="vs random books", zorder=3)
ax.axvline(0.5, color=viz.INK2, lw=1, ls="--")
ax.set_yticks(y, tb.index); ax.set(title="Separating want-to-read books from unseen books", xlabel="AUC")
ax.legend(loc="lower right"); plt.show()
tb[["auc_vs_matched", "auc_vs_random"]]''',
'''md:**Finding:** the rating models are close to chance (AUC 0.47–0.59), while the Week 2 co-occurrence signal reaches **0.72**. A want-to-read list reflects *interest*, what people near you are reading, not *expected enjoyment*.

**That's why we built two models:**
- **Model A** answers "will I like *this* book?"
- **Model B** (notebook 03) answers "what should I look at next?"

## 7. Demo: one reader's want-to-read shelf, scored''',
'''from IPython.display import Markdown
Markdown((RES / "w3_demo.md").read_text())''',
]

# =============================================================================================
W4 = [
'''md:# Week 4: Model B, "What should I read next?"

**What the product does:** from a reader's history, rank the ≈ 39 k catalog books and show the top 10.

**How it's evaluated (the Week 2 protocol, so the comparison is fair):** hide 20 % of each validation reader's *liked* books and count how many of them land in the top 10 (recall@10). We also check the professor's second test: does a book from their **want-to-read** shelf make the top 10 (TBR hit@10)?

This notebook covers:
1. What want-to-read books look like.
2. **Fitting the best single model live** and inspecting one reader's list.
3. All variants compared (from the saved run): tuning, ensembles, learning-to-rank, overfitting, slices and robustness.
4. Model A vs. Model B.

Full write-up: [`docs/WEEK4.md`](../docs/WEEK4.md). Recompute: `python -m gmba --profile sample w34data w4`.''',
SETUP,
'''from gmba.w34.data import Prep
from gmba.w34 import topn as T
from gmba.w34.exp_w4 import Bench
bench = Bench(cfg, 0)          # fit+stack readers' matrices, catalog, popularity
prep, cat = bench.prep, bench.cat
print("training matrix (readers x books):", bench.Xread.shape, f" density {bench.Xread.nnz / np.prod(bench.Xread.shape):.3%}")''',
'''md:## 1. What do want-to-read shelves look like?

Catalog `item_idx` is sorted by popularity (0 = most liked), so a book's popularity percentile is 1 − idx / N.''',
'''N = len(cat)
h, t = prep.hist, prep.tbr
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].hist([1 - h.item_idx / N, 1 - t.item_idx / N], bins=40, density=True, color=[C[0], C[1]], label=["read", "want to read"],
            histtype="step", lw=2)
axs[0].set(title="Popularity of read vs want-to-read books", xlabel="popularity percentile (1 = most popular)", ylabel="density")
axs[0].legend(loc="upper left")
ts = t.groupby("user_id").size()
axs[1].hist(np.log10(ts), bins=40, color=C[1])
axs[1].set(title="Want-to-read shelf size per reader", xlabel="log10(books on shelf)", ylabel="readers")
plt.tight_layout(); plt.show()
print(f"readers with a TBR shelf: {ts.size:,};  median shelf {ts.median():.0f} books;  "
      f"median popularity pct: read {np.median(1 - h.item_idx / N):.2f}, TBR {np.median(1 - t.item_idx / N):.2f}")''',
'''md:**Found:** want-to-read books reach further into the long tail than books people have read, and shelves are large (a median of dozens of books). So "was a want-to-read book in the top 10" is a hard test, and it rewards models that don't just push the bestsellers.

## 2. Fitting the best single model live: EASE

**EASE** (Embarrassingly Shallow Autoencoder) learns an item-to-item weight matrix *B* in closed form: *B* = I − P·diag(1/diag P), where P = (XᵀX + λI)⁻¹. A reader's score for a book is the weighted sum of the books they have read. It is linear, has one hyperparameter (λ = 100, chosen on val_tune), and is restricted to the 20 k most popular books.

Fitting takes about 1–2 minutes (one 20 k × 20 k Cholesky inverse).''',
'''import time
sel = json.loads((RES / "w4_selected.json").read_text())["B3_ease"]
t0 = time.time()
ease = T.EASE(sel["lam"], sel["n_top"], name="B3_ease").fit(bench.Xread)
print(f"EASE fitted in {time.time() - t0:.0f}s   (lambda={sel['lam']}, items={sel['n_top']:,})")
pop = T.Popularity().fit(bench.Xpos)
for setting in ["liked", "full"]:
    for m in [pop, ease]:
        bench.run(m, "val_report", setting)
res = pd.DataFrame(bench.rows)[["model", "input", "recall@10", "ndcg@10", "hit@10", "tbr_hit10", "coverage", "series_obvious"]]
res''',
'''md:This reproduces the saved results: EASE recall@10 is **0.356** with liked-only input and **0.397** with the full history, against 0.09 for popularity.

**Reading the columns:**
- `hit@10`: the share of readers with at least one hidden liked book in their top 10.
- `coverage`: how much of the catalog appears in anyone's top 10.
- `series_obvious`: the share of recommendations that are a sequel or other entry in a series the reader already has.

### One reader's list''',
'''from gmba.w34.exp_w4 import top_lists
eu = bench.users("val_report", "full")
r = int(np.argsort([len(o) for o in eu.obs])[len(eu.obs) // 2])          # a median-history reader
uid = eu.users[r]
li = top_lists(ease, eu, bench.pop)[r, :10]
title = cat.title.fillna("?").to_numpy()
hist_u = prep.hist[prep.hist.user_id == uid].sort_values("rating", ascending=False)
print(f"reader {uid}: {len(eu.obs[r])} books in history; some favourites:")
for i in hist_u.item_idx.head(6): print("   ", title[i][:70])
out = pd.DataFrame({"recommended": [title[i][:70] for i in li],
                    "hidden liked book?": ["✔" if i in set(eu.hidden[r]) else "" for i in li],
                    "on want-to-read shelf?": ["✔" if i in set(eu.tbr[r]) else "" for i in li],
                    "popularity pct": [f"{1 - i / N:.2f}" for i in li]})
print(f"hidden liked books found for this reader: {np.isin(li, eu.hidden[r]).sum()} of {len(eu.hidden[r])}")
out''',
'''md:This is an ordinary reader (median history length), not a hand-picked success. EASE leans toward well-known books that co-occur with this reader's classics. Across all readers, 82 % get at least one hidden liked book in their top 10 (`hit@10` above), but many individual lists, like this one, find none. The re-ranker in §3.6 is what pushes the list toward less obvious books.

## 3. All variants compared (saved run, val_report)

### 3.1 Tuning: each model's main knob (chosen on val_tune)''',
'''tu = pd.read_csv(RES / "w4_tuning.csv")
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
k = tu[(tu.family == "itemknn")]
for i, ((tr_, s), g) in enumerate(k.groupby(["train", "shrink"])):
    axs[0].plot(g.k, g["recall@10"], marker="o", label=f"{tr_}, shrink {s:g}", color=C[i % len(C)])
axs[0].set_xscale("log"); axs[0].set(title="Item-kNN: neighbours k", xlabel="k (log)", ylabel="recall@10 (val_tune)"); axs[0].legend(fontsize=7)
e = tu[tu.family == "ease"]
for i, ((n, tr_), g) in enumerate(e.groupby(["n_top", "train"])):
    g = g.sort_values("lam"); axs[1].plot(g.lam, g["recall@10"], marker="o", label=f"top {int(n):,} items, {tr_}", color=C[i])
axs[1].set_xscale("log"); axs[1].set(title="EASE: regularisation λ", xlabel="λ (log)"); axs[1].legend(fontsize=7)
rp = tu[tu.family == "rp3beta"]
for i, ((tr_, a), g) in enumerate(rp.groupby(["train", "alpha"])):
    g = g.sort_values("beta"); axs[2].plot(g.beta, g["recall@10"], marker="o", label=f"{tr_}, α {a:g}", color=C[i])
axs[2].set(title="RP3β: popularity penalty β", xlabel="β"); axs[2].legend(fontsize=7)
plt.tight_layout(); plt.show()''',
'''md:**How to read the tuning curves:** each curve has an interior peak, so the chosen value isn't sitting at the edge of the grid. Where a first grid *did* peak at its edge (iALS factors, PureSVD rank), we extended it; see §6.2 of the report.

### 3.2 Every model, both input settings''',
'''wm4 = pd.read_csv(RES / "w4_models.csv")
keep = wm4[(wm4.group == "val_report") & ~wm4.model.str.startswith("LTR_input")]
piv = keep.pivot_table(index="model", columns="input", values="recall@10")
piv = piv.loc[piv.max(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(9, 6))
y = np.arange(len(piv)); w = 0.4
for i, col in enumerate(["liked", "full"]):
    if col in piv: ax.barh(y + (i - 0.5) * w, piv[col], w, color=C[i], label=f"input: {col}")
ax.set_yticks(y, piv.index); ax.set(title="Recall@10 by model and input (val_report)", xlabel="recall@10"); ax.legend()
plt.show()
cols = ["model", "input", "recall@10", "ndcg@10", "hit@10", "tbr_hit10", "tbr_recall50", "coverage", "pop_pct", "series_obvious", "recall_tail"]
keep[cols].sort_values(["input", "recall@10"], ascending=[True, False]).reset_index(drop=True)''',
'''md:**Comparison:**
- **Against the baselines:** with liked-only input (the Week 2 setup), EASE reaches 0.356 against 0.312 for the best tuned association rules and 0.253 for the textbook V1 rules.
- **Single models:** EASE > item-kNN > RP3β > PureSVD ≈ iALS. The neighbourhood and linear models beat matrix factorisation on this sparse sample, which matches what we saw for Model A.
- **Input matters:** using the reader's *whole* history (including 3★ reads and unrated reads) instead of liked books only adds +0.03 to +0.04 for every co-reading model. Content kNN goes the other way.
- **Model A used as a ranker scores ≈ 0.** Ranking by predicted stars surfaces books that nearly everyone who reads loves (box sets, collections) but that few people actually pick up. "Would you like it" and "will you read it" are different questions.
- **Ensembles:** reciprocal-rank fusion of similar models adds almost nothing (0.360 vs. 0.356). The **learning-to-rank re-ranker** that also uses Model A's features is the best model overall at **0.444** with full input.

### 3.3 Accuracy vs. diversity''',
'''fig, ax = plt.subplots(figsize=(8, 4.4))
f = keep[keep.input == "full"] if (keep.input == "full").any() else keep
for i, (_, r_) in enumerate(f.iterrows()):
    ax.scatter(r_.coverage, r_["recall@10"], color=C[i % len(C)], s=40, zorder=3)
    ax.annotate(r_.model, (r_.coverage, r_["recall@10"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
ax.set_xscale("log"); ax.set(title="Accuracy vs catalog coverage (full input)", xlabel="catalog coverage of top-10 lists (log)", ylabel="recall@10")
plt.show()''',
'''md:### 3.4 Overfitting: train readers vs. validation readers''',
'''gap = pd.read_csv(RES / "w4_train_gap.csv").set_index("model").sort_values("gap")
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(gap)); w = 0.4
ax.barh(y - w/2, gap["recall@10_train"], w, color=C[1], label="train readers")
ax.barh(y + w/2, gap["recall@10_val"], w, color=C[0], label="validation readers")
ax.set_yticks(y, gap.index); ax.set(title="Train vs validation recall@10", xlabel="recall@10"); ax.legend()
plt.show()
gap''',
'''md:RP3β and the other neighbourhood models partly memorise their training readers (a gap of ≈ 0.27 for RP3β). EASE's λ keeps its gap smaller (≈ 0.11), and the rules barely overfit at all because the support threshold acts as regularisation.

### 3.5 Who does it work for? (by history length)''',
'''sl = pd.read_csv(RES / "w4_slices.csv")
order = sl.obs_bucket.drop_duplicates().tolist()
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for i, (mname, g) in enumerate(sl.groupby("model")):
    g = g.set_index("obs_bucket").reindex(order)
    axs[0].plot(order, g["recall@10"], marker="o", label=mname, color=C[i % len(C)])
    axs[1].plot(order, g["tbr_hit10"], marker="o", label=mname, color=C[i % len(C)])
axs[0].set(title="Recall@10 by books in history", xlabel="books in history", ylabel="recall@10")
axs[1].set(title="Want-to-read hit@10 by books in history", xlabel="books in history", ylabel="TBR hit@10")
axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()''',
'''md:### 3.6 Learning-to-rank and what drives it''',
'''ltr = pd.read_csv(RES / "w4_ltr.csv"); display(ltr)
li_ = pd.read_csv(RES / "w4_ltr_importance.csv").head(15)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(li_.feature[::-1], li_.recall_drop[::-1], color=C[0], height=0.6)
ax.set(title="LTR re-ranker: recall drop when a feature is shuffled", xlabel="Δ recall@10")
plt.show()''',
'''md:**How the re-ranker works:**
- The generators (EASE, item-kNN, RP3β, rules, iALS) propose about 120 candidates per reader. The correct book is in that pool ≈ 73 % of the time, which is the ceiling.
- A gradient-boosted classifier then re-orders the candidates, using the generators' ranks **plus Model A's features** (the reader's affinity for the author and genre, Goodreads stats, …).
- EASE's rank is the most important input. Model A's personal features account for most of the +0.035 gain over the generators-only re-ranker.

### 3.7 Robustness across seeds and confidence intervals''',
'''rb = pd.read_csv(RES / "w4_robustness.csv")
display(rb.pivot_table(index="model", columns="seed", values="recall@10"))
bs_ = pd.read_csv(RES / "w4_bootstrap.csv")
bs_[(bs_.metric == "recall") & (bs_.vs == "AR_best_rules") & ~bs_.model.str.startswith("LTR_input")
    ].sort_values(["input", "diff"], ascending=[True, False])[["model", "vs", "input", "diff", "ci_lo", "ci_hi"]]''',
'''md:The ranking of models is the same on seeds 1 and 2. The table gives each model's gain over the tuned association rules, with a paired-bootstrap 95 % confidence interval. The intervals for EASE, fusion and the LTR re-ranker are all above 0.

## 4. Model A vs. Model B: summary

| Question | Best model | Score | vs. baseline |
|---|---|---|---|
| A: "How many stars would I give *this* book?" | GBM on 48 features | RMSE 0.763, AUC 0.83 | book mean 0.955 |
| B: "Which books should I read next?" (liked input) | EASE | recall@10 0.356 | rules 0.312, popularity 0.09 |
| B: same, full history | LTR + Model A features | recall@10 0.444 | rules 0.347 |
| Want-to-read in top 10 | EASE / iALS | ≈ 57 % | popularity 31 % |

- **Model A and Model B answer different questions.** A is good at "will I like it" but useless for "what will I pick up". B is the reverse.
- **They're strongest together:** Model A's features improve Model B's ranking.''',
]

for name, cells in [("01_weeks1-2_eda_baselines.ipynb", W12), ("02_week3_model_a_rating.ipynb", W3),
                    ("03_week4_model_b_recommend.ipynb", W4)]:
    nbf.write(nb(cells), HERE / name)
    print("wrote", name)
