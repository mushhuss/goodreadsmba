# Weekly Report: Goodreads Market Basket Analysis

**Project:** recommend books with association rules mined from Goodreads readers' "baskets" of liked books.
**Dataset:** UCSD Goodreads Book Graph: 228.6 M user–book interactions, 876 k users, 2.36 M books, all genres.

This report is organised by the course's weekly milestones. For each week it says **what we explored about the data, what we changed, and how we transformed it, and why**. The full evidence (tables, alternatives considered, bias analysis) is in [`PROJECT_LOG.md`](PROJECT_LOG.md).

> **About the numbers.** The full pipeline was built and run end-to-end on a **fixed random 3 % of users** (26,316 users, 6.78 M interactions), because the development laptop had only 2 GB of free disk. Numbers marked **[S]** come from that sample. Integrity checks marked **[F]** used the full files. The same code reruns on the full data with `python -m gmba all` once ~15 GB is free. We sampled *users*, not rows, so every basket is kept whole.

---

## Week 1: Project design, data collection and cleaning

### Project design
- **Goal:** find rules like *{book A} → book C* ("readers who liked A also liked C"), use them to recommend books to a new reader, and explain each recommendation.
- **Unit of observation:** one user's **basket**, meaning the set of books they read and rated ≥ 4 stars.
- **What we predict:** for a held-out user, which of their liked books they would like, given the rest of their liked books.
- **Size check:** 228 M interactions → ≈ 525 k training baskets on the full data, far above the 25 k-row minimum.

### Data collection: what we could access
- Goodreads closed its public API to new developers in 2020, and scraping breaks its terms of service and runs into bot detection. We therefore use the **UCSD research crawl** (2017, public profiles, anonymised user IDs). It contains no legally protected data.
- For the eventual app, a user would upload their **Goodreads "Export Library" CSV**. Its `Book Id` column matches the dataset's IDs.

### Getting the data into tabular form
| Raw form | What we did | Why |
|---|---|---|
| 4.3 GB CSV of interactions | Converted once to typed, compressed **Parquet** (int32 IDs, int8 flags) with DuckDB | Too big for pandas in 16 GB RAM. Parquet + DuckDB processes it on disk, and later steps read only the columns they need. |
| 2 GB gzipped JSON of book metadata | Kept only ID, work ID, title, author, series, language, year, ratings count | Descriptions and shelves are ~90 % of the bytes and unused by basket mining. |
| JSON genre votes (dict) | Turned into 10 fixed integer columns | The dict always has the same 10 genre keys. |
| JSON series and works files | Converted to tables | Needed to merge editions and detect series. |

### Inspecting the data (basic checks only, before splitting)
Following the guidance to *split the test set after basic inspection but before serious EDA*, in Week 1 we only checked **validity**, not patterns:

| Check | Result |
|---|---|
| Files complete? (an earlier download had failed with "no space left") | [F] Interaction rows = **228,648,342**, exactly as documented. All gzip files pass a full integrity test. |
| Missing values | [S] none |
| Impossible values (rating outside 0–5, read flag not 0/1) | [S] none |
| Duplicate user–book rows | [S] none |
| Book IDs that don't match the ID map / metadata | 0 % unmatched |
| Books with no "work" ID | 524 of 2.36 M (0.02 %) |
| What the rows actually are | [S] **50 %** "want to read" shelving, 3 % read but unrated, 47 % rated 1–5 |

### What we changed about the data (cleaning)
| Change | Before → after [S] | Why |
|---|---|---|
| **Fixed the ID system.** Interaction book IDs are a CSV row index, not Goodreads IDs, so we mapped index → Goodreads ID → "work". | 100 % joined | Joining on the raw ID would attach the wrong titles. |
| **Merged editions into one "work"** (hardcover, paperback, Kindle and translations of the same book are one item) | 2.36 M editions → 1.52 M works | Otherwise one book's popularity is split across editions, and rules like "HP #1 paperback → HP #1 Kindle" appear. 88 % of reads are of multi-edition books. |
| **Removed duplicates** created by the merge: one row per (user, work); read = any edition read, rating = highest rating | 35,448 pairs merged; only 4,617 had conflicting ratings | A basket is a set. Each book appears once. |
| **Rating 0 = "not rated", not "disliked"** | 220 k read-but-unrated rows kept, as unrated | Treating 0 as a bad rating would create fake negatives. |
| **Dropped "want to read" rows** (not read, not rated) | 6.73 M → **3.38 M** rows | Shelving is intention, not reading or liking. Missing is not negative. |
| **Books with no work ID** become their own work | 524 books | Keeps them instead of dropping them. |
| **Genre:** most-voted *specific* genre; "fiction" only if nothing else | — | "fiction" is an umbrella shelf. A plain argmax labels 211 k works just "fiction". |
| **Series:** matched by series *title + author*, not by series ID | 400 k series IDs → 143 k real series | *Discovered later:* each Harry Potter volume points to a different series ID. Matching by ID found zero sequels. |

### Reserving the test set
- **20 % of users** are drawn once with a fixed seed and set aside. A user's whole basket goes to one side only, because splitting a user's books across train and test would leak their taste into the rules.
- The other 80 % is split into **train (60 %) and validation (20 %) three different ways** (3 seeds), so we can measure how much results move between splits.
- For each validation/test user with ≥ 5 liked books, **20 % of their liked books are hidden** (at least 1). That hidden part is the "answer key".
- The test answer key sits in a sealed folder. Only the final-test command can read it, and that command locks itself after one run.
- [S] 25,150 users → 15,058 train / 5,010 validation / 5,082 test.

---

## Week 2: Exploratory data analysis and baseline models

All EDA used **training users only**, so validation and test stayed unseen.

### What we explored, and what it told us
| Exploration (technique) | What we found [S] | What we did because of it |
|---|---|---|
| **Histogram of ratings** | Ratings skew high: 5★ 32 %, 4★ 34 %, 3★ 21 %, 1–2★ 8 %. | "Liked" = rating ≥ 4 keeps the clearly positive 65 % of reads. 5★-only became a test variant. |
| **Basket-size distribution** (log–log tail plot) | Very heavy tail: median 41 liked books, 99th percentile 733, max 7,221. **The top 1 % of users create 52 % of all book pairs.** | A few "power readers" would dictate the rules. → Cap baskets at the 99th percentile for mining (sample down their books, keep the user). |
| **Popularity concentration** (Lorenz curve, Gini) | Gini **0.73**. The top 1 % of books get 40 % of positive ratings, and 57 % of books are liked by only one person. | Popularity is the obvious strong baseline. Most books can never be "frequent". → Need a catalog threshold. |
| **Catalog threshold curve** (catalog size vs % of ratings kept) | Keeping books liked by ≥ 5 train users keeps 76 % of positive ratings with 38.7 k books [S]. | Set the minimum (5 on the sample, ≈ 50 at full scale). |
| **Editions per book** | 88 % of reads are of multi-edition books. | Confirmed the edition merge was essential. |
| **Genre mix** (bar chart) | Fantasy 28 %, romance 17 %, historical 12 %, mystery 12 %, non-fiction 9 %, YA 8 %… | All genres have enough data. Fantasy and romance will dominate. |
| **Genres per reader** | The median reader likes books from **7 genres**, and 96 % from ≥ 3. | **Mine all genres together.** Splitting by genre would lose real cross-genre patterns. |
| **Share of liked books in a series** | **57 %** | Expect many "Book 1 → Book 2" rules. → Measure and test a series filter. |
| **Each user's average rating** (histogram) | 18 % of users average ≥ 4.5 (a "4" is lukewarm for them), and 11 % average ≤ 3.5. | Motivated a *per-user normalised* basket (≥ 4 **and** ≥ the user's own average). |
| **How many books can be frequent at each support** | 387 books at 2 % support, 921 at 1 %, 2,088 at 0.5 %. The basket matrix is 99.96 % empty. | Chose the support levels to test: 2 % down to 0.1 %. |
| **Language share** | 87 % English | Kept all languages and noted it as a limitation. |

### Data issues detected in Week 2
Heavy-tailed basket sizes (outliers), extreme sparsity, a long tail of rare books, an uninformative "fiction" genre label, rating-scale differences between users, and series dominance. Each one led to a specific change above or in Weeks 3–4.

### Baseline models (random → single best feature → "version 1")
| Rubric step | Our model | Train Recall@10 | Validation Recall@10 (± sd over 3 splits) |
|---|---|---|---|
| 1. Random guessing | Recommend random unread books | 0.000 | 0.000 |
| 2. Single best feature | **Popularity**: recommend the most-liked books | 0.093 | 0.089 ± 0.003 |
| 3. "Version 1" (easiest way) | **Basic association rules**: 1-book → 1-book, ranked by confidence, 0.5 % support | 0.260 | **0.246 ± 0.007** |
| (reference) | Item co-occurrence, no support threshold | 0.187 | 0.147 ± 0.007 |

*Recall@10* = the share of a user's hidden liked books (up to 10) that appear in their top-10 recommendations.

- Even the simplest association rules beat popularity by **2.8×**, and the variation across splits is small.
- **Train vs validation:** the rules generalise well (0.260 vs 0.246). Unthresholded co-occurrence overfits more (0.187 vs 0.147).

---

## Weeks 3–4: Improving the data and the model

### Data preparation: what we transformed
| Rubric idea | What we did | Result [S] |
|---|---|---|
| **Feature engineering** (basket construction) | Built four kinds of basket: all read books · rated ≥ 4 · 5★ only · ≥ 4 and above the user's own average | **"All read books"** worked best (+0.010 Recall@10, statistically significant). More co-reading evidence beat a "purer" but smaller basket. |
| **Normalisation** | The per-user normalised basket (above) | Did *not* help (0.292 vs 0.300). It removes too much evidence. Reported as a negative result. |
| **Outlier treatment** | Capped baskets at the 99th percentile, only for mining | Reduced overfitting at low support (validation 0.278 → 0.286). |
| **Handling high-cardinality IDs** | Replaced 2.36 M edition IDs with 1.52 M works. Gave each book a popularity tier (head/torso/tail) and a primary genre. | Made mining feasible and allowed evaluation by popularity tier and genre. |
| **Data integration** | Joined in genre votes, series and works metadata | Enabled series and cross-genre analysis and readable explanations. |
| **Fixed a data-quality problem** | Series identity rebuilt from series title + author | Before: 0 % of recommendations detected as sequels (wrong). After: 51 %. |

### Modelling
- **Algorithm comparison (efficiency only).** Apriori, FP-Growth and Eclat returned **identical itemsets in all 72 runs**, as expected, since they are exact algorithms. They differ only in time and memory. At itemsets of ≤ 3 books, Eclat and Apriori were faster than FP-Growth. Itemsets grew from 8 k (2 % support) to 7.2 M (0.1 %).
- **Hyperparameter tuning:**
  - **Minimum support:** validation recall improved from 2 % down to 0.25 %, then levelled off. Below that, training recall kept climbing, which is overfitting.
  - **Ranking:** we made "confidence vs lift" a dial (β). Confidence (β = 0) gives the best accuracy. Lift (β = 1) gives more niche books (coverage 8 % → 15.5 %) but lower recall.
  - **Aggregation:** using the single strongest rule beat summing all rules (0.300 vs 0.150). Summing drifts back toward popular books.
  - **Antecedent size:** 1-book rules beat 2-book rules (0.300 vs 0.286). Confidences built on small 2-book supports are noisy.
- **Ensemble:** we blended rules with co-occurrence and popularity scores. Every blend did *worse* than rules alone, because rules already serve 99.7 % of users.
- **Re-ranking:**
  - *Series filter*: no sequels to books you're reading. It cut recall by 65 %, which shows that half of what rules "find" is series structure.
  - *Genre diversification*: lists went from 3.2 to 5.8 genres, for a 15 % recall cost.

**Metrics used:** Recall@10, Precision@10, HitRate@10, NDCG@10, availability (users the rules can serve), catalog coverage, popularity of recommended books, recall by popularity tier, share of sequels, share of cross-genre picks, mining time, and peak memory. Uncertainty is measured with paired bootstrap confidence intervals.

### Progress summary [S], validation Recall@10
Popularity 0.089 → basic rules 0.246 → lower support + cap 0.286 → max-confidence, 1-book rules 0.300 → all-read baskets **0.310** (≈ 3.4× popularity). The result is stable across splits (0.302 ± 0.009).

---

## Week 5: Integration, final test, conclusions

- **Integration:** a saved model bundle (rules, catalog, edition → work map) and a command that takes a Goodreads export CSV and returns 10 books, each with a reason, for example *"Readers who enjoyed “1984” also enjoyed this (54 % of them, 3.0× the usual rate)"*. A `--no-sequels` option hides books from series the user already reads.
- **Final test:** the protocol is fixed. Settings are chosen on validation only, and one locked run on the reserved test users follows. It runs on the full data once disk space is freed.

### What worked, what didn't, and why
- **Worked:** association rules clearly beat popularity. Goodreads tastes are *specific* (series, author fan bases, school reading lists, language communities), which co-occurrence captures and global counts can't. A non-sequel example: Romanian classics *Ion → Moara cu Noroc*, lift > 500.
- **Worked:** treating support and the basket cap as regularisation. The lowest support is not the best support.
- **Didn't work:** lift ranking, sum aggregation, 2-book antecedents, stricter or normalised baskets, and ensembles. Each one either favoured noisy rare rules, drifted back to popularity, or threw away co-occurrence evidence.
- **Caveat:** about half of the rules' advantage comes from recommending the next book in a series. That's correct but obvious. The accuracy-vs-discovery trade-off (series filter, lift, diversity) is a product choice, not something offline metrics can settle.
- **Limitations:** no timestamps (so no "next book" claims); unrated ≠ disliked, so precision is a lower bound; 2017 snapshot, mostly English; noisy crowd-sourced genres.
