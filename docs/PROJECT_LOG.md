# goodreadsmba: Project Log and Design Rationale

**Course:** Data Mining final project · **Topic:** Market basket analysis / association-rule
book recommendation on the UCSD Goodreads Book Graph.

This document follows the course's week-by-week rubric. For each step we record:

| What we did | Why | Alternatives we considered | Effect on the population / possible bias | Evidence |
|---|---|---|---|---|

> **Which numbers are these?** Every number below is marked with its source.
> **[S]** = the *development sample*: a fixed random 3 % of users (26,316 users,
> 6.78 M interactions), run end-to-end with the full code so every step is tested.
> **[F]** = the *full dataset* (876 k users, 228.6 M interactions).
> The full run is blocked by disk space on the development laptop (see Week 1, §1.4).
> When it finishes, the [S] tables are regenerated from `docs/results/` by the same code.
> Evidence: `docs/results/sample/` + `docs/figures/sample/` for [S]; `docs/results/` + `docs/figures/` for [F].

---

## 0. Project summary

| Item | Decision |
|---|---|
| **Data mining objective** | Discover association rules *{books A} → book c* among books that readers *liked*. Use them to recommend books to a new reader and explain each recommendation. |
| **Unit of observation** | One **user's basket**: the set of distinct literary *works* that user read and rated ≥ 4 stars. |
| **Items** | Literary works (all editions of a book merged), all genres. |
| **Primary task** | Association mining (frequent itemsets → rules: support, confidence, lift). |
| **Secondary task** | Offline recommendation evaluation: hide 20 % of a held-out user's liked books and check whether the top-10 recommendations recover them. |
| **Size vs rubric (≥ 25 k points)** | [F] 228,648,342 interactions → ~112 M read-or-rated user–work rows → ~ 525 k training baskets. [S] alone has 14,601 training baskets and 2.2 M positive user–work pairs. |
| **What we do NOT claim** | Chronological "next book" prediction. The interactions CSV has no timestamps, so evaluation is a random hold-out within each user. |

---

## Week 1: Project design, data collection, cleaning, reserving the test set

### 1.1 Data access assessment

| What we did | Why | Alternatives | Effect / bias | Evidence |
|---|---|---|---|---|
| Used the **UCSD Goodreads Book Graph** (Wan & McAuley, RecSys 2018; Wan et al., ACL 2019), released for academic research. | Goodreads stopped issuing public API keys in Dec 2020, and scraping profiles violates its terms and is blocked by bot detection. The UCSD crawl is the largest legally usable Goodreads interaction dataset. | Scraping (illegal under ToS, unethical); Book-Crossing (1.1 M ratings, 2004, much smaller); Amazon Books reviews (purchase, not reading, behaviour). | The data is a 2017 snapshot of *public* shelves, so books published after 2017 are absent. Users with public profiles may differ from the average reader. | `README.md` download section |
| No legally protected data. | User IDs are anonymised hashes. No names, locations or demographics. | n/a | Privacy risk is minimal. We never try to re-identify users. | `user_id_map.csv` holds hashes only |
| Planned user input = a **Goodreads "Export Library" CSV** (`Book Id`, `My Rating`, `Exclusive Shelf`). | Without an API, the export is the only reliable way to get a user's own history, and its `Book Id` is the same Goodreads `book_id` used in the dataset. | OAuth (no longer available); asking users to type titles (fuzzy matching errors). | Books not in the 2017 catalog can't be used, so we count them in a "% of history usable" diagnostic. | `artifacts.py: recommend_from_export` |

### 1.2 Files and integrity checks (before any processing)

A previous download had failed with *"No space left on device"*, so we could not assume the files were complete.

| File | Size | Check | Result |
|---|---|---|---|
| `goodreads_interactions.csv` | 4.32 GB | line count vs documented 228,648,342; last line intact | **exact match** (228,648,343 lines incl. header) |
| `book_id_map.csv` | 37.8 MB | 2,360,650 rows | exact match |
| `user_id_map.csv` | 34.9 MB | 876,145 rows | exact match |
| `goodreads_books.json.gz` | 2.08 GB | `gzip -t` (CRC + length check over the whole stream) | OK |
| `goodreads_book_works / genres_initial / series .json.gz` | 75 / 24 / 28 MB | `gzip -t` | OK |

**Why `gzip -t` and line counts:** a truncated gzip fails its CRC/length trailer, and a truncated CSV has fewer lines or a partial last row. Both checks read every byte, so a "looks fine" `head` is not enough.

### 1.3 Getting the data into tabular form (ingest)

| What we did | Why | Alternatives | Effect / bias | Evidence |
|---|---|---|---|---|
| Converted every raw file **once** to typed, zstd-compressed **Parquet** with **DuckDB**. Interactions became `int32` user/book and `int8` flags (`ingest.py`). | 228 M rows don't fit in a pandas DataFrame on a 16 GB laptop (~9 GB just for 5 int64 columns). DuckDB streams the CSV, spills to disk under an 8 GB memory cap, and later stages read only the columns they need. | pandas `chunksize` loops (slow, error-prone joins); Polars streaming (good, but weaker JSON.gz handling); Spark (overkill for one machine). | None on content. Row counts are re-checked after conversion. | [S] 6.78 M rows → 21 MB Parquet in 96 s with 0.8 GB peak RAM. Metadata validation: `data/interim/meta/ingest_metadata.json` |
| From the 2 GB books JSON we kept only `book_id, work_id, title, first author, series ids, language, ratings_count, year, pages, is_ebook`. | Descriptions and `popular_shelves` are ~90 % of the bytes and are not used by basket mining. | Keep everything (≈ 10 × larger, slower joins). | Text features are out of scope; we can re-ingest later if needed. | `books.parquet` = 115 MB for 2,360,655 books |
| Genre votes stored as 10 fixed integer columns. | `genres_initial` is a dict whose keys are always the same 10 coarse genres, so a fixed table is simpler than a map. | Map column / JSON string. | n/a | `genres.parquet` |

### 1.4 Disk-space constraint (engineering risk that shaped the design)

The laptop had **2.2 GB free** with 6.1 GB of raw data. A full run needs about 10–12 GB more: Parquet copies of about 1.5 GB plus DuckDB spill files.

- **Decision:** every stage first runs on a **3 % user sample** (`--profile sample`, separate folders). The full run waits until space is freed. A `require_free_disk()` guard stops the full ingest cleanly instead of writing half a file.
- **Why a user sample, not a row sample:** sampling rows would cut every basket into pieces and destroy exactly the co-occurrence we are mining. Sampling users keeps each basket whole.

### 1.5 Basic inspection (before the test split)

The professor's guidance is to *split the reserve test set after some basic inspection but before serious EDA*. So at this stage we only checked **data validity**: no distributions, and no relationship to the target. (`inspect_data.py` → `inspection.json`)

| Check | Result | Consequence |
|---|---|---|
| Null cells in interactions | [S] 0 | No imputation needed |
| `rating` outside 0–5, `is_read` not 0/1 | [S] 0 / 0 | No invalid values |
| Duplicate `(user, book)` rows | [S] 0 | The file is already one row per user–edition |
| Rated but `is_read = 0` | [S] 0 | Positive rating ⇒ read. The cleaning rule handles it in case the full data differs. |
| Reviewed but not read | [S] 6,218 | Harmless. Reviews aren't used. |
| Interaction books missing from the ID map | [S] 0 | 100 % of book IDs join |
| Mapped books missing metadata | 0 of 2,360,650 | 100 % join to metadata |
| Books without a `work_id` | 524 of 2.36 M (0.02 %) | Each becomes its own work (`work_key = −book_id`) |
| `(is_read, rating)` combinations | [S] shelved-only (0,0): **49.9 %** of rows · read & unrated (1,0): 3.3 % · ratings 1–5: 46.8 % | Half the file is "to-read" shelving, not reading. See cleaning below. |

### 1.6 Cleaning and integration decisions

| # | What we did | Why (argument) | Alternatives considered | Effect on population / bias | Evidence |
|---|---|---|---|---|---|
| C1 | **ID mapping:** `interactions.book_id` (CSV index) → `book_id_map` → Goodreads `book_id` → `work_id`. | The interaction file uses a *different* integer ID than the metadata. Joining on the raw ID silently attaches the wrong titles. | Joining on raw `book_id` (wrong); dropping metadata (no titles/series/genre). | None; the join is 100 %. | `metadata_report.json` |
| C2 | **Edition collapse:** the item is the **work**, not the edition. | Goodreads has many editions per work (hardcover, paperback, Kindle, translations). Mining editions would (a) split one book's support across editions so it falls below min-support, and (b) produce useless rules like *"HP 1 (paperback) → HP 1 (Kindle)"*. | Keep editions; use only `best_book_id`; ISBN matching (missing for e-books). | 326,975 works have > 1 edition. [S] **88 % of read interactions** fall on multi-edition works, so this matters for almost every basket. | `metadata_report.json`, `eda.json → editions` |
| C3 | **Dedup per (user, work):** `read = any edition read`, `rating = max non-zero rating`. | After C2 a user can hold two editions of one work. A basket is a *set*, so duplicates must merge. | Mean rating (creates 4.5's); latest rating (no timestamps); drop conflicts. | [S] 35,448 pairs merged; only 4,617 (0.14 %) have conflicting ratings. Taking the max slightly inflates positives for those 0.14 %. | `preprocess.json` |
| C4 | **`rating = 0` means "not rated", never "disliked".** | Goodreads stores an unrated book as 0. Treating 0 as a low rating would turn 220 k [S] read books into fake negatives. | Impute a rating; treat as negative. | Unrated reads are excluded from B-pos baskets but kept for the B-read variant (X4). | `preprocess.json → read_unrated` |
| C5 | **Drop shelved-only rows** (`is_read = 0` and no rating). | "Want to read" is intent, not consumption or preference. Including it would mine *aspirations*, and the rubric warns against treating missing ≠ negative. | Keep as weak positives. | Removes 50 % of rows. [S] 6.73 M pairs → 3.38 M read-or-rated rows. Users who *only* shelve books (1,166 [S]) drop out entirely. | `preprocess.json` |
| C6 | **Primary genre = most-voted *specific* genre; "fiction" only if nothing else has votes.** | `fiction` is an umbrella shelf attached to most novels. Using a plain argmax labels 211 k works just "fiction", which hides fantasy vs romance etc. We need meaningful genres for cross-genre and diversity analysis. | Raw argmax; multi-label genres; top-2 genres. | Genre is used only for *analysis and re-ranking*, never for basket construction, so this choice can't bias the mined rules. | `metadata.py`, `metadata_report.json` |
| C7 | **Series sets per work** = union of the series of all its editions. | Needed to detect "obvious" sequel recommendations (X5). | Series from the best edition only (misses some). | 370,689 works belong to a series. | `works_meta.parquet` |

### 1.7 Reserving the final test set (done in Week 1, before serious EDA)

| What we did | Why | Alternatives | Effect / bias | Evidence |
|---|---|---|---|---|
| **User-level split**: 20 % of users are test, drawn once with a fixed seed (`seed_test = 20261123`). The other 80 % is split 75/25 into train/val, under **3 different seeds**. | The unit of observation is a user's basket, so a user must live in one partition. Splitting *interactions* would put half a user's basket in training and leak their tastes into the rules that are then tested on them. | Interaction-level random split (leaky); temporal split (no timestamps); leave-one-out per user (only 1 hidden item, noisy). | Test and val users are statistically identical to train users. Fixed seeds make it reproducible. | [S] 25,150 users → 15,058 train / 5,010 val / 5,082 test (seed 0) |
| **Hold-out within each eval user**: hide a random 20 % (at least 1) of their *in-catalog* liked books. Eligibility is ≥ 5 in-catalog liked books. The observed/hidden split is generated **once** and saved. | Mimics the product: a new user shows us *some* liked books and we must find others. Saving it means every model sees the identical input and target (a fair, paired comparison). ≥ 5 guarantees at least 4 observed books and 1 hidden. | Hide a fixed number per user (large users dominate); regenerate per model (unpaired noise). | Users with 1–4 liked books aren't scored (cold-start slice, served by popularity). Hidden items outside the train catalog are dropped, because *no* model trained on train users could recommend them. We report that share as a ceiling. | [S] seed 0: 4,251 of 4,732 val users eligible. **73 %** of val users' liked books are in the catalog. |
| **Test hold-out is sealed**: written to `processed/sealed/`, readable only by `gmba final`. That command writes a lock file and refuses a second run. | Makes it *mechanically* impossible to tune on test by accident. | Discipline only. | n/a | `split.load_holdout(..., final=True)`, `FINAL_TEST_LOCK.json` |
| **Everything learned from data uses train users only**: catalog, popularity counts, basket-cap size (P99), supports, all thresholds. | Leakage prevention: test/val users must not shape what the model can recommend. | Catalog from all users (leaks which books test users like). | n/a | `catalog.py`, `transactions.py` |

---

## Week 2: EDA (train users only) and baseline models

All EDA below uses **train users of seed 0 only**, so val keeps an honest view for model selection and test is untouched. (`eda.py` → `eda.json`, `eda_*.png`)

### 2.1 EDA: each technique, why we used it, and what it decided

| # | Technique | Question / hypothesis | Finding | Decision it drove |
|---|---|---|---|---|
| E1 | **Histogram of ratings** of read books | Is "rating ≥ 4" a reasonable *positive* definition, or is the scale compressed? | [S] 5★ 31.6 %, 4★ 33.7 %, 3★ 20.6 %, 1–2★ 7.6 %, unrated 6.5 %. Ratings are strongly left-skewed. | ≥ 4 keeps the 65 % of reads that are clearly positive and excludes the 3★ "okay". 5★ alone is a stricter variant to test (X4). |
| E2 | **CCDF of basket size (log–log)** | Are baskets heavy-tailed, with a few users dominating pair counts? | [S] median 41, P90 212, **P99 733**, max 7,221 books. The **top 1 % of users contribute 52 % of all co-occurring pairs** (but only 13 % of items). | A basket of n books adds n(n−1)/2 pairs, so a handful of power readers would dictate the rules. → **Mining-only cap at the train P99**: books are sampled down and the user is kept. Tested in X1/X2. |
| E3 | **Lorenz curve + Gini of book popularity** | How concentrated are positive ratings? Is popularity a strong baseline? | [S] **Gini 0.73**. The top 1 % of works get 40 % of positive ratings, the top 10 % get 70 %, and 57 % of works have a single positive rating. | (a) Popularity will be a strong baseline, so it's the "single best feature" (baseline 2). (b) Most works can never be frequent. → catalog threshold (E4). (c) Evaluation must report *which* items get recovered (head/torso/tail recall). |
| E4 | **Threshold sensitivity curve** (catalog size vs % positives kept for m = 2…500) | Which m keeps most of the signal with a tractable item space? | [S] m=5 keeps 76 % of positives with 38.7 k works. m=50 keeps 43 % with 3.3 k. The curve is log-linear, with no natural "knee". | [S] uses m = 5 (users are 3 %, so this is ≈ m = 50 at full scale per user). [F] m = 50 is to be confirmed on the full curve. Rules can't reach items below min-support anyway. The catalog matters for the baselines and the evaluation ceiling. |
| E5 | **Edition multiplicity** | Does edition collapse matter? | [S] 88 % of read interactions are on multi-edition works (weighted median 11 editions). | Confirms C2 is essential, not cosmetic. |
| E6 | **Genre bar chart** (share of positives) | Is the data dominated by one genre? | [S] fantasy/paranormal 28 %, romance 17 %, historical/biography 12 %, mystery 12 %, non-fiction 9 %, YA 8 %, children 6 %, comics 4 %, poetry 1 %. | All-genre mining is viable, but fantasy and romance will dominate frequent itemsets. → Cross-genre rule analysis + genre-diversity re-ranking (X5). |
| E7 | **Distinct genres per reader** | Do readers stay in one genre? If so, genre-partitioned mining would suffice. | [S] Median reader (≥ 10 liked books) spans **7 genres**, and 96 % span ≥ 3. | **Mine all genres jointly**, never partitioned by genre. Partitioning would delete the cross-genre rules readers actually exhibit. |
| E8 | **Series share** | Will rules be dominated by sequels? | [S] **57 % of positive ratings are on books in a series.** | Expect many "Book 1 → Book 2" rules. They are correct but *obvious*. → Measure "series-obviousness" and test a series filter (X5). |
| E9 | **Histogram of each user's mean rating** | Do users use the scale differently (rating-scale bias)? | [S] median user mean 4.05. **18 %** of users average ≥ 4.5 (a "4" is lukewarm for them), and 11 % average ≤ 3.5. | Motivates the **B-rel** basket (rating ≥ 4 *and* ≥ the user's own mean), a per-user normalisation tested in X4. |
| E10 | **Number of items that can be frequent at each support** + matrix density | Which support thresholds are feasible and meaningful? | [S] Basket matrix density 0.036 %. Frequent single books: 387 at 2 %, 921 at 1 %, 2,088 at 0.5 %. | Support grid 2 % → 0.1 % (X1/X2). Below that, the item space and itemset counts explode (X1). |
| E11 | **Language share** (data-quality check) | Is the catalog multilingual? | [S] 87 % English variants (eng/en-US/en-GB), 6 % missing. | We keep all languages. Language is not used in mining. Noted as a limitation for non-English readers. |

Figures ([S]): [ratings](figures/sample/eda_rating_distribution.png) ·
[basket sizes](figures/sample/eda_basket_size_ccdf.png) · [popularity Lorenz](figures/sample/eda_popularity_lorenz.png) ·
[catalog threshold](figures/sample/eda_catalog_threshold.png) · [genres](figures/sample/eda_genre_share.png) ·
[genres per reader](figures/sample/eda_genres_per_user.png) · [user mean rating](figures/sample/eda_user_mean_rating.png)

![Basket sizes](figures/sample/eda_basket_size_ccdf.png)

### 2.2 Baseline models (rubric: "random → single best feature → version 1")

Recommenders are scored on the same sealed observed/hidden split. **Recall@10** = hits / min(10, |hidden|). "Train" = 2,000 [S] train users with 20 % of their liked books hidden, but those users' *full* baskets were used in mining. It's the analogue of training error. "Val" = unseen validation users. Mean ± sd over the **3 train/val splits**.

| Rubric step | Model | Why this is the right analogue |
|---|---|---|
| 1. Random guessing | **R0 Random**: uniform over unread catalog works | Uses no information. Shows how hard the task is by chance. |
| 2. Single best feature | **R1 Popularity**: rank by number of train users who liked the work | E3 shows popularity is the dominant single signal (Gini 0.73). It uses one feature per item and nothing about the user. |
| 3. "Version 1", easiest way | **V1 Rules**: association rules with **1-book antecedents**, ranked by **confidence**, min-support 0.5 %, no basket cap, no filtering | Textbook market-basket analysis with default choices. |
| (reference) | **R2 Item co-occurrence**: Σ P(c \| i) over the user's books, top-200 neighbours per item, **no support threshold** | What 1-antecedent rules become as support → 0. It tells us what mining's threshold buys. |

[S] results (`x0_baselines_summary.csv`, figure `x0_baselines.png`):

| Model | Recall@10 train | Recall@10 val | Precision@10 val | HitRate@10 val | Coverage val |
|---|---|---|---|---|---|
| R0 Random | 0.0004 | 0.0004 ± 0.0001 | 0.0003 | 0.003 | 66.7 % |
| R1 Popularity | 0.093 | 0.089 ± 0.003 | 0.068 | 0.365 | 0.09 % |
| R2 Co-occurrence (sum) | 0.187 | 0.147 ± 0.007 | 0.106 | 0.524 | 1.4 % |
| **V1 Rules (conf, 1-book)** | 0.260 | **0.246 ± 0.007** | **0.192** | **0.660** | 2.1 % |

![Baselines](figures/sample/x0_baselines.png)

**Interpretation**
- Random is ~0: with ~39 k candidate works, guessing is hopeless. Any signal is real signal.
- Popularity is 200× random, confirming E3. But it recommends the same ~35 books to everyone (0.09 % coverage).
- **Basic association rules already beat popularity by 2.8× in Recall@10.** Their standard deviation across the 3 splits is tiny (±0.007), so the gap is far larger than split noise.
- Rules also beat unthresholded co-occurrence. The reason is the aggregation, not the support threshold: R2 *sums* conditional probabilities over all of a reader's books, which pushes generally popular co-read books up. V1 takes the *max* (the single strongest rule). X3 tests max vs sum directly.
- **Train vs val gap:** V1 0.260 vs 0.246 (small). R2 0.187 vs 0.147 (larger). Unthresholded co-occurrence memorises the pair counts of the users it was built from more than thresholded rules do. Support acts as regularisation, as X2 shows.

---

## Weeks 3–4: Model improvement and evaluation

> X1–X5 below tune the association-rule recommender. The second round of Weeks 3–4 work is written up separately: [WEEK3.md](WEEK3.md) covers **Model A**, rating prediction for a book the reader names, evaluated on hidden ratings and want-to-read shelves. [WEEK4.md](WEEK4.md) covers **Model B**, with EASE, item-kNN, RP3β, iALS, PureSVD, rank fusion, and a learning-to-rank re-ranker that uses Model A.

### X1: Is frequent-itemset mining feasible, and which algorithm? *[efficiency]*

| What we did | Why | Alternatives | Evidence |
|---|---|---|---|
| Mined B-pos train baskets with **Apriori, FP-Growth and Eclat** (Borgelt's C implementations in `pyfim`) over support ∈ {2, 1, 0.5, 0.25, 0.1 %} × max itemset size ∈ {2, 3} × basket cap {off, P99}, plus a scaling curve over 10/25/50/100 % of baskets. Each run is in a **fresh subprocess**, so wall time and peak RSS belong to that algorithm alone. Any run over 15 min is a recorded failure and lower supports are skipped. | The rubric asks for an *experimentally justified* algorithm, not one that merely runs. | mlxtend (pure Python, needs a dense one-hot table: 15 k × 39 k booleans is fine, 525 k × 50 k isn't); Spark MLlib FP-Growth (cluster-oriented). | `x1_feasibility.csv`, `x1_runtime.png`, `x1_memory.png`, `x1_scaling.png` |
| **Correctness check**: every (algorithm, setting) is fingerprinted and compared with FP-Growth. Unit tests compare all three with a brute-force counter, and pair counts with XᵀX. | Apriori, FP-Growth and Eclat are *exact* algorithms. At the same thresholds they must return identical itemsets, so if they don't, there's a bug. It also means **comparing them as different recommenders would be meaningless**: same itemsets → same rules → same recommendations. They differ only in cost. | n/a | [S] **all 72 runs identical to FP-Growth** (`identical_to_fpgrowth = True`); `tests/test_core.py` |

![Runtime](figures/sample/x1_runtime.png)

[S] findings:
- Itemset counts explode as support falls. At max size 3: 8.0 k itemsets (2 %) → 42 k (1 %) → 218 k (0.5 %) → 1.0 M (0.25 %) → **7.2 M (0.1 %)**. Peak memory grows from ~0.17 GB to ~1.4–1.8 GB.
- **At this scale FP-Growth was *not* the fastest.** At 0.1 % / size 3 (committed run): Eclat 6.2 s, Apriori 6.8 s, FP-Growth 9.7 s. Peak RSS was Apriori 1.84 GB, FP-Growth 1.80 GB, Eclat 1.46 GB. An earlier identical run gave 8.1 / 9.5 / 16.2 s, so wall times vary ±30 % run to run on a laptop, but the *ordering* held in both runs. Textbooks present FP-Growth as the fix for Apriori's candidate explosion, but Borgelt's Apriori uses a prefix tree with item reordering, and with a small item universe and short itemsets (≤ 3) its candidate sets stay manageable. FP-Growth's advantage needs long patterns, which we deliberately cut off. Eclat's vertical tid-lists are the most memory-efficient here. *(Re-check on [F].)*
- Limiting to **itemsets of ≤ 3 books** (antecedents of ≤ 2) is what keeps mining feasible. Size-2 mining at 0.1 % takes ~1 s.
- The basket cap removes 24 % of itemsets at 0.1 % (7.2 M → 5.4 M) and cuts mining time ~20 % for every algorithm.

### X2: Minimum support: accuracy vs coverage vs overfitting *[quality + efficiency]*

AR = rules with ≤ 2-book antecedents, ranked by confidence (max), evaluated with and without the P99 cap.

[S] (`x2_support.csv`, `x2_support.png`), no cap:

| min support | rules | Recall@10 train | Recall@10 val | availability (10 rule recs) | coverage |
|---|---|---|---|---|---|
| 2 % | 20 k | 0.182 | 0.176 | 89.7 % | 0.34 % |
| 1 % | 113 k | 0.223 | 0.215 | 94.3 % | 0.88 % |
| 0.5 % | 595 k | 0.259 | 0.250 | 96.3 % | 2.0 % |
| 0.25 % | 2.9 M | 0.301 | **0.279** | 97.9 % | 4.0 % |
| 0.1 % | 19.8 M | **0.355** | 0.278 | 99.2 % | 7.3 % |
| 0.1 % + **P99 cap** | 14.8 M | 0.345 | **0.286** | 99.2 % | 6.8 % |

![Support sweep](figures/sample/x2_support.png)

**Interpretation**
- Lower support gives more rules, more users served (availability 90 % → 99 %) and more books reachable (coverage 0.3 % → 7 %). Val recall rises until 0.25 %.
- **Overfitting appears below 0.25 %.** Train recall keeps climbing (0.30 → 0.36) while val recall plateaus (0.279 → 0.278). Itemsets supported by only ~15 baskets [S] partly describe *those specific users*. This is the train/val gap the rubric asks us to track. It explains why "mine at the lowest support you can afford" is wrong.
- **The P99 basket cap helps exactly where overfitting starts**: at 0.1 % it raises val recall (0.278 → 0.286) while *lowering* train recall. It acts as regularisation. It stops a few hundred power readers (52 % of all pairs, E2) from manufacturing rules.
- Selected by the pre-declared rule (best val Recall@10 with backfill): **support 0.1 % with cap** [S].

### X3: How to rank: confidence vs lift, max vs sum, 1- vs 2-book antecedents *[quality + interpretability]*

**Design idea (our improvement on the textbook "confidence or lift?" question).** We score a fired rule as `confidence × P(c)^(−β)`.
- β = 0 is **confidence**.
- β = 1 is **lift**, up to a constant, since lift = confidence / P(c).
- Values in between are partial popularity penalties.

That turns a binary choice into a tunable hyper-parameter with one clear meaning: *how much to discount popular consequents*. Aggregation over a user's fired rules is either **max** (the single strongest rule; also the most explainable) or **sum** (evidence accumulates).

[S] validation, support 0.1 % + cap, with backfill (`x3_ranking.csv`, `x3_ranking.png`):

| ranking | antecedents | Recall@10 | NDCG@10 | coverage | popularity pct of recs | torso recall | tail recall |
|---|---|---|---|---|---|---|---|
| **confidence (β=0), max** | **1 book** | **0.300** | **0.317** | 8.0 % | 98.2 | 0.140 | 0.007 |
| confidence, max | ≤ 2 books | 0.286 | 0.289 | 6.8 % | 98.7 | 0.121 | 0.003 |
| confidence, sum | 1 book | 0.150 | 0.160 | 1.6 % | 99.8 | 0.010 | 0.000 |
| β = 0.5, sum | ≤ 2 books | 0.250 | 0.266 | 6.8 % | 98.8 | 0.078 | 0.002 |
| β = 0.5, max | 1 book | 0.184 | 0.180 | 14.8 % | 92.4 | 0.159 | 0.021 |
| **lift (β=1), max** | 1 book | 0.121 | 0.121 | **15.5 %** | **89.2** | 0.115 | **0.025** |

![Ranking](figures/sample/x3_ranking.png)

**Why these results happen**
1. **Confidence beats lift on accuracy, and lift beats confidence on novelty.** Lift divides by P(c), so it promotes rare consequents that a specific antecedent strongly predicts. Those are good discoveries (tail recall 4× higher, coverage 2× higher), but rare books are rarely in anyone's hidden set. The hold-out metric therefore punishes them. This is the classic accuracy/novelty trade-off, made measurable by β.
2. **Max beats sum at β = 0.** Summing confidences over a reader's 50–700 books rewards consequents that are *moderately* likely given *many* books, and those are the generally popular books. Sum-of-confidence drifts back toward the popularity baseline (popularity percentile 99.8, coverage 1.6 %). It's also why the R2 co-occurrence baseline (a sum) lost to V1 (a max) in Week 2. With sum, a moderate popularity penalty (β = 0.5) recovers most of the loss, because the two effects cancel.
3. **2-book antecedents slightly *hurt* (0.300 → 0.286), contrary to the initial plan's expectation.** A 2-book antecedent's support is much smaller than either book's alone. Its confidence is therefore estimated from fewer baskets and is noisier, and noise is biased *upward* among the rules that survive a confidence ranking (winner's curse). With max-aggregation, these over-confident pair rules displace better-estimated single-book rules. They rarely add *new* information: most readers who liked {A, B} already fire A→c and B→c. Practical bonus: 1-book antecedents only need *pairs* to be mined, which is far cheaper (X1).
4. **Selected:** β = 0, max, 1-book antecedents [S]. We keep the β curve as the knob a product would use to trade accuracy for discovery.

### X4: What counts as a basket? *[quality + interpretability; data transformation / normalisation]*

All variants are evaluated against the **same** target: hidden books the user rated ≥ 4. Only the *training transactions* change. Settings are those selected in X2/X3.

[S] (`x4_baskets.csv`, `x4_baskets.png`), validation, with backfill:

| basket = … | baskets | mean size | rules | Recall@10 | coverage | tail recall |
|---|---|---|---|---|---|---|
| **all read books** (B-read) | 14,769 | 96.3 | 1.70 M | **0.310** | **9.6 %** | **0.022** |
| rated ≥ 4 (B-pos, default) | 14,316 | 67.5 | 0.61 M | 0.300 | 8.0 % | 0.007 |
| rated ≥ 4 and ≥ user's mean (B-rel) | 14,288 | 54.6 | 0.37 M | 0.292 | 6.8 % | 0.002 |
| 5 stars only (B-5) | 13,862 | 34.1 | 0.11 M | 0.272 | 4.8 % | 0.000 |

- **Paired bootstrap, B-read − B-pos:** +0.0098 Recall@10, 95 % CI [+0.006, +0.013], 1,000 resamples over the same 4,251 users. The gain is small but real.
- **Why stricter baskets lose:** every filter (≥ 4, 5★, above-own-mean) shrinks baskets. Pair support falls roughly with the *square* of basket size, so fewer pairs clear min-support. B-5 halves the basket and loses 80 % of the rules. Precision of the signal matters less here than the amount of co-occurrence evidence.
- **Why "all read" helps even though the target is "liked":** *what people read together* is strong evidence of *what they'll like together*. Readers rarely finish a book wildly outside their taste, and a 3★ read still shows the book belongs to the reader's "world". It also adds unrated reads (6.5 % of reads, E1).
- **Normalisation result (B-rel):** centring on each user's own scale did not help (0.292 < 0.300). It removes books from generous raters' baskets, and the evidence loss outweighs the de-biasing. We report this as a negative result.
- **Cost we noticed and fixed:** B-read with itemsets of ≤ 3 books produced 82 M rules and 9.7 GB peak RAM even on the sample. Since X3 chose 1-book antecedents, the selected configuration mines **pairs only** (identical rules), giving 1.7 M rules.
- **Selected:** B-read [S]. (Re-check on [F], where B-read's larger baskets also raise mining cost.)

### X5: Series, diversity and the hybrid "ensemble" *[interpretability + quality]*

[S] validation, with backfill (`x5_series_diversity_hybrid.csv`, `x5_series.png`):

| model | Recall@10 | same-series recs | cross-genre recs | genres per top-10 | coverage |
|---|---|---|---|---|---|
| **AR best** (B-read, conf, max, 1-book) | **0.310** | **50.8 %** | 8.9 % | 3.2 | 9.6 % |
| AR best + series filter | 0.108 | 0 % | 12.7 % | 3.8 | 3.6 % |
| AR best + genre MMR (λ = 0.7) | 0.262 | 34.9 % | 18.5 % | **5.8** | 8.3 % |
| AR best + genre MMR (λ = 0.5) | 0.254 | 33.6 % | 19.4 % | 5.8 | 8.2 % |
| R2 co-occurrence | 0.149 | 23.0 % | 12.8 % | 3.2 | 1.5 % |
| R2 + series filter | 0.074 | 0 % | 15.2 % | 3.5 | 1.3 % |
| R1 popularity | 0.091 | 18.5 % | 18.4 % | 3.2 | 0.09 % |
| R1 + series filter | 0.041 | 0 % | 20.6 % | 3.5 | 0.10 % |

![Series](figures/sample/x5_series.png)

**Series ("obvious" recommendations)**
- **Half of the rule-based top-10 lists are books in a series the reader is already reading.** These are mostly the next or previous volume.
- They're *correct*: removing them cuts Recall@10 by **65 %** (0.310 → 0.108). Even popularity loses 55 % from the filter, because sequels of popular series are what readers rate.
- **Interpretation:** a large part of what association rules "discover" on Goodreads is series structure that a reader already knows. Rule-level analysis agrees. Only 2.5 % of all mined rules are series-internal, but **89 % of the 1,000 highest-confidence rules are**. A rule like *"Private #4 → Private #3, confidence 1.00"* is the strongest possible rule and the least useful.
- **Product decision rather than accuracy decision:** offline metrics reward sequels. A real app should *show* the series filter's list (non-obvious discoveries) next to, or instead of, sequels. We report both, and the bundle exposes the filter.

**Diversity (genre MMR)**
- Greedy re-ranking that multiplies a candidate's score by λ for every already-chosen book of the same genre gives **5.8 genres per list (from 3.2)** and doubles the cross-genre share (8.9 % → 18.5 %), for a 15 % loss in Recall@10 (λ = 0.7).
- Accuracy and diversity trade off smoothly. λ is a product knob, not something offline recall can choose.

**Hybrid "ensemble"** (rubric: more advanced methods, ensembles)
- Grid: AR + w_c·co-occurrence + w_p·popularity, scores max-normalised.
- **Every non-zero weight lowered validation recall.** For example, +0.1 popularity gave 0.301 and +0.5 co-occurrence gave 0.253.
- The rule recommender already has 99.7 % availability, so the components can only *displace* good rule-based picks with weaker, more popular ones.
- **Selected weights: (0, 0)**, so the "hybrid" is the AR model. Popularity remains only as backfill for the 0.3 % of users with fewer than 10 rule recommendations.

**Robustness over splits:** AR best, validation Recall@10 = 0.310 / 0.293 / 0.303 on seeds 0/1/2 (mean 0.302 ± 0.009). Every improvement above is larger than this split-to-split variation, except the B-read vs B-pos gap, which is why we bootstrapped it.

### Interpretability: what the rules actually say *[interpretability]*

[S] selected rule set: 1.70 M rules, median lift 4.6 (`rules_top.md`, `rules_genre_flow.png`, `interpretability.json`).

- **The highest-confidence and highest-lift rules are almost all series-internal.** Examples: *"Juxtaposition (Apprentice Adept #3) → Blue Adept (#2)", conf 1.00, lift 509*; *"The Fall (Cherub #7) → The Sleepwalker (Cherub #9)", lift 923*. Lift peaks at rules whose items sit near minimum support. A tiny, committed readership reads *every* volume, and lift ≈ 1/P(c) is huge for rare items. This is why ranking by lift (X3) promotes niche books.
- **Excluding series, the strongest cross-genre rules reveal reading *communities*, not genres.**
  - Romanian school-curriculum classics: *Ion → Moara cu Noroc*, *Baltagul → Pădurea spânzuraţilor*, conf 0.65–0.88, lift > 500.
  - Filipino authors (Bob Ong's *Macarthur → Alamat ng Gubat*).
  - These are national reading lists and language communities that genre labels can't capture. That's exactly the kind of non-obvious structure market basket analysis is for.
![Genre flow](figures/sample/rules_genre_flow.png)

- **58 % of all rules cross a primary-genre boundary.** The genre-flow heatmap shows fantasy as a "hub" consequent from every genre, and romance as the most self-contained genre (≈ 60 % of romance rules lead to romance). This confirms E7: mining genres jointly (not partitioned) keeps the cross-genre rules readers actually exhibit.
- **But cross-genre *recommendations* are rare** (8.9 % of AR top-10s). Confidence ranking favours the strong within-genre and within-series rules. Diversity therefore has to be added deliberately (MMR), which is evidence that "discovering cross-genre relationships" and "maximising recall" are different objectives.

---

### Summary of Weeks 3–4 [S]

| Step | Validation Recall@10 |
|---|---|
| Popularity (baseline 2) | 0.089 |
| V1 rules: 1-book, confidence, support 0.5 % (baseline 3) | 0.246 |
| + support 0.1 % with P99 basket cap (X2) | 0.286 (≤ 2-book antecedents) |
| + 1-book antecedents, max-confidence ranking (X3) | 0.300 |
| + all-read baskets (X4) | **0.310** |
| (series filter / genre MMR / hybrid: product trade-offs, not gains, X5) | 0.108 / 0.262 / 0.310 |

**Answer to the central question:** association rules beat global popularity by **≈ 3.4×** in Recall@10 on held-out users. Both the margin and the explanations are real. But roughly half of that advantage comes from series structure (sequels), and the rules lean heavily on popular books (98th popularity percentile). Popularity is a weak baseline here because Goodreads readers' tastes are highly *specific*: series, communities, curricula. That's exactly what co-occurrence captures and global counts can't.

---

## Week 5: Integration, final test, report

### 5.1 Final-test protocol (fixed before the test set is touched)

1. All choices come from `selected.json`, written by X2–X5 on **validation only**.
2. `python -m gmba final` loads the sealed test hold-out (seed-0 catalog, every eligible test user, not a subsample). It records the git commit and the selected configuration in `FINAL_TEST_LOCK.json`, and evaluates **once**:
   R0 random, R1 popularity, R2 co-occurrence, AR-best, AR-best + series filter, and the best hybrid.
3. It reports every metric for both list types (rules only / with popularity backfill), with bootstrap 95 % CIs. Paired bootstrap differences vs popularity go to `final_vs_popularity.csv`. Slices by observed-history size go to `final_slices.csv`.
4. A second run is refused unless `--force` is given. Any forced re-run must be justified in this log.

### 5.2 Final results

*Pending the full-data run (needs ≥ 15 GB free disk, see §1.4). The sample profile's test set is deliberately left unopened too, so the protocol is exercised only once, on [F].*

### 5.3 Integration (what a future user gets)

`python -m gmba bundle` saves the selected rules, catalog, book→work map and co-occurrence neighbours to `artifacts/full/model_v1/` (no re-mining needed). `python -m gmba recommend <goodreads_export.csv>`:
- maps the export's `Book Id` to works, takes books rated ≥ 4 as the basket, and returns 10 books;
- explains each one: *"Readers who enjoyed “A” and “B” also enjoyed this (41 % of them, 3.2× the usual rate)"*, or says it's a popularity fallback when no rule fired;
- with `--no-sequels`, hides books from series the user already reads.

[S] example: a hand-made export with *Harry Potter #1* (5★), *The Hunger Games* (5★), *The Hobbit* (4★), *To Kill a Mockingbird* (5★), *1984* (4★) and *Twilight* (2★, so not a basket item but excluded from recommendations):

| default | `--no-sequels` |
|---|---|
| Catching Fire, HP #3, HP #2, Mockingjay, HP #4, HP #5, The Fellowship of the Ring, HP #7, HP #6, Animal Farm | Animal Farm, The Great Gatsby, Divergent, The Catcher in the Rye, The Fault in Our Stars, Pride and Prejudice, Lord of the Flies, A Game of Thrones, Romeo and Juliet, The Lion, the Witch and the Wardrobe |

Each line comes with its rule, e.g. *"Readers who enjoyed “1984” also enjoyed this (54 % of them, 3.0× the usual rate)"*. The left column is X5's series finding in one picture: 8 of 10 default picks are sequels. The right column is the classroom-canon and YA communities the rules encode. (*Animal Farm* is labelled "fantasy" by crowd shelves, an example of the genre-label noise noted in Limitations.)

---

## Decisions changed by evidence (how we improved on the initial AI-drafted plan)

The project started from an AI-generated plan. These are the places where looking at the data overturned or sharpened it:

| Initial plan said | What the data / experiments showed | What we did instead |
|---|---|---|
| Series = shared `series_id` in book metadata. | **Series IDs in the crawl are not canonical.** Each Harry Potter volume points to a *different* `series_id` record, all titled "Harry Potter" (400,390 series records collapse to 142,915 distinct title+author series). The first run therefore measured 0 % "same-series" recommendations, which is clearly wrong given that 57 % of liked books are in series. | Series key = normalised series title + author (`metadata.py`). Verified on Harry Potter (all 8 works share one key). |
| Drop users with < 2 positives from mining ("they can't form rules"). | They can't form *pairs*, but they count in the antecedent's support. Dropping them inflates every confidence value. | Keep every basket, including single-book ones (`transactions.py`). |
| Primary genre = argmax of genre votes. | `fiction` wins the argmax for 211 k works because it's an umbrella shelf. | Most-voted *specific* genre; `fiction` only as a last resort (C6). |
| FP-Growth will be the fastest algorithm. | [S] With itemsets capped at 3 books, Borgelt's Apriori and Eclat matched or beat FP-Growth (X1). | Report it as a finding. FP-Growth's advantage needs long patterns, which our design deliberately excludes. |
| Lower support ⇒ more rules ⇒ better. | [S] Val recall plateaus below 0.25 % while train recall keeps rising (X2). | Track train-vs-val. The basket cap acts as regularisation at low support. |
| 2-book antecedents should beat 1-book ones (more context). | [S] They slightly *lower* Recall@10 (0.300 → 0.286): confidences estimated from small pair supports are noisy and inflated (X3). | Use 1-book antecedents, so only itemsets of ≤ 2 books need mining. The rules are identical and the memory far lower (sample: 82 M → pair-only rules for the B-read basket). |
| Comparing "confidence vs lift" as a binary choice. | Lift = confidence / P(c), so the two are ends of one scale. | Introduced β (popularity penalty) as a hyper-parameter and showed the accuracy ↔ novelty curve (X3). |
| Baskets should hold only *liked* books (≥ 4★), and 5★ / user-normalised baskets should be cleaner. | [S] More co-occurrence evidence beats a cleaner signal: all-read baskets are best (+0.010, CI [0.006, 0.013]), and 5★ and user-normalised baskets are worse (X4). | Mine all-read baskets, evaluate on liked books. |
| An ensemble (rules + co-occurrence + popularity) should beat any single model. | [S] Every non-zero ensemble weight lowered recall (X5). Rules already serve 99.7 % of users, so the extra components only displace good picks. | Keep pure rules; popularity only as backfill. |
| Series filtering is a minor clean-up. | [S] Half of all rule recommendations are same-series, and they carry 65 % of the hits (X5). | Treat series as a headline finding and expose the filter as a product option, not a default. |
| Sum of evidence over all fired rules is the natural recommender score. | [S] Summing confidences over large baskets drifts back to popularity (coverage 1.6 %, Recall 0.150 vs 0.300 for max). | Max aggregation (one rule, one explanation). |

## Team contributions and our own brainstorming

> *To be written by the team.* For example: which ideas came from us (rather than an AI
> suggestion), alternatives we argued about, what we would do with more time, and the
> division of work between data prep, mining and evaluation. This section is intentionally
> left for the team: it must reflect your own reasoning, not generated text.

## Limitations and threats to validity

- **No timestamps** → random hold-out within each user, not "what will they read next". Rules may partly reflect reading *order* that a random split doesn't respect.
- **Missing ≠ negative.** A recommended book the user hasn't rated might be one they'd love. Precision is therefore a lower bound, and all metrics favour books that many people rate (popularity bias in the *evaluation*, not just in the models). We report head/torso/tail recall to make this visible.
- **Catalog ceiling.** [S] 27 % of validation users' liked books are outside the train catalog and can't be recovered by any model.
- **2017 snapshot, public profiles, ~87 % English.** Results may not transfer to current readers or other languages.
- **Genre labels are crowd shelves**, coarse (10 classes) and noisy. Series matching by title + author can miss multi-author series and, rarely, merge namesakes.
- **[S] vs [F].** The development sample has 3 % of users. Absolute supports, itemset counts and runtimes scale with N, so conclusions are confirmed on [F] before the report is final.
