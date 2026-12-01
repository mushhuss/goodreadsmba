# Weeks 1 & 2: Project Design, Data Collection, Cleaning, EDA and Baselines

**Project:** book recommendations from association rules mined on Goodreads readers' "baskets" of books.
**Dataset:** UCSD Goodreads Book Graph: 228,648,342 user–book interactions, 876,145 users, 2,360,650 book editions, all genres.

This document answers the Week 1 and Week 2 milestones point by point. For each step it says what we did, why we did it (the argument), and what changed as a result. The numbers come from [`results/sample/`](results/sample/) and the figures from [`figures/sample/`](figures/sample/). The full design log with alternatives and bias notes is [`PROJECT_LOG.md`](PROJECT_LOG.md).

> **Which numbers are these?**
> - **[F]** means the check ran on the full files.
> - **[S]** means the development sample: a fixed random 3 % of *users* (26,316 users, 6.78 M interactions). The whole pipeline ran end to end on it.
>
> We sampled users, not rows, so every basket is complete. Sampling rows would break baskets apart and destroy the co-occurrence we are trying to mine. The full run (`python -m gmba all`) uses the same code. It is waiting for disk space, since the laptop had 2 GB free.

---

# Week 1: Project design and data collection (and cleaning)

## 1. Project design: what we are predicting

| Question | Our answer | Why |
|---|---|---|
| What is one data point? | One **user's basket**: the set of distinct books ("works") the user read and liked (rated ≥ 4★). | Market basket analysis needs transactions. A reader's shelf of liked books is the natural transaction, and the books are the items. |
| What are the "features"? | The books already in the basket. Each of the ~39 k catalog books is a binary feature: in the basket or not. | Association rules use the basket itself as the input: *{A} → C*. Metadata (genre, series, language) is used for **analysis and re-ranking**, not as predictors. |
| What is the target? | For a new reader, the liked books they haven't told us about. We hide 20 % of a held-out user's liked books and check whether the top-10 recommendations recover them. | This mirrors the product: a user shows us some of their books and we suggest others. |
| What we do **not** claim | "What will they read next." | The interactions CSV has **no timestamps**, so there is no order to predict. |
| Is it big enough? | [F] 228.6 M interactions → ≈ 525 k training baskets. [S] alone has 15 k training baskets and 2.2 M liked user–book pairs. | Both are far above the 25 k-point minimum. |

### Can this data reasonably predict the target?
We checked this before investing in mining:
- **Popularity is concentrated.** Gini = 0.73 [S], so there is shared taste to exploit (see E3).
- **Readers co-read across genres and series**, which gives co-occurrence structure to mine (E7, E8).
- **The data supports frequent items.** 2,088 books are liked by ≥ 0.5 % of readers [S], so frequent itemsets exist at sensible supports (E10).
- **The first baseline settled it.** Even simple rules recover 25 % of hidden books, against 0.04 % for random guessing (Week 2 baselines).

## 2. Data collection: what we could access

| What we did | Why |
|---|---|
| Used the **UCSD Goodreads Book Graph** (Wan & McAuley, RecSys 2018; Wan et al., ACL 2019), which is released for academic research. | Goodreads stopped giving out public API keys in December 2020. Scraping violates its terms of service and is blocked by bot detection. The UCSD crawl is the largest Goodreads dataset we can legally use. |
| Rejected the alternatives. | Scraping is against the terms and unethical. Book-Crossing is much smaller (1.1 M ratings) and dates from 2004. Amazon reviews describe purchases, not reading. |
| Checked for legally protected data. | There is none. User IDs are anonymised hashes, with no names, locations or demographics, and we never try to re-identify anyone. Raw data stays in `data/` (git-ignored) and is not redistributed. |
| Planned how a real user gets their data in: the **Goodreads "Export Library" CSV**. | Without an API, the export is the only reliable way to get someone's history. Its `Book Id` column is the same Goodreads ID used in the dataset. |

**Limits we accepted:**
- The data is a 2017 snapshot of public profiles, so newer books are missing.
- Public-profile users may differ from the average reader.

## 3. Checking that the files were complete

An earlier download had failed with *"No space left on device"*, so we could not assume the files were intact.

| File | Check | Result |
|---|---|---|
| `goodreads_interactions.csv` (4.3 GB) | Count every line and compare to the documented count; check the last line is whole | [F] **228,648,342 rows, an exact match** |
| `book_id_map.csv`, `user_id_map.csv` | Row counts | [F] 2,360,650 and 876,145, exact matches |
| The four `.json.gz` metadata files | `gzip -t`, which verifies the checksum over the whole file | [F] all pass |

**Why these checks:** a truncated gzip file fails its checksum, and a truncated CSV is short or ends in a partial row. Both checks read every byte, whereas looking at the first few lines (`head`) would prove nothing.

## 4. Getting the data into tabular form

| Raw form | What we did | Why |
|---|---|---|
| 4.3 GB interactions CSV | Converted **once** with DuckDB to compressed Parquet with small integer types (int32 IDs, int8 flags) | 228 M rows need ~9 GB as a pandas DataFrame and would not fit in 16 GB RAM alongside everything else. DuckDB streams the file under an 8 GB memory cap and spills to disk. Later steps read only the columns they need. [S] 6.78 M rows → 21 MB in 96 s at 0.8 GB peak RAM. |
| 2 GB gzipped JSON of books | Kept only ID, work ID, title, first author, series IDs, language, year, pages and ratings count | Descriptions and shelf lists are ~90 % of the bytes and are not used to mine baskets. The result is 115 MB. |
| Genre votes (a JSON dict) | Turned into 10 fixed integer columns | The dict always has the same 10 genre keys, so a flat table is simpler and faster than a map column. |
| Series and works JSON | Converted to tables | Needed to merge editions (§6, C2) and detect sequels. |

## 5. Basic inspection (validity only, before splitting)

Following the guidance to *"split the reserve test set after some basic inspection but before any serious EDA"*, in Week 1 we only checked whether the data was **valid**. We did not look at distributions or at relationships to the target. (Script: `inspect_data.py` → [`inspection.json`](results/sample/inspection.json).)

| Check | Result | Consequence |
|---|---|---|
| Missing cells | [S] 0 | No imputation needed |
| Impossible values (rating not 0–5, read flag not 0/1) | [S] 0 | Nothing to correct |
| Duplicate (user, book) rows | [S] 0 | Already one row per user–edition |
| Rated but marked unread | [S] 0 | A rating implies the book was read. Our rule handles it anyway in case the full data differs. |
| Reviewed but not read | [S] 6,218 | Harmless, because reviews are not used |
| Book IDs with no match in the ID map or metadata | 0 % | Every interaction joins to a title |
| Books without a "work" ID | 524 of 2.36 M (0.02 %) | Each becomes its own work (C7) |
| **What the rows actually are** | [S] **49.9 % "want to read"** (not read, not rated) · 3.3 % read but unrated · 46.8 % rated 1–5 | Half the file is intent, not reading. This led to C5. |

## 6. Cleaning: what we changed about the data

| # | What we changed | Before → after [S] | Why (argument) |
|---|---|---|---|
| C1 | **Fixed the ID system.** The interactions file uses a CSV row index as its book ID, which is different from the Goodreads ID used by the metadata. We map index → Goodreads ID → work. | 100 % joined | Joining on the raw ID gives no error but attaches the **wrong titles**. Every downstream result would be meaningless. |
| C2 | **Merged editions into one "work."** The hardcover, paperback, Kindle and translated editions of a book become one item. | 2.36 M editions → 1.52 M works | Without it, (a) a book's popularity is split across editions, so each edition can fall below the support threshold, and (b) rules like *"Harry Potter 1 (paperback) → Harry Potter 1 (Kindle)"* would appear. EDA E5 later showed **88 %** of reads are of multi-edition books, so this affects almost every basket. |
| C3 | **Removed the duplicates the merge created.** We keep one row per (user, work). *Read* means any edition was read, and the rating is the highest non-zero rating. | 35,448 pairs merged; 4,617 (0.14 %) had conflicting ratings | A basket is a set, so a book can appear only once. Taking the max is simple and affects just 0.14 % of pairs. A mean would create 4.5★ ratings that don't exist, and "latest rating" is impossible without timestamps. |
| C4 | **Treated rating 0 as "not rated," never as "disliked."** | 220,045 read-but-unrated rows kept as unrated | Goodreads stores "no rating" as 0. Treating it as a low score would turn 220 k reads into **fake negatives**. Missing is not negative. |
| C5 | **Dropped "want to read" rows** (not read and not rated). | 6.73 M → **3.38 M** user–work rows; 1,166 shelve-only users drop out | Shelving a book is an intention, not reading or liking. Keeping these rows would mine people's to-read lists, not their tastes. |
| C6 | **Assigned each work a primary genre:** its most-voted *specific* genre, with "fiction" used only if nothing else has votes. | — | "Fiction" is an umbrella shelf on most novels. A plain argmax labels 211 k works just "fiction", which hides fantasy vs. romance. Genre is used only for analysis and re-ranking, never to build baskets, so this choice cannot bias the rules. |
| C7 | **Gave books with no work ID their own work** (key = −book_id). | 524 books kept | Dropping them would lose real reads for no benefit. |
| C8 | **Grouped series by normalised series title + author**, not by series ID. *(Found in Week 3, then applied back to the data.)* | 400,390 series IDs → 142,915 real series | We first used series IDs and detected **zero** sequel recommendations, even though 57 % of liked books are in a series. Each Harry Potter volume points to a *different* series ID in the crawl. The professor noted that problems found later can be cleaned later, and this is one of them. |

**Not changed, on purpose:**
- **Outliers (huge baskets).** We did not remove them in Week 1, because we wanted to study them in EDA first (E2).
- **Rare books.** We did not delete them yet. The catalog threshold is computed from training users only, so it has to come *after* the split.

## 7. Reserving the final test set

| What we did | Why |
|---|---|
| **Split by user.** 20 % of users go to test, drawn once with a fixed seed (`seed_test = 20261123`). A user's whole basket goes to one side only. | The data point is a user's basket. Splitting individual interactions would put half a user's books in training, so the rules would already "know" that user's taste. That is leakage. |
| Split the remaining 80 % into **train (60 %) and validation (20 %) three different ways** (3 seeds). The test users never change. | The rubric asks us to "try a few different splits." Three seeds show how much results move between splits. |
| **Hid part of each evaluation user's basket.** For every validation/test user with ≥ 5 liked catalog books, a random 20 % (at least 1) is hidden. This is generated once and saved. | Every model sees exactly the same input and answer key, so comparisons are paired and fair. Requiring ≥ 5 guarantees at least 4 observed books and 1 hidden. |
| **Sealed the test answer key.** It lives in `processed/sealed/`. Only the `gmba final` command can read it, and that command writes a lock file and refuses to run twice. | This makes it mechanically impossible to tune on the test set by accident, instead of relying on discipline. |
| **Computed everything learned from data on training users only:** the catalog, popularity counts, basket-size cap and every threshold. | If test or validation users shaped the catalog, they would influence what the model is able to recommend. |

[S] result: 25,150 users → **15,058 train / 5,010 validation / 5,082 test** (seed 0). Of the validation users, 4,251 were eligible for scoring.

**Why test is reserved *before* EDA:** EDA decisions (thresholds, caps, which basket variants to try) are a form of fitting. If we looked at test users while making them, the final test would be optimistic. Following the [stats.stackexchange discussion](https://stats.stackexchange.com/questions/424263/should-exploratory-data-analysis-include-validation-set) and the course guidance, we ran only validity checks on the whole dataset (§5). All serious EDA in Week 2 uses **training users only**. Validation is excluded too, so it stays an honest set for model selection.

---

# Week 2: EDA and baseline models

All EDA uses **seed-0 training users only** (script `eda.py` → [`eda.json`](results/sample/eda.json) and `eda_*.png`). Each technique below started with a question, and each finding led to a decision.

## 1. EDA: what we explored and what it decided

| # | Technique | Question / hypothesis | Finding [S] | What we did because of it |
|---|---|---|---|---|
| E1 | **Histogram of ratings** ([fig](figures/sample/eda_rating_distribution.png)) | Is "rating ≥ 4" a sensible definition of *liked*? | Ratings skew high: 5★ 31.6 %, 4★ 33.7 %, 3★ 20.6 %, 1–2★ 7.6 %, unrated 6.5 %. | "Liked" = ≥ 4★ keeps the clearly positive 65 % of reads and excludes the "it was ok" 3★ ratings. 5★-only became a variant to test later. |
| E2 | **Basket-size distribution** on a log–log tail plot ([fig](figures/sample/eda_basket_size_ccdf.png)) | Do a few heavy readers dominate the data? | Very heavy tail: median 41 liked books, 90th percentile 212, **99th percentile 733**, max 7,221. **The top 1 % of users produce 52 % of all book pairs.** | A basket of *n* books adds *n(n−1)/2* pairs, so a handful of power readers would dictate the rules. → **Cap baskets at the 99th percentile, for mining only.** Their books are sampled down at random and the user is kept. This is outlier treatment without deleting anyone. |
| E3 | **Lorenz curve and Gini of book popularity** ([fig](figures/sample/eda_popularity_lorenz.png)) | How concentrated is liking? Will popularity be a strong baseline? | **Gini 0.73.** The top 1 % of books get 40 % of positive ratings and the top 10 % get 70 %. **57 % of books are liked by only one person.** | (a) Popularity is the obvious single-feature baseline. (b) Most books can never be "frequent," so a catalog threshold is needed (E4). (c) Evaluation must show *which* books get recovered (popular vs. niche). |
| E4 | **Threshold sensitivity curve**: catalog size vs. % of ratings kept ([fig](figures/sample/eda_catalog_threshold.png)) | Where do we cut rare books? | Keeping books liked by ≥ 5 training users keeps **76 %** of positive ratings with 38.7 k books. At ≥ 50 it keeps 43 % with 3.3 k. There is no natural "knee." | Minimum = 5 users on the 3 % sample, which is roughly 50 at full scale. |
| E5 | **Editions per book** | Does merging editions matter? | **88 %** of reads are of books with several editions (weighted median 11 editions). | Confirmed the edition merge (C2) is essential, not cosmetic. |
| E6 | **Genre bar chart** ([fig](figures/sample/eda_genre_share.png)) | Is one genre dominant? | Fantasy/paranormal 28 %, romance 17 %, history/biography 12 %, mystery 12 %, non-fiction 9 %, YA 8 %, children 6 %, comics 4 %, poetry 1 %. | Every genre has enough data, but fantasy and romance will dominate frequent itemsets. → Planned a cross-genre analysis and genre-diversity re-ranking. |
| E7 | **Distinct genres per reader** ([fig](figures/sample/eda_genres_per_user.png)) | Do readers stay in one genre? If so, mining each genre separately would be enough. | The median reader (≥ 10 liked books) spans **7 genres**, and 96 % span ≥ 3. | **Mine all genres together.** Splitting by genre would delete the cross-genre patterns readers actually show. |
| E8 | **Share of liked books in a series** | Will rules be mostly sequels? | **57 %** of liked books are in a series. | Expect many "Book 1 → Book 2" rules: correct but obvious. → Measure the "sequel share" of recommendations and test a no-sequels filter. |
| E9 | **Histogram of each user's average rating** ([fig](figures/sample/eda_user_mean_rating.png)) | Do users use the 5-star scale differently? | Median user average 4.05. **18 %** of users average ≥ 4.5, so a 4★ from them is lukewarm. **11 %** average ≤ 3.5. | Motivated a *per-user normalised* basket: ≥ 4★ **and** ≥ the user's own average. This is a normalisation step, tested in Week 3–4. |
| E10 | **Frequent books at each support level** plus matrix density | Which support thresholds are feasible and meaningful? | The user × book matrix is **99.96 % empty**. Books liked by ≥ 2 % of readers: 387; ≥ 1 %: 921; ≥ 0.5 %: 2,088. | Chose the support grid of 2 % down to 0.1 %. Below that, itemset counts explode. |
| E11 | **Language share** (data-quality check) | Is the catalog multilingual? | 87 % English variants (eng / en-US / en-GB), 6 % missing. | Kept all languages, since language is not used to mine. Recorded as a limitation. |

![Basket size distribution](figures/sample/eda_basket_size_ccdf.png)

### How this covers the purposes of EDA

| EDA purpose (rubric) | Where we did it |
|---|---|
| Basic exploration and visualisation (histograms, scatterplots…) | E1, E2, E6, E7, E9 histograms and distributions; E3 Lorenz curve; E4 threshold curve |
| **Detecting issues:** missing values, outliers, skew, sparse / redundant / uninformative features | Missing: none (Week 1 §5). Outliers and skew: heavy-tailed baskets (E2). Sparse: 99.96 % empty matrix and 57 % one-person books (E3, E10). Redundant: editions duplicating works (E5). Uninformative: the "fiction" genre label (C6). Inconsistent scale: user rating habits (E9). |
| **Relations between features and to the target** | Popularity concentration predicts what people like (E3). Genre mixing within a reader (E7). Series membership as a strong link between books (E8). |
| **Forming hypotheses** to test later | H1: heavy readers distort rules, so capping helps (E2). H2: popularity is a strong baseline (E3). H3: sequels will dominate rules (E8). H4: per-user normalisation gives cleaner baskets (E9). H5: lower support gives better recall until it overfits (E10). |
| **Outside research** | The Goodreads API shutdown; the UCSD papers describing the crawl; standard market basket analysis (Agrawal & Srikant's Apriori, Han's FP-Growth, Zaki's Eclat); the stats.SE thread on EDA and data splits. |

**Hypotheses we had to revise later:**
- **H1 held.** The cap reduced overfitting.
- **H2 held.**
- **H3 held strongly.** About half of rule recommendations are sequels.
- **H4 failed.** Normalised baskets were *worse*, because they throw away co-reading evidence.
- **H5 held.** Validation recall levelled off below 0.25 % support while training recall kept rising.

## 2. Baseline models

The rubric's sequence is random → single best feature → "version 1." In market basket analysis the "features" are the books in a reader's basket, so the steps map as follows:

| Rubric step | Our model | Why it is the right analogue |
|---|---|---|
| 1. Random guessing / dummy | **R0 Random**: recommend 10 random unread catalog books | Uses no information. Shows how hard the task is by chance. |
| 2. Single best feature | **R1 Popularity**: recommend the 10 books liked by the most training users | E3 shows popularity is the strongest single signal (Gini 0.73). It uses one number per book and nothing about the user. |
| 3. "Version 1," the easiest way | **V1 Rules**: textbook association rules with a 1-book antecedent (*{A} → C*), ranked by confidence, min support 0.5 %, no basket cap, no filters | The simplest version of market basket analysis, with default choices everywhere. |
| (reference) | **R2 Item co-occurrence**: add up P(C \| A) over all the user's books, with no support threshold | Shows what rules turn into without a support threshold, which tells us what the threshold contributes. |

### How V1 handles the rubric's feature-preparation steps
- **Feature selection.** The **support threshold** is the feature selection: only books liked by ≥ 0.5 % of readers can appear in a rule. The catalog threshold (E4) removes books too rare to learn from.
- **Difficult features left out of V1.** Genre, series, language, rating strength, 2-book antecedents and the normalised baskets were all set aside. Weeks 3–4 test each one as an improvement.
- **Data type transformations.** Each basket is one-hot encoded into a sparse binary user × book matrix (CSR format), the standard transaction format for mining. Book IDs become dense integers 0…N−1.
- **Imputation.** None was needed, since there are no missing cells. Rating 0 is deliberately *not* imputed: it means "unrated," and the book is simply not counted as liked.

### Train vs. validation results across 3 splits [S]

- **Recall@10** is the share of a user's hidden liked books (up to 10) found in their top-10.
- **"Train"** means 2,000 training users with 20 % of their liked books hidden. Their full baskets *were* used for mining, so this is the analogue of training error.
- **"Validation"** means unseen users.
- Values are the mean ± standard deviation over the 3 train/validation splits ([`x0_baselines_summary.csv`](results/sample/x0_baselines_summary.csv)).

| Model | Recall@10 train | Recall@10 validation | Precision@10 val | Hit rate@10 val | Catalog coverage val |
|---|---|---|---|---|---|
| R0 Random | 0.0004 | 0.0004 ± 0.0001 | 0.0003 | 0.3 % | 66.7 % |
| R1 Popularity | 0.093 | 0.089 ± 0.003 | 0.068 | 36.5 % | 0.09 % |
| R2 Co-occurrence | 0.187 | 0.147 ± 0.007 | 0.106 | 52.4 % | 1.4 % |
| **V1 Rules** | **0.260** | **0.246 ± 0.007** | **0.192** | **66.0 %** | 2.1 % |

![Baselines](figures/sample/x0_baselines.png)

### What the baselines tell us
- **Random scores about 0.** With ~39 k candidate books, guessing is hopeless, so anything above it is real signal. That answers "how predictable is the data": it is clearly predictable.
- **Popularity is about 200× random**, confirming E3. But it gives everyone the same ~35 books (0.09 % coverage) and finds nothing personal.
- **The simplest association rules beat popularity by 2.8×**, and two-thirds of users get at least one hit. The spread across the 3 splits (± 0.007) is tiny next to the gap, so the result is not split noise.
- **Rules beat unthresholded co-occurrence** (0.246 vs. 0.147). R2 *sums* evidence over every book a reader has, which drifts back toward generally popular books. V1 uses the single strongest rule. (Weeks 3–4 tested max vs. sum directly: max won, 0.300 vs. 0.150.)
- **Train vs. validation gap:** V1 0.260 vs. 0.246 (small); R2 0.187 vs. 0.147 (larger). Without a support threshold, co-occurrence memorises the users it was built from. **The support threshold acts as regularisation**, which motivated the support sweep in Week 3.

---

## How we went beyond the initial (AI-drafted) plan in Weeks 1–2

The project began from an AI-generated plan. We checked each of its assumptions against the data, and these are the places where the data changed it:

| The plan assumed | The data showed | What we did instead |
|---|---|---|
| Series = shared series ID | Each volume of a series has its own ID, so we found 0 sequels when 57 % of liked books are in a series | Series = normalised title + author (C8) |
| Primary genre = most-voted genre | "Fiction" wins for 211 k works because it is an umbrella label | Most-voted *specific* genre (C6) |
| Drop users with only one liked book from mining ("they can't form rules") | They can't form pairs, but they count toward each book's support. Dropping them inflates every confidence. | Keep every basket |
| "Rating ≥ 4 is clean, and 5★ or user-normalised baskets are cleaner" | EDA motivated testing it (E1, E9). Weeks 3–4 showed the cleaner baskets lost too much evidence. | Recorded as a tested hypothesis, not an assumption |
| The full dataset can be processed directly | 2 GB of free disk | Built and validated everything on a 3 % *user* sample, with a disk guard on the full run |

> **Team brainstorming (to be written by the team):** which ideas were ours rather than the AI's, which alternatives we argued about, and how the work was divided. We left this blank on purpose, because it has to reflect our own reasoning.
