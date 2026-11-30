# Week 3: Model A, "How much would this reader like *this* book?"

**Where we were after Weeks 1–2.** We had one kind of model: association rules that turn a reader's basket of liked books into a top-10 list. The best tuned version recovers **31 % of a reader's hidden liked books** (Recall@10 0.310, popularity 0.089). That model can only answer *"what should I read?"*

**What the professor asked for next.**
1. *"Instead of just here's what we recommend, given someone's reading habits, what would you think they'd rate another given book."*
2. *"Take out some of the books they did rate and see if our algorithm would recommend them or not."*
3. *"Try to predict ratings on what they 'want to read'."*

**What we built.** We split the work into two model types, one per week:

| | Week 3: **Model A** (this document) | Week 4: **Model B** ([WEEK4.md](WEEK4.md)) |
|---|---|---|
| Question | *"I'm thinking of reading X. Will I like it?"* | *"What should I read next?"* |
| Input | The reader's history **with star ratings** (a Goodreads export) | Same history |
| Output | **Predicted stars (1–5) and P(rating ≥ 4)** for any book the reader names, plus the most similar book they already rated, as an explanation | A ranked top-10 list |
| How we score it | Hide 20 % of each reader's **rated** books (good *and* bad ratings) and predict the stars | Hide 20 % of each reader's **liked** books and check the top-10 |
| Professor's want-to-read idea | Do readers' want-to-read books get higher predicted ratings than comparable books they ignored? | Do the top-10 lists contain books from the reader's want-to-read shelf? |

Model A is the easier model to evaluate, because every hidden rating is a ground-truth number. It is also the "recommendation score" a user would see when they pick a book.

> All numbers are **[S]**: the 3 % user sample from Weeks 1–2, seed 0, unless marked otherwise. Result files are in [`results/sample/`](results/sample/) (`w3_*`) and figures in [`figures/sample/`](figures/sample/) (`w3_*`). Code: `src/gmba/w34/` (`bookmeta.py`, `data.py`, `features.py`, `rating.py`, `exp_w3.py`).

---

## 1. Evaluation design (decided before running anything)

### 1.1 The test: hide ratings, predict them
- For every validation reader with ≥ 5 rated catalog books, we hide a random 20 % of their **rated** books, of any star value, and ask the model to predict the stars from the other 80 %.
- This is the professor's "take out some of the books they did rate" test, applied to ratings rather than to lists.
- Unlike the Week 2 test, which hid only liked books, it includes 1–3★ books. A model that tells someone they'll love a book they'd rate 2★ is penalised.
- Hidden ratings: 5★ 35.6 %, 4★ 36.2 %, 3★ 20.8 %, 2★ 5.5 %, 1★ 1.9 % (`w34_data_s0.json`).

### 1.2 Who is used for what
This protocol is stricter than Weeks 1–2's, because stacking models on top of other models makes leakage easy.

| Group [S] | Readers | Used for | Why |
|---|---|---|---|
| **fit** | 11,769 train users | Fitting every base model (book averages, biases, similarities, factors, co-occurrence) | |
| **stack** | 3,000 train users, **never** in any base fit | Their hidden ratings (62,263) are the training rows for the stacked models (Ridge, Random Forest, GBM) | If the GBM learned from base-model predictions on ratings the base models had already seen, it would learn to trust them far too much. Keeping these users out of the base fit means stacked models train on honest, out-of-sample predictions. |
| **val-tune** | 2,207 validation readers (42,912 hidden ratings) | Choosing **every** hyper-parameter | |
| **val-report** | 2,145 validation readers (46,084 hidden ratings) | **Every number in this report** | No choice was made by looking at them, so the numbers aren't optimistic. |
| test | sealed | not touched | Same rule as Weeks 1–2 |

- **New readers are "folded in", never trained on.** A validation reader's personal parameters are computed *only* from their own observed ratings at prediction time, using the frozen book-side model: their rating bias, their latent factors, and which of their books are similar to the target. That's exactly what happens when a new person uploads a Goodreads export, which makes this a deployment-realistic test.
- Robustness: the selected configuration is re-run on seeds 1 and 2 (different train/validation users).

### 1.3 Metrics, and why several
| Metric | What it answers | Why we need it |
|---|---|---|
| **RMSE** (stars) | How far off is the predicted rating, on average (big misses penalised)? | The standard rating-prediction metric |
| **MAE** (stars) | Typical size of a miss | Easier to explain: "off by about half a star" |
| **AUC (liked)** | If we take one book the reader rated ≥ 4 and one they rated ≤ 3, how often does the model score the liked one higher? | The user really asks "will I like it?". AUC measures that ranking directly and ignores scale offsets. |
| **Concordance** (within reader) | For two of *the same reader's* hidden books they rated differently, how often does the model order them the same way? | The product scenario: a reader choosing *between* books on their list. A global metric can look good just by knowing that some readers rate everything high. This one can't. |
| **Call accuracy / precision / dislike recall** | If we show "you'll like it" when the prediction is ≥ 3.5★ (or P(like) ≥ 0.5): how often is that right, and how many of the books they *didn't* like do we warn them about? | Turns the score into the decision a user acts on |
| **Brier score + calibration curve** | When we say "80 % chance you'll like it", is it right 80 % of the time? | A displayed probability has to mean what it says |

---

## 2. Data preparation

### 2.1 Data integration: fields the Week 1 ingest left out
Week 1 kept only the columns needed to build baskets. For rating prediction we went back to the raw files (`bookmeta.py`). Both files are streamed once, and a regular expression on `book_id` skips the ~98 % of lines outside our catalog. It finished in 75 s.

| Source | What we extracted | Coverage [S] | Why it should help |
|---|---|---|---|
| `goodreads_book_works.json.gz` | **Goodreads-wide** ratings count, average and star distribution per work (share of 5★, share of 1–2★) | 45,136 / 45,139 catalog works | Our book averages come from ~12 k sampled readers, so many books have < 10 ratings. Goodreads' own average uses *all* of its users, which makes it a much less noisy estimate of quality. |
| `goodreads_books.json.gz` | **User shelf tags** ("dystopian", "vampires", "classics", "book-club"…) with counts | 45,042 works | Crowd-sourced content labels, far richer than the 10 coarse genres |
| same | **Descriptions** (publisher blurbs) | 43,029 works | Content text, an alternative to the shelf tags |
| same | Page count and publication year | 89 % / 84 % | Simple book attributes |

**Leakage check on integrated data.**
- The Goodreads-wide average also includes our validation readers' own ratings. The median catalog book has 5,796 Goodreads ratings (10th percentile: 1,846), so one reader's influence is tiny.
- We still ran the model *without* these features (ablation, §4.3). They are a small help, not the source of the gains.

### 2.2 New cleaning issue found (C9)
- Building genre shares showed that **12,917 works (0.85 %) have *negative* genre vote counts** in the raw metadata, for example "mystery: −1", which then gave shares of −2.0 and +2.0.
- These look like net up/down-vote tallies.
- A negative share is meaningless, so we **clip votes at 0** before normalising (`features.py`).
- The Week 1 primary-genre rule (C6) was unaffected, because it takes the arg-max.

### 2.3 Feature engineering (48 features in six groups)
Every feature for a (reader, book) pair is computed from the reader's **observed** history and **fit-user** statistics. The hidden rating is never used.

| Group | Features | Rubric technique |
|---|---|---|
| **Book** (22) | Bayesian-shrunk book mean, log number of ratings, rating spread, share of readers who liked it, log popularity, Goodreads-wide average / log count / 5★ share / 1–2★ share, log pages, year, in-series flag, 10 genre-vote shares | **Numeric transforms**: log of every count, since counts are heavy-tailed (Week 2 E3). **Shrinkage**: a book with 3 ratings of 5★ is *not* a 5.0 book. We pull it toward the global mean, `(Σr + 10·μ)/(n + 10)`. |
| **User** (6) | Number rated and read, mean, standard deviation, share of ratings ≥ 4, **folded-in rating bias** | **Normalisation**: E9 in Week 2 showed that 18 % of readers average ≥ 4.5★ and 11 % average ≤ 3.5★. The bias puts every reader on a common scale. |
| **Collaborative** (6) | Baseline prediction, item-kNN prediction + its evidence (sum of similarities, number of neighbours, max similarity), MF prediction | Outputs of models A2–A4 (§3) used as features: **stacking** |
| **Content** (5) | Content-kNN prediction and max similarity; similarity of the book to the reader's *liked* books and to their *disliked* books (shelf-tag embeddings); genre-profile cosine | **Features left out of the simpler models because they were hard to use**: free-text tags → TF-IDF → 64-dim SVD embedding |
| **Personal** (6) | How many books by the **same author** the reader rated, and how far above or below their own average they rated them. The same for **same series** and **same primary genre**. | **Replacing a high-cardinality category with a relevant statistic**: author ID has ~10 k values and series ~143 k. Instead of one-hot encoding them, each becomes *"this reader's average rating residual on that author / series"*. This is target encoding computed per reader and from observed books only. |
| **Basket** (3) | Max and sum of co-occurrence confidence *(liked book → target)* and max over all read books | **Weeks 1–2's market basket signal** reused as a feature |

![Tuning](figures/sample/w3_tuning.png)

---

## 3. Models (baseline → advanced → ensembles)

| Model | What it does | Rubric step |
|---|---|---|
| **A0 Global mean** | Predicts 3.99★ for everything | Dummy baseline |
| **A1 Book mean** (shrunk) | The book's average rating among fit users | *Single best feature* |
| A1b Goodreads average | The book's Goodreads-wide average (integrated data) | Single feature, better data |
| **A2 Baseline predictor** | μ + reader bias + book bias, fitted by regularised alternating least squares. Tuned λ_book = 10, λ_user = 1. | *Version 1*: the easiest personalised model |
| **A3 Item-kNN** | Baseline + a weighted average of the reader's own residuals on the **k books they rated that are most similar to the target**. Similarity is the adjusted cosine over fit users, shrunk by co-rating count. Tuned k = 40, shrink = 50. | Classic collaborative filtering |
| **A4 Matrix factorisation** | Residual ≈ user factors · book factors (ALS, weighted-λ). New readers' factors are solved from their own ratings. Tuned f = 64, λ = 0.1. | Latent-factor model |
| **A5 Content-kNN** | Like A3, but similarity comes from **shelf-tag embeddings**, not co-rating. Tuned k = 20; shelf tags beat descriptions. | Content-based |
| A6 Average | Plain average of A3, A4 and A5 | Simplest ensemble (no learning) |
| **A7 Ridge stack** | Linear model on all 48 features. Tuned α = 10. | Learned linear ensemble |
| **A8 Random forest** | 200 trees on all 48 features. Tuned min leaf = 20. | Bagging ensemble |
| **A9 Gradient boosting** | `HistGradientBoostingRegressor` on all 48 features, with early stopping. Tuned learning rate 0.03, 31 leaves, L2 = 1 (12-point grid). | **Boosting ensemble** |
| A9r GBM on residual | Same, but predicts *rating − baseline* (target transform) | Numeric transform of the target |
| **A10 GBM classifier** | Same features, predicts **P(rating ≥ 4)** directly | The probability users see |

**Hyper-parameter tuning** ([`w3_tuning_components.csv`](results/sample/w3_tuning_components.csv), [`w3_tuning_stack.csv`](results/sample/w3_tuning_stack.csv)), all on val-tune:
- **kNN.** Too few neighbours is noisy (k = 5: 0.839) and too many dilutes the signal (k = 160: 0.810). The best is k = 40 with shrink 50 (0.809). Shrinkage matters most at small k: similarities computed from a handful of co-raters are unreliable, the same "winner's curse" as 2-book rules in X3.
- **MF.** Regularisation matters more than rank. λ = 0.03 *over*fits at every rank (f = 32: 0.878, worse than the bias baseline), and λ = 0.3 shrinks the factors to zero (0.854 at every rank, which is just the baseline). The best is f = 64, λ = 0.1 (0.838).
- **Content.** Shelf tags (0.824) clearly beat publisher descriptions (0.843) at every k. **What readers call a book predicts taste better than what the publisher says about it.**
- **GBM.** All 12 settings landed within 0.004 RMSE of each other (0.7746–0.7786). Early stopping does most of the regularising, so the model isn't fragile.
- **Settings at the edge of their grid.** We checked whether any chosen value sat at the end of the range we tried, which would mean the true optimum might lie outside it:
  - MF rank f = 64 (largest tried): 32 → 64 gained only 0.003.
  - λ_user = 1 (smallest tried): within 0.0001 of λ_user = 5.
  - GBM learning rate 0.03 (smallest tried): within 0.001 of 0.1.

  The curves are flat at all three edges, so widening the grids would change the conclusions by less than the split-to-split noise (§6).

---

## 4. Results (val-report: 2,145 readers, 46,084 hidden ratings)

![Models](figures/sample/w3_models.png)

| Model | RMSE ↓ | MAE ↓ | AUC liked ↑ | Concordance ↑ | "You'll like it" precision | Dislikes caught |
|---|---|---|---|---|---|---|
| A0 Global mean | 0.986 | 0.744 | 0.500 | 0.500 | 71.3 % | 0 % |
| A1 Book mean | 0.955 | 0.757 | 0.633 | 0.625 | 72.1 % | 6.0 % |
| A1b Goodreads-wide average | 0.950 | 0.751 | 0.644 | 0.635 | 72.0 % | 5.0 % |
| **A2 Baseline (reader + book bias)** | 0.849 | 0.658 | 0.764 | 0.630 | 77.8 % | 35.2 % |
| A4 Matrix factorisation | 0.831 | 0.641 | 0.777 | 0.658 | 78.4 % | 37.3 % |
| A5 Content-kNN (shelf tags) | 0.815 | 0.618 | 0.792 | 0.669 | 79.7 % | 42.4 % |
| **A3 Item-kNN** (best single) | 0.797 | 0.592 | 0.805 | 0.688 | 80.2 % | 43.7 % |
| A6 Average of A3–A5 | 0.796 | 0.606 | 0.806 | 0.689 | 79.5 % | 40.7 % |
| A7 Ridge stack | 0.768 | 0.578 | 0.827 | 0.716 | 81.8 % | 49.8 % |
| A8 Random forest | 0.766 | 0.576 | 0.827 | 0.717 | 81.8 % | 49.8 % |
| A9r GBM, residual target | 0.765 | 0.575 | 0.827 | 0.720 | 82.1 % | 51.2 % |
| **A9 Gradient boosting** | **0.763** | **0.573** | 0.829 | **0.722** | **82.2 %** | **51.6 %** |
| **A10 GBM classifier, P(like)** | — | — | **0.833** | 0.722 | 81.9 % | 50.2 % · Brier 0.143 |

([`w3_models.csv`](results/sample/w3_models.csv))

**Are the gaps real?** Paired bootstrap over readers on per-reader mean squared error, 1,000 resamples ([`w3_bootstrap.csv`](results/sample/w3_bootstrap.csv)):

| Comparison | Δ MSE | 95 % CI |
|---|---|---|
| GBM vs book mean | −0.288 | [−0.311, −0.266] |
| GBM vs baseline (A2) | −0.103 | [−0.113, −0.091] |
| GBM vs item-kNN (best single model) | −0.083 | [−0.099, −0.069] |
| Ridge vs item-kNN | −0.075 | [−0.088, −0.062] |
| Item-kNN vs baseline | −0.020 | [−0.037, −0.000] (borderline) |

### 4.1 What the comparison tells us
1. **The "single best feature" barely works for ratings.**
   - A book's average rating (A1) improves on the global mean by only 0.03 RMSE and catches 6 % of dislikes.
   - For top-N in Week 2, the single best feature (popularity) was 200× better than random.
   - The reason: whether a *particular* reader likes a book depends on the reader far more than on the book. Most catalog books average 3.8–4.2★, so "the average" says little.
   - Using Goodreads-wide averages (A1b) instead of our 12 k-reader averages helps a little (0.955 → 0.950), as expected from a less noisy estimate.
2. **The reader's own rating scale is the biggest single improvement (A1 → A2: −0.106 RMSE).**
   - Week 2's EDA (E9) found that readers use the 5-star scale very differently. Normalising for it with a per-reader bias is worth more than everything else we tried for books.
   - **Contrast with Weeks 1–2:** the user-normalised *basket* (X4, B-rel) made top-N rules *worse*, because it threw away co-reading evidence. For *rating prediction*, normalisation is the most valuable transform. **The same EDA finding helps one task and hurts the other.**
3. **Neighbourhoods beat latent factors (kNN 0.797 vs MF 0.831).** MF needs many ratings per reader to place a new reader in its latent space, and fold-in from ~80 observed ratings is noisy. kNN uses the reader's *own* ratings on the most similar books directly, so it needs no new-user parameters beyond the bias. (§4.4 shows MF wins for readers with < 10 ratings.)
4. **Content alone (A5) beats matrix factorisation.** Shelf tags written by readers carry real taste information: 0.815 RMSE, using no co-rating data at all. That's the payoff of the data integration in §2.1.
5. **Stacking is where the big jump is (kNN 0.797 → GBM 0.763, −0.083 MSE, CI clear of 0).**
   - Simply *averaging* the three models (A6) gains almost nothing (0.796): kNN, MF and content make correlated errors.
   - *Learning* how to combine them with the side features gains a lot.
   - **Ridge gets ~85 % of the way (0.768).** Most of the gain comes from combining the right signals, not from non-linearity. GBM's extra 0.005 comes from conditional trust: "rely on kNN when it has many neighbours, on MF when it doesn't" (§4.4).
6. **Bagging vs boosting, and overfitting.** We used the stack users' ratings as the training error:

   | Learner | RMSE train (stack rows) | RMSE val-report | Gap |
   |---|---|---|---|
   | Ridge | 0.773 | 0.768 | ≈ 0 |
   | GBM | 0.713 | 0.763 | 0.05 |
   | Random forest | **0.665** | 0.766 | **0.10** |

   The forest memorises the most and still generalises slightly worse than GBM. Early stopping keeps the GBM in check.
7. **Predicting the residual instead of the raw rating (A9r) made no difference** (0.765 vs 0.763). Trees can already learn to start from the baseline. The transform would matter for a linear model, but not for boosted trees.
8. **The direct classifier (A10) is the best P(like) model** (AUC 0.833 vs 0.829 for thresholding predicted stars), and it is **well calibrated**. In every probability bin, the observed like-rate is within 3 points of the prediction ([`w3_calibration.csv`](results/sample/w3_calibration.csv)). For example, books we give 0.85 are liked 84 % of the time. That's what makes it safe to show users a "match %".

![Calibration](figures/sample/w3_calibration.png)

### 4.2 What the user-facing decision looks like
- **When the best model says "you'll like it", it's right 82 % of the time**, against the 71 % base rate of liking any book you read.
- **It now warns about half of the books a reader ended up disliking** (52 %, against 6 % for the book average).
- Dislikes stay hard to predict. Only 28 % of hidden ratings are ≤ 3★, and readers rarely *finish and rate* books they'd hate. That's selection bias the data can't fix (see Limitations).

### 4.3 Which features matter (ablation and permutation importance)
Ablation: we retrained the GBM with each group removed ([`w3_ablation.csv`](results/sample/w3_ablation.csv)).

| Variant | RMSE | Δ vs full |
|---|---|---|
| Full GBM (48 features) | 0.763 | — |
| − collaborative group | 0.772 | +0.009 |
| − personal (author / series / genre residuals) | 0.770 | +0.007 |
| − book group | 0.768 | +0.005 |
| − content group | 0.768 | +0.005 |
| − integrated Goodreads data (pages, year, Goodreads-wide stats) | 0.766 | +0.003 |
| − basket (co-occurrence) | 0.766 | +0.003 |
| − user group | 0.764 | +0.001 |
| **Book + user features only** (no collaborative or personal signal) | **0.848** | **+0.084** |
| Collaborative model outputs only (6 features) | 0.785 | +0.022 |

![Ablation](figures/sample/w3_ablation.png)

- **No single group is indispensable.** Removing any one costs ≤ 0.009, because the groups overlap: kNN, content and series all partly encode "you liked the previous book in this series".
- **Without any collaborative or personal signal, the model falls back to the bias baseline** (0.848 ≈ A2's 0.849). Metadata alone, including integrated Goodreads data, can't personalise.
- **Every engineered group adds something.** The six collaborative outputs alone reach 0.785. The book, content, personal, basket and integrated features take it to 0.763.

![Importance](figures/sample/w3_importance.png)

Permutation importance on val-report ([`w3_importance.csv`](results/sample/w3_importance.csv)):
1. The kNN prediction dominates (+0.119 RMSE when shuffled).
2. Then the content-kNN prediction (+0.034).
3. Then **the reader's residual on the same author** (+0.011).
4. Then **the co-occurrence confidence from Weeks 1–2's basket model** (+0.007).
5. Then the same-series residual (+0.006).

The high-cardinality replacements (author and series → personal residual) and the market basket signal both earned their place.

### 4.4 Who it works for (slices)
RMSE by how many rated books the reader gave us, and by the book's popularity tier ([`w3_slices.csv`](results/sample/w3_slices.csv)):

| Slice | Book mean | Baseline | Item-kNN | MF | Content | **GBM** |
|---|---|---|---|---|---|---|
| < 10 rated books (212 readers) | 0.964 | 0.812 | **0.891** | **0.774** | 0.800 | 0.780 |
| 10–49 (924) | 0.940 | 0.841 | 0.839 | 0.819 | 0.822 | **0.788** |
| 50–199 (788) | 0.943 | 0.857 | 0.802 | 0.836 | 0.826 | **0.771** |
| 200+ (221) | 0.970 | 0.843 | 0.778 | 0.832 | 0.801 | **0.748** |
| head books (top 1 %) | 0.955 | 0.888 | 0.813 | 0.854 | 0.853 | 0.787 |
| torso | 0.941 | 0.834 | 0.782 | 0.819 | 0.799 | 0.752 |
| tail | 0.976 | 0.835 | 0.808 | 0.829 | 0.802 | 0.758 |

![Slices](figures/sample/w3_slices.png)

- **Cold start flips the ranking of the base models.** For readers with < 10 ratings, item-kNN is the *worst* personalised model, since it has almost no neighbours to average over. MF is the best: a handful of ratings is enough to place a reader roughly in factor space.
  - The GBM doesn't win this slice: 0.780 vs MF's 0.774, on only 328 rows. But it stays close to the best model in every bucket, because the "number rated" and "kNN evidence" features let it learn which model to trust.
  - This is the strongest argument for stacking over picking one model.
- **More history → better predictions** for kNN and the GBM (0.788 → 0.748). This matters for the product: we should ask users to upload their full export, not a few favourites.
- **Popular books are *harder* to predict** (head 0.787 vs torso 0.752).
  - Bestsellers are read by people outside their core audience, so their ratings are more spread out.
  - The book mean says almost nothing about them, because everyone's average converges to ~4.0.

---

## 5. The professor's want-to-read test

**Question.** Can we "predict ratings on what they want to read"? We have no rating for a want-to-read book (that's why it's on the list), so we test it two ways ([`w3_tbr.csv`](results/sample/w3_tbr.csv), [`w3_tbr_summary.json`](results/sample/w3_tbr_summary.json)):

1. **Ranking test.** For each val-report reader (1,998 readers with want-to-read books in the catalog), we take up to 10 of their want-to-read books, 10 **popularity-matched** books they never touched, and 10 random unseen books. Does the model score the books they *chose* to shelve higher (AUC)?
   - The popularity-matched control matters. Want-to-read books are mostly popular, so any popularity-aware model "wins" against random books.
2. **What the model predicts for those books.** These are predicted stars and P(like). We can't check them yet, but they give a forecast.

| Score used | AUC vs popularity-matched | AUC vs random | Mean score: want-to-read / matched |
|---|---|---|---|
| A1 Book mean | 0.47 | 0.50 | 3.98 / 4.01★ |
| A2 Baseline | 0.49 | 0.54 | 4.07 / 4.09★ |
| A4 MF | 0.50 | 0.54 | 4.08 / 4.09★ |
| A5 Content-kNN | 0.53 | 0.56 | 4.11 / 4.07★ |
| A3 Item-kNN | 0.53 | 0.55 | 4.12 / 4.07★ |
| **A9 GBM (stars)** | **0.59** | 0.59 | 3.99 / 3.90★ |
| A10 GBM P(like) | 0.58 | 0.55 | 72 % / 69 % |
| Popularity (log count) | 0.56 | **0.80** | — |
| **Co-occurrence confidence (Week 2 basket signal)** | **0.72** | **0.78** | — |

![Want to read](figures/sample/w3_tbr.png)

**Findings**
- **Rating models barely tell want-to-read books apart from comparable ignored books** (AUC 0.47–0.59 against 0.5 for chance). The best is the GBM: it predicts want-to-read books 0.09★ higher and gives them P(like) 72 % vs 69 %.
- **The basket signal from Weeks 1–2 does much better (AUC 0.72).** *"Readers of your books also read this"* is what predicts which books someone intends to read. *"You'd rate this highly"* is not.
- **Interpretation: want-to-read measures *interest*, not *expected enjoyment*.**
  - People shelve books their reading community is reading: the sequel, the book-club pick, the classic their friends read.
  - Rating models are built to ignore exactly that signal. They normalise away popularity and community (the book bias) to isolate *how much* someone will like a book.
  - The two questions are genuinely different, which is the strongest justification for building **two models**:
    - Model A: "how much will I like it?"
    - Model B: "what will I want to read?"
  - Week 4 tests the professor's suggestion from Model B's side, and combines both models.
- **Forecast for want-to-read books.** The GBM predicts readers will rate their want-to-read books **3.99★ on average**, the same as the books they actually read (predicted 3.97, actual 3.97). It predicts that **72 %** will be liked (actual like-rate on read books: 71 %). In other words, the model expects the want-to-read list to be about as good as what they already read, and it can rank the list for them.

### 5.1 The product scenario: a reader picks books from their list
Here is one val-report reader (chosen automatically: middle of those with 30–80 rated books and ≥ 8 want-to-read books). Their highest-rated books include *Animal Farm*, *Fight Club*, *The Kite Runner* and *A Series of Unfortunate Events* #1 and #3 (all 5★). Model A scores 12 books from their want-to-read shelf ([`w3_demo.md`](results/sample/w3_demo.md)):

| Want-to-read book | Predicted ★ | P(like) | Most similar book they rated |
|---|---|---|---|
| Harry Potter and the Goblet of Fire (#4) | 4.70 | 98 % | Harry Potter and the Prisoner of Azkaban (5★) |
| Harry Potter and the Deathly Hallows (#7) | 4.74 | 98 % | Harry Potter and the Prisoner of Azkaban (5★) |
| 1984 | 4.55 | 92 % | Animal Farm (5★) |
| To Kill a Mockingbird | 4.44 | 88 % | The Diary of a Young Girl (4★) |
| The Book Thief | 4.38 | 87 % | Harry Potter and the Sorcerer's Stone (4★) |
| The Hunger Games | 4.22 | 79 % | The Fault in Our Stars (4★) |
| Fahrenheit 451 | 4.02 | 75 % | Animal Farm (5★) |
| The Great Gatsby | 4.05 | 73 % | The Catcher in the Rye (5★) |
| Divergent | 3.89 | 72 % | The Fault in Our Stars (4★) |
| Little Women | 3.77 | 67 % | Pride and Prejudice (5★) |

Rows are sorted by P(like). Two more rows (*Half-Blood Prince*, *The Hitchhiker's Guide*) are in the file. The scores and reasons are sensible:
- They loved *Prisoner of Azkaban*, so the next Harry Potter books top the list.
- *1984* is anchored to *Animal Farm* (5★).
- *Little Women* gets the lowest score, even though it's matched to *Pride and Prejudice* (5★). The model has learned that this reader's taste is more Orwell than Alcott.

This is the "select a book → get a score" feature. Hooking it up to the CSV ingestion is left for later, as planned.

---

## 6. Robustness across splits

We re-ran the selected configuration on seeds 1 and 2, which use different train and validation users ([`w3_robustness.csv`](results/sample/w3_robustness.csv)):

| Model | RMSE seed 0 | seed 1 | seed 2 | AUC liked (s0 / s1 / s2) |
|---|---|---|---|---|
| A1 Book mean | 0.955 | 0.940 | 0.934 | 0.63 / 0.63 / 0.63 |
| A2 Baseline | 0.849 | 0.852 | 0.848 | 0.76 / 0.75 / 0.75 |
| A4 MF | 0.831 | 0.835 | 0.832 | 0.78 / 0.77 / 0.77 |
| A5 Content-kNN | 0.815 | 0.820 | 0.815 | 0.79 / 0.78 / 0.78 |
| A3 Item-kNN | 0.797 | 0.801 | 0.802 | 0.81 / 0.79 / 0.79 |
| **A9 GBM** | **0.763** | **0.769** | **0.767** | **0.83 / 0.82 / 0.82** |

The ordering is identical on every seed. The GBM's advantage over kNN (0.034–0.035 RMSE) is 6× larger than its split-to-split variation (±0.003).

---

## 7. Summary: what worked, what didn't, and why

| Idea | Result | Why |
|---|---|---|
| Book average ("single best feature") | ✗ Weak (0.955) | Taste is personal; most books average ~4★ |
| Per-reader bias (normalisation) | ✓ Biggest single gain (−0.106) | Readers use the scale differently (E9). *The opposite of the top-N result in X4.* |
| Item-kNN | ✓ Best single model (0.797) | Uses the reader's own ratings on similar books |
| Matrix factorisation | ~ Weaker overall (0.831), **best for cold start** | Fold-in needs data; latent factors generalise from little |
| Shelf-tag content model (data integration) | ✓ 0.815 with no co-rating data; descriptions worse | Reader-written tags describe what readers care about |
| Plain averaging (ensemble without learning) | ✗ No gain (0.796) | Correlated errors |
| **Stacked GBM** with engineered features | ✓✓ **Best: 0.763 RMSE, 0.83 AUC**, stable across seeds | Learns when to trust which model, plus personal author/series residuals |
| Ridge stack | ✓ 0.768, nearly as good | Most of the gain is the *features*, not non-linearity |
| Random forest | ~ 0.766, most overfit (train 0.665) | Bagging memorises more than early-stopped boosting |
| Residual target transform | = No change | Trees don't need it |
| Integrated Goodreads-wide statistics | ✓ Small (+0.003 when removed) | A better quality estimate, but quality matters less than taste |
| Rating models on want-to-read books | ✗ Near chance (AUC ≤ 0.59) vs ✓ basket signal 0.72 | Want-to-read = interest, not expected enjoyment, so we need Model B too |

## 8. Limitations
- **Selection bias in ratings.** Readers mostly rate books they chose and finished, so only 7 % of hidden ratings are 1–2★. The model sees few real dislikes and is better at "how much will you like it" than at "will you hate it".
- **Want-to-read has no outcome yet.** We can test whether the model ranks those books higher, but not whether its predicted stars are correct. A dataset with timestamps would allow a true "shelved, then rated later" test.
- **Catalog only.** Books liked by < 5 training readers [S] can't be scored. On the full data that threshold is ~50 readers.
- **[S] only.** The full-data run is still blocked on disk space (same as Weeks 1–2). Every stage takes `--profile full` unchanged.
