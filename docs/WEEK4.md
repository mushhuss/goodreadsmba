# Week 4: Model B, "What should this reader read next?", and how the two models fit together

**Where we were.**
- **Weeks 1–2** built and tuned the association-rule recommender. Our best version ("AR-best": all-read baskets, support 0.1 %, P99 cap, 1-book antecedents, max confidence) recovers **31 % of a validation reader's hidden liked books** in its top 10. That's 3.5× popularity.
- **Week 3** built **Model A** ([WEEK3.md](WEEK3.md)), which predicts how many stars a reader would give a book they name. It also showed something important: **rating models can't tell which books a reader *wants to read*** (AUC ≈ 0.55), but the basket signal can (0.72).

**This week: Model B** turns a reader's history into a **ranked top-10 list**. We test many more advanced algorithms, two kinds of ensemble (rank fusion, and a learning-to-rank model that uses Model A), and several data-preparation changes. Everything is compared on the same hold-out as the Week 2 baselines, plus the professor's want-to-read target.

> **[S]**: 3 % user sample, seed 0, unless marked otherwise. Results are in [`results/sample/`](results/sample/) (`w4_*`) and figures in [`figures/sample/`](figures/sample/) (`w4_*`). Code: `src/gmba/w34/topn.py`, `exp_w4.py`.

---

## 1. Evaluation design (fixed before running)

| | What | Why |
|---|---|---|
| **Main target** | The **Week 2 hold-out, unchanged**: 20 % of each validation reader's *liked* (≥ 4★) books hidden. **Recall@10** = share of hidden books (up to 10) found in the top 10. | Every number is directly comparable with the Week 2 baselines and the Weeks 3–4 rule tuning. We checked that the new evaluation code reproduces the old one: AR-best 0.3116 vs 0.3117, popularity 0.0884 vs 0.0884 on the same readers. |
| **Second target** (professor) | The reader's **want-to-read shelf**. It is *never* used as input; it is purely an outcome. We report **TBR-hit@10** (the top 10 contains ≥ 1 book they shelved) and **TBR-recall@50**. | *"Try predict … what they want to read"*: does the list contain books the reader already intends to read? This measures *interest*, which Week 3 showed is different from *liking*. |
| **Two input settings** | **liked**: only the observed liked books, the Week 2 protocol. **full**: *everything* the reader read except the hidden books, with star ratings. That includes 1–3★ and unrated reads, and it's what a Goodreads export contains. | Tests a data-preparation question: does giving the model more of the reader's history help? It's also the only fair input for models that use ratings (Model A features). |
| **Who is used for what** | Same groups as Week 3. Base models are fitted on all train users (like the Week 2 baselines). Hyper-parameters are chosen on **val-tune** (2,159 readers in the liked hold-out). **Every reported number is on val-report** (2,092 readers; 1,956 of them have want-to-read books in the catalog). Finalists are re-run on seeds 1 and 2. | No reported number was used to make a choice |
| **Other metrics** | NDCG@10, Precision@10, Hit@10, **catalog coverage**, mean popularity percentile, **recall by popularity tier** (head / torso / tail), **sequel share** (recommendations in a series the reader is already reading), train-vs-validation gap, paired bootstrap 95 % CIs | Accuracy alone rewards popular sequels (Weeks 3–4 X5). These show *what kind* of books each model finds. |

---

## 2. Data preparation

| Rubric idea | What we did | Result [S] (val-tune unless stated) |
|---|---|---|
| **Use features left out of the simpler models** | Gave the models the reader's **full history** (1–3★ and unrated reads too), not just liked books. Read books are also excluded from the candidates. | **The largest single gain this week.** On val-report: EASE 0.356 → **0.397**, AR-best 0.312 → 0.347, item-kNN 0.318 → 0.347, iALS 0.270 → 0.296 (§4.2) |
| **Feature engineering: what counts as a basket** | Every family was trained on both basket definitions: *all read* and *rated ≥ 4* | EASE prefers all-read (0.358 vs 0.346). Item-kNN (0.3176 vs 0.3173) and RP3β (0.2799 vs 0.2804) don't care. Co-reading evidence helps the models that can use many co-occurrences, as X4 found for rules. |
| **Numeric transforms / normalisation** | Popularity normalisation as a tunable transform: cosine normalisation and shrinkage (item-kNN), **pop^β** (RP3β), and the L2 strength λ (EASE) | RP3β depends entirely on it: β = 0 → 0.155, **β = 0.6 → 0.280**, β = 1 → 0.064 (§3). Too little penalty recommends bestsellers; too much recommends obscurities. |
| **Reducing the item space** | EASE inverts an N × N matrix, so it models only the N most popular books. The rest are never recommended. | The top 10 k books hold 77 % of hidden liked books, and the top 20 k hold 89 %. Modelling 20 k beat 10 k (0.358 vs 0.350). We made it fast enough with a Cholesky inverse (66 s instead of > 5 min). |
| **Text features / data integration** | Content-only recommender using Week 3's shelf-tag or description embeddings | Shelf tags 0.073 vs descriptions 0.022. On its own, text is a poor recommender (§4). |
| **Data integration (outcome)** | Each reader's want-to-read shelf (1.5 M rows dropped from baskets in Week 1, C5) joined back as the second evaluation target | Lets us test the professor's idea (§5) |

---

## 3. Models and tuning

Every model maps a reader's history to a score for every book. Read books are removed, and ties are broken by popularity, which is the Week 2 popularity backfill.

| Model | Idea | Tuned on val-tune (grid) | Chosen |
|---|---|---|---|
| R0 / R1 / V1 / R2 | Week 2 baselines: random, popularity, textbook rules, co-occurrence | — | — |
| **AR-best** | Weeks 3–4 tuned association rules (X2–X5) | (done in X2–X5) | support 0.1 %, cap, conf, max, 1-book |
| **B1 Item-kNN** | Cosine similarity between books (with shrinkage). Score = sum over the reader's books of their **k** most similar books. | basket × shrink {0, 10, 50} × k {1, 2, 3, 5, 10, 50, 200} (42 settings) | all-read, shrink 10, **k = 5** |
| **B2 RP3β** | 3-step random walk *reader → book → other readers → book*, penalised by popularity^β (Paudel et al. 2017) | α {0.5, 1} × β {0.4, 0.6, 0.8, 1.0} (+ β 0–0.2 in the first pass), then basket | α = 1, **β = 0.6**, liked baskets |
| **B3 EASE** | Closed-form linear model: each book's score is a learned weighted sum of the reader's other books, solved exactly as B = (XᵀX + λI)⁻¹ with zero diagonal (Steck 2019) | N {10 k, 20 k} × λ {10, 30, 100, 300} (+1000, 3000 in the first pass), then basket | **20 k books, λ = 100**, all-read |
| **B4 PureSVD** | Truncated SVD of the reader × book matrix; new reader = x·VᵀV (Cremonesi et al. 2010) | rank k {32 … 512}, second pass to 1536 | k = 512 (second pass: 1536, §6.2) |
| **B5 iALS** | Implicit-feedback matrix factorisation with confidence 1 + α (Hu, Koren & Volinsky 2008) | f {64, 128} × α {5, 20} × λ {1, 10}, second pass f 256 × α {1, 2, 5} | f = 128, α = 5, λ = 1 (second pass: f = 256, §6.2) |
| **B6 Content** | Book-book similarity from **text only** (shelf tags or descriptions), no co-reading | text source | shelf tags |
| A1 / A4 as rankers | **Model A used as a recommender**: rank all books by predicted stars | — | — |
| **B7 Rank fusion** | Weighted reciprocal-rank fusion of AR-best, item-kNN, RP3β, EASE and iALS | weights {0, ½, 1}⁵ (242 combinations) | EASE 1, rules ½, item-kNN ½, RP3β ½, **iALS 0** |
| **B8 Learning to rank** | Candidates (top 50 from EASE, RP3β, iALS and rules + top 20 popular ≈ 120 books per reader) → **gradient-boosted classifier** re-ranks them using each generator's rank **plus Model A's features and predictions** | learning rate × leaves; three feature sets | (§4.3) |

![Tuning](figures/sample/w4_tuning.png)

**What the tuning curves say**
- **Item-kNN: small neighbourhoods win.**
  - Recall rises from k = 1 (0.258) to **k = 5 (0.318)**, then falls to 0.238 at k = 200 (shrink 10 throughout).
  - This is the same lesson as Weeks 3–4 X3, where *max* over rules beat *sum*. Adding many weak neighbours drags the list back toward generally popular books.
  - Shrinkage = 10 helps a little at every k. It down-weights similarities computed from a handful of co-readers.
- **RP3β: popularity must be penalised, but only moderately.**
  - β = 0 (no penalty) gives 0.155–0.171, about as good as co-occurrence (R2), because the random walk lands on bestsellers.
  - β = 0.6 is the peak (0.280).
  - At β = 1 the list fills with near-unknown books (0.064).
  - This is the continuous version of the confidence (β = 0) → lift (β = 1) dial from X3, applied to a graph model.
- **EASE: regularisation is a real hyper-parameter.**
  - λ = 10 overfits (0.337) and λ = 3,000 underfits (0.284, first pass). λ = 100 is best.
  - Modelling 20 k books beats 10 k at every λ.
- **iALS and PureSVD** gained from more capacity (f = 64 → 128: 0.244 → 0.272; SVD k = 32 → 512: 0.217 → 0.267). A second pass (§6.2) took them to 0.292 and 0.278 on val-tune. The tables in §4 use the first-pass settings, which the ensembles were built on.
- **Rank fusion:** iALS got weight 0 in every top-8 weight setting. Its errors overlap EASE's, so it adds nothing EASE doesn't already have.

---

## 4. Results (val-report)

### 4.1 Liked-only input (the Week 2 protocol, so directly comparable with the baselines)

| Model | Recall@10 | NDCG@10 | Hit@10 | **TBR-hit@10** | Coverage | Sequel share | Tail recall |
|---|---|---|---|---|---|---|---|
| R0 Random | 0.000 | 0.000 | 0.4 % | 2.2 % | 42.0 % | 0.3 % | 0.000 |
| A1 Book-bias as ranker (Model A) | 0.002 | 0.002 | 1.5 % | 6.7 % | 0.03 % | 4.6 % | 0.000 |
| A4 MF as ranker (Model A) | 0.003 | 0.003 | 2.3 % | 7.0 % | 1.0 % | 4.4 % | 0.000 |
| B6 Content only (shelf tags) | 0.075 | 0.070 | 31.1 % | 29.7 % | **18.0 %** | 13.5 % | 0.021 |
| R1 Popularity | 0.088 | 0.101 | 36.4 % | 28.7 % | 0.09 % | 18.8 % | 0.000 |
| R2 Co-occurrence | 0.146 | 0.157 | 52.2 % | 36.9 % | 1.1 % | 23.6 % | 0.001 |
| V1 Rules (Week 2 "version 1") | 0.253 | 0.278 | 66.5 % | 38.1 % | 2.0 % | 46.2 % | 0.000 |
| B5 iALS | 0.270 | 0.279 | 74.6 % | **51.8 %** | 4.7 % | 30.9 % | 0.001 |
| B4 PureSVD | 0.272 | 0.290 | 70.8 % | 48.4 % | 6.9 % | 46.5 % | 0.003 |
| B2 RP3β | 0.280 | 0.287 | 74.7 % | 46.5 % | 14.9 % | 37.8 % | 0.054 |
| **AR-best rules** (Weeks 3–4) | 0.312 | 0.328 | 74.7 % | 36.8 % | 7.2 % | 52.4 % | 0.021 |
| B1 Item-kNN | 0.318 | 0.322 | 76.7 % | 48.1 % | 11.2 % | 53.4 % | **0.054** |
| **B3 EASE** | **0.356** | **0.367** | **80.5 %** | 49.1 % | 8.6 % | 45.1 % | 0.017 |
| **B7 Rank fusion** | **0.360** | **0.370** | 80.4 % | 47.2 % | 9.1 % | 49.5 % | 0.024 |

([`w4_models.csv`](results/sample/w4_models.csv)) Paired bootstrap vs AR-best, Recall@10 ([`w4_bootstrap.csv`](results/sample/w4_bootstrap.csv)):

| Model | Δ vs AR-best | 95 % CI |
|---|---|---|
| EASE | +0.045 | [+0.036, +0.053] |
| Fusion | +0.048 | [+0.040, +0.056] |
| Item-kNN | +0.006 | [−0.003, +0.015] (not significant) |
| RP3β | −0.032 | |
| iALS | −0.042 | |

![Models](figures/sample/w4_models.png)

### 4.2 Full-history input, plus the learning-to-rank models

| Model | Recall@10 | NDCG@10 | Precision@10 | **TBR-hit@10** | Coverage | Sequel share |
|---|---|---|---|---|---|---|
| R1 Popularity | 0.095 | 0.109 | 0.075 | 31.4 % | 0.1 % | 20.0 % |
| V1 Rules | 0.275 | 0.307 | 0.217 | 43.1 % | 2.0 % | 49.4 % |
| B2 RP3β | 0.293 | 0.303 | 0.213 | 51.2 % | 13.8 % | 36.4 % |
| B5 iALS | 0.296 | 0.307 | 0.219 | **57.5 %** | 4.8 % | 28.6 % |
| B4 PureSVD | 0.296 | 0.321 | 0.232 | 53.3 % | 7.0 % | 46.0 % |
| **AR-best rules** | 0.347 | 0.367 | 0.267 | 43.0 % | 7.4 % | 55.3 % |
| B1 Item-kNN | 0.347 | 0.355 | 0.262 | 54.0 % | 10.7 % | 52.8 % |
| **B3 EASE** | 0.397 | 0.414 | 0.299 | 56.7 % | 8.4 % | 43.0 % |
| B7 Rank fusion | 0.399 | 0.413 | 0.303 | 54.8 % | 8.6 % | 48.4 % |
| B8 LTR: generator ranks only | 0.408 | 0.425 | 0.313 | 51.3 % | 10.8 % | 55.6 % |
| **B8 LTR + Model A features** | **0.444** | **0.464** | **0.339** | 53.5 % | **12.1 %** | 52.1 % |
| B8 LTR + Model A features + predicted stars / P(like) | **0.444** | 0.464 | 0.340 | 53.4 % | 12.1 % | 52.2 % |

Paired bootstrap vs AR-best (full input):

| Model | Δ Recall@10 | 95 % CI |
|---|---|---|
| EASE | +0.051 | [+0.043, +0.060] |
| LTR, generators only | +0.062 | [+0.055, +0.069] |
| **LTR + Model A** | **+0.097** | [+0.089, +0.105] |

The last two intervals don't overlap, so **Model A's features add +0.035 Recall@10 to the re-ranker** beyond what the generator ranks give it.

![Input](figures/sample/w4_input.png)

### 4.3 What the comparison tells us

1. **EASE is the best single model by a clear, significant margin** (+0.045 over tuned rules, CI [0.036, 0.053]). It's also the best on NDCG, precision and hit rate, and it serves 80 % of readers at least one hidden book. Why it beats the rules:
   - A rule *{A} → C* uses **one** book of the reader's history at a time.
   - EASE's score for C is a learned **weighted sum over all of the reader's books**. Each weight is a *partial* effect: how much book A raises C *after accounting for the reader's other books*.
   - So it doesn't double-count correlated evidence the way summed co-occurrence does (R2: 0.146), which is the problem X3 solved by taking the max.
   - EASE gets "use all the evidence" **and** "don't double count" at once.
2. **Item-kNN with k = 5 ties the tuned rules** (0.318 vs 0.312, not significant) while covering 1.6× more of the catalog (11.2 % vs 7.2 %) and finding 2.6× more tail books. Two simple neighbourhood methods tuned the same way arrive at the same accuracy, and both conclude: *use a few strong signals, not many weak ones*.
3. **Latent-factor models (PureSVD, iALS) are worse at hidden liked books** (0.27) **but best at want-to-read books** (iALS: 51.8 % TBR-hit, the top model, +0.150 over rules, CI [0.128, 0.172]).
   - Factor models smooth toward the reader's general taste profile and recommend fewer sequels (iALS 31 % vs rules 52 %).
   - That's worse for recovering the *specific* next volume someone rated, and better for "books someone with your taste plans to read".
4. **Rank fusion adds little on top of EASE** (+0.004 liked, +0.001 full). Both are within the bootstrap noise, since their CIs vs rules overlap almost completely. Fusion helps only where the members disagree, and EASE already contains most of what the others know. This is the same lesson as the X5 hybrid in Weeks 3–4: a blended ensemble only helps if its members make *different* errors.
5. **Learning to rank is the clear winner (0.444, +0.097 over rules, +0.047 over EASE).** Three findings:
   - **(a) Re-ranking alone helps.** Using only the generators' ranks (6 features), the GBM goes from 0.391 (best generator, EASE fitted on fit users) to 0.408, by learning which generator to trust when they agree or disagree.
   - **(b) Model A's features add another +0.035.** This is where the two models connect. Permutation importance ([`w4_ltr_importance.csv`](results/sample/w4_ltr_importance.csv)) shows which Model A features the re-ranker uses:
     - basket co-occurrence (`co_max`: −0.012 Recall when shuffled),
     - how much history the reader gave us (`u_n_rated`),
     - how much kNN evidence a book has (`knn_wsum`, `knn_n`),
     - the reader's residual on the same author (`auth_resid`),
     - same-series signals.

     These are mostly the "how strong is the evidence" features, not "how many stars".
   - **(c) Model A's *predicted stars* and P(like) add nothing (0.4438 → 0.4441).** This matches Week 3's want-to-read result exactly: *how much* someone will like a book is a different question from *whether* they'll read it. Model A's **features** help rank; its **star prediction** doesn't.
   - The LTR's ceiling is the candidate pool: ~120 books per reader contain 73 % of the hidden books (Recall ceiling 0.733), so re-ranking has room to grow.
6. **Model A used directly as a recommender fails completely (Recall 0.002–0.006, worse than popularity).**
   - Ranking every book by predicted stars puts *Words of Radiance* (Stormlight #2), a *Harry Potter* box set, *The Qur'an*, *The Complete Calvin and Hobbes* and *Humans of New York* at the top for almost everyone.
   - Those are books that **nearly everyone who reads them loves**. That's a selection effect: only devoted fans pick up book 2 of a 1,000-page series or a box set. But few readers will ever pick them up.
   - This is the clearest evidence that **"predict the rating" and "predict what to recommend" are different tasks** and need different models, which is exactly why the project has two. In a product, Model A *scores* books the reader asks about (Week 3), and Model B *chooses* which books to show.
7. **More input history helps every collaborative model** (§4.2 vs §4.1, typically +0.03 to +0.04). Readers' 1–3★ and unrated books still tell the model which reading communities they belong to. The product should ask for the **full** Goodreads export, not just favourites.
   - The one exception is the **content** model (0.075 → 0.069). It treats every input book as "more like this", so books the reader *disliked* pull it the wrong way.
   - Co-reading models don't have this problem: a 2★ read still says "this reader is in this community".
8. **Content-only recommendation is weak (0.075)** but covers the most catalog (18 %) and finds tail books (0.021). Shelf tags predicted *ratings* well in Week 3 (0.815 RMSE), but they can't tell which of the thousands of "similar" fantasy novels a reader's community actually reads. Content helps *score* a book. Co-reading is what helps *pick* one.

### 4.4 Overfitting: training-user vs validation recall

Week 2's "train" users (in the fit, 20 % of liked books hidden) vs validation readers, liked input ([`w4_train_gap.csv`](results/sample/w4_train_gap.csv)):

| Model | Recall@10 train | Recall@10 val | Gap |
|---|---|---|---|
| Popularity | 0.093 | 0.088 | 0.004 |
| AR-best rules | 0.316 | 0.312 | 0.004 |
| Item-kNN (k = 5) | 0.327 | 0.318 | 0.010 |
| iALS | 0.282 | 0.270 | 0.012 |
| PureSVD | 0.287 | 0.272 | 0.015 |
| R2 Co-occurrence | 0.187 | 0.146 | 0.041 |
| **EASE** | **0.465** | 0.356 | **0.109** |
| **RP3β** | **0.553** | 0.280 | **0.273** |

- **RP3β and EASE memorise their training readers.** RP3β's 3-step walk goes *reader → book → readers → book*, and for a training reader one of those "readers" is the reader themself. Their hidden books are reachable in two steps, so the walk partly just looks them up. EASE's 20 k × 20 k weight matrix (400 M parameters on 15 k readers) can likewise encode individual baskets.
- Both still generalise better than the rules on *new* readers (EASE). That's why the selection rule uses validation readers only. Training recall would have picked RP3β, the second-worst collaborative model.
- **Rules and item-kNN barely overfit** (gap ≤ 0.010). The support threshold and the small k act as regularisers, as in X2.

### 4.5 Who it works for

Recall@10 by the number of liked books the reader gave us ([`w4_slices.csv`](results/sample/w4_slices.csv)):

| Model | 4–9 books (258 readers) | 10–49 (1,031) | 50–199 (678) | 200+ (125) |
|---|---|---|---|---|
| Popularity | 0.052 | 0.071 | 0.110 | 0.189 |
| AR-best rules | 0.217 | 0.254 | 0.386 | 0.581 |
| Item-kNN | 0.277 | 0.255 | 0.379 | 0.581 |
| **EASE** | **0.295** | **0.299** | 0.416 | 0.629 |
| Fusion | 0.287 | 0.295 | **0.429** | **0.674** |

![Slices](figures/sample/w4_slices.png)

- **The rules are weakest for light readers** (0.217 with 4–9 books). With few books, few rules fire. EASE (+0.078) and item-kNN (+0.060) handle sparse histories better.
- **Fusion pays off for heavy readers** (200+: 0.674 vs EASE 0.629). With long histories the members disagree more, so combining them helps. That's the same condition under which ensembles help in general.

### 4.6 Accuracy, novelty and sequels
![Coverage](figures/sample/w4_coverage.png)

- **No model escapes the sequel effect** that Weeks 3–4 X5 found. 43–55 % of the most accurate models' recommendations are books in a series the reader is already reading.
- Exceptions:
  - iALS (29–31 %) and RP3β (36–38 %) are the most "discovery-oriented" accurate models.
  - RP3β also has the highest coverage (14–15 %) of any accurate model, thanks to its popularity penalty. It ties item-kNN for the best tail recall (≈ 0.05).
- The LTR raises coverage (12.1 %) above EASE (8.4 %) while being more accurate. The Model A features (author, content) help it recommend beyond the most popular books.

---

## 5. The professor's want-to-read test, from the recommender side

Week 3 asked whether *rating predictions* identify want-to-read books (barely). Here we ask whether *recommendation lists* contain them, for the 1,956 val-report readers with want-to-read books in the catalog:

| Model (full input) | TBR-hit@10 | TBR-recall@50 | Recall@10 (liked) |
|---|---|---|---|
| Popularity | 31.4 % | 0.096 | 0.095 |
| AR-best rules | 43.0 % | 0.158 | 0.347 |
| **iALS** | **57.5 %** | 0.193 | 0.296 |
| EASE | 56.7 % | 0.197 | 0.397 |
| LTR + Model A | 53.5 % | **0.210** | **0.444** |
| Model A as ranker | 7.0 % | 0.011 | 0.006 |

- **Our recommenders put at least one book the reader already intends to read in the top 10 for over half of readers.** Popularity does this for 31 %. That's evidence the lists capture genuine interest, not just recall of a random hold-out.
- **The tuned rules are the *worst* collaborative model on want-to-read** (43 %), even though they're 3rd on liked recall. They recommend the next book in a series the reader already rated, but readers rarely shelve that book as "want to read". They just read it. EASE and iALS gain **+0.137 / +0.145** TBR-hit over the rules (CIs exclude 0).
- **Optimising for one target costs the other.** The LTR is trained on hidden *liked* books, so it raises liked recall (0.397 → 0.444) but *lowers* TBR-hit relative to EASE (56.7 % → 53.5 %).
  - A product that wants to help readers act on their reading list should train the re-ranker on want-to-read labels too, or blend the two objectives.
  - This is a design choice. The two targets disagree, which is the same conclusion as Week 3: **intent ≠ enjoyment**.
- **Model A as a ranker finds almost no want-to-read books (7 %)**, confirming Week 3's AUC ≈ 0.55 from the other direction.

---

## 6. Robustness and second-pass tuning

### 6.1 Robustness across splits
We re-fitted the finalists, with their selected settings, on seeds 1 and 2 (different train/validation users). Liked input, val-report ([`w4_robustness.csv`](results/sample/w4_robustness.csv)):

| Model | Recall@10 s0 | s1 | s2 | **mean ± sd** | TBR-hit@10 (s0 / s1 / s2) |
|---|---|---|---|---|---|
| Popularity | 0.088 | 0.084 | 0.091 | 0.088 ± 0.004 | 29 / 31 / 31 % |
| iALS | 0.270 | 0.264 | 0.270 | 0.268 ± 0.004 | **52 / 51 / 53 %** |
| RP3β | 0.280 | 0.268 | 0.272 | 0.273 ± 0.006 | 47 / 48 / 49 % |
| AR-best rules | 0.312 | 0.297 | 0.303 | 0.304 ± 0.007 | 37 / 40 / 39 % |
| Item-kNN | 0.318 | 0.309 | 0.308 | 0.311 ± 0.006 | 48 / 49 / 49 % |
| **EASE** | 0.356 | 0.347 | 0.352 | **0.352 ± 0.005** | 49 / 50 / 51 % |
| **Fusion** | 0.360 | 0.350 | 0.353 | **0.354 ± 0.005** | 47 / 48 / 49 % |

- **The ranking is identical on all three splits.** EASE beats the tuned rules by +0.045, +0.049 and +0.049, about 7× the split-to-split spread.
- Item-kNN beats the rules on every seed (+0.006, +0.011, +0.004), but only by about one standard deviation. "Ties the rules" is the honest summary.
- Fusion beats EASE on every seed, but only by +0.004, +0.003 and +0.001. It's consistent, but too small to justify running five models instead of one.
- iALS is the best want-to-read model on every seed, and the rules are the worst collaborative model on that target on every seed.

### 6.2 Second-pass tuning (grids whose optimum sat on the edge)
Two families had their best first-pass setting at the end of the grid: PureSVD at the largest rank, iALS at the largest number of factors. Under the same protocol (choose on val-tune, report on val-report), we ran a second pass ([`w4_tuning_extended.csv`](results/sample/w4_tuning_extended.csv)). We also re-ran the RP3β β = 0 / 0.2 and EASE λ = 1,000 / 3,000 settings quoted in §3, so every number cited there is on file.

| Family | First-pass best (val-tune) | Extended grid | Second-pass best (val-tune) | val-report liked / full | TBR-hit@10 full |
|---|---|---|---|---|---|
| PureSVD | k = 512: 0.267 | k {512, 768, 1024, 1536} | k = 1536: 0.278 | 0.281 / 0.301 (was 0.272 / 0.296) | 51.3 % |
| iALS | f = 128, α = 5: 0.272 | f {128, 256} × α {1, 2, 5} | **f = 256, α = 5: 0.292** | **0.292 / 0.318** (was 0.270 / 0.296) | **57.8 %** |

- **More capacity helps both**, by +0.01 (PureSVD) and +0.02 (iALS), and recall is still creeping up at the largest settings.
- **None of the conclusions change.** Even the extended iALS is −0.020 below the tuned rules on liked books and −0.064 below EASE. It is still the best want-to-read model (57.8 %).
- Going further is expensive and offers little. iALS with 256 factors took ~9 minutes per fit on the sample, against 66 s for EASE. On the full data, 35× more readers, that cost decides it: EASE stays the model to beat.
- These second-pass versions weren't fed back into fusion or the LTR. Fusion had already given iALS weight 0, and the LTR's iALS feature ranked 13th in importance, so a slightly better iALS wouldn't move either.


---

## 7. Comparing the two model types (Weeks 3–4 together)

| | **Model A** (Week 3): rating prediction | **Model B** (Week 4): top-N recommendation |
|---|---|---|
| Answers | "I'm considering *this* book. How much will I like it?" | "Which books should I look at?" |
| Baseline → best | Book mean 0.955 RMSE → **stacked GBM 0.763** (AUC 0.83, 82 % precision on "you'll like it") | Popularity 0.088 → rules 0.312 → EASE 0.356 → **LTR + Model A 0.444** Recall@10 |
| Best single algorithm | Item-kNN on rating residuals | EASE (linear autoencoder) |
| Biggest data-prep win | Per-reader rating normalisation (bias) | Full reading history as input |
| What ensembling did | **Large gain** (−0.034 RMSE over best single). The members (kNN, MF, content) make different errors, and side features decide whom to trust. | **Rank fusion ≈ nothing; learning-to-rank with Model A features +0.047.** Blending similar collaborative models doesn't help; adding *different information* does. |
| Normalising for the reader's rating scale | Essential | Hurts for baskets (X4), irrelevant to EASE |
| Want-to-read | Can't identify them (AUC ≤ 0.59) | Finds one in the top 10 for 57 % of readers |
| Fails when used for the other task | Ranking by predicted stars → Recall 0.003 | (Co-occurrence scores aren't ratings: no star scale) |
| Explanation for the user | "You rated *Animal Farm* 5★, and readers who liked it loved *1984*" (most similar rated book) | "Readers who enjoyed X also enjoyed this" (rule), or the books most responsible for an EASE score |

**How they fit together in the product:**
1. Model B chooses the candidate list.
2. Model A's features re-rank it (LTR, +0.035).
3. When a reader *selects* a book, from our list or their own want-to-read shelf, Model A gives the star prediction and P(like) with its reason.

The ingestion step (Goodreads export CSV → history with ratings) feeds both models, and the full history beats a list of favourites for both.

---

## 8. The data before and after, how we evaluate, and the scoreboard so far

This section brings together, in one place, how each data-preparation step changed the dataset, which metrics we use and why, and every headline number so far. Figures: `src/gmba/w34/summary_figs.py` → [`w34_summary_figs.json`](results/sample/w34_summary_figs.json). Seed-0 training readers are used for the data figures, and val-report readers for the scores [S].

### 8.1 The dataset before and after each change

**Rows (C2–C5).** Half the raw file is "shelved only" (want to read, never read). Those rows leave the *taste* data but are kept separately as the want-to-read target. Editions of the same book are merged, so each (reader, book) pair appears once. Rating 0 means "read, unrated", not a dislike.

![Rows before and after cleaning](figures/sample/w34_before_after_rows.png)

| | Before (raw file) | After (cleaned) |
|---|---|---|
| Rows | 6.78 M | **3.38 M** (one per reader × work) |
| Shelved only | 3.39 M (50 %) | 0 in the taste data; 1.51 M (catalog books, seed 0) kept as the want-to-read target |
| Read, unrated | 222,739 | 220,045 (kept, counted as *read* but not *liked*) |
| Read, 1–3★ | 0.96 M | 0.95 M |
| Liked (4–5★) | 2.22 M | 2.20 M |

**Editions → works, and the catalog threshold (C2 + E4).** Before merging, one book's likes are split across its paperback, Kindle and translated editions. 38,665 *editions* clear the "liked by ≥ 5 readers" cut, but they are only 34,913 distinct books, because several editions of the same bestseller each count separately. After merging, 38,744 *works* clear the cut, and they hold **76 % of all likes, against 69 %** before. The curve moves right: more books have enough evidence to be learnable.

![Editions vs works](figures/sample/w34_before_after_editions.png)

**Heavy readers (E2, mining only).** The top 1 % of readers produce **52 %** of all book pairs that association-rule mining counts. Capping each basket at the 99th percentile (733 liked books; 146 readers affected, books sampled down, nobody removed) cuts that to **24 %**. The cap applies only to rule mining. Every metric still averages over readers, so each reader counts once.

![Basket cap](figures/sample/w34_before_after_baskets.png)

**Rating scale (E9 → Model A's first step).** Readers use the stars differently: the spread of reader averages is 0.44★. Model A first removes each reader's and each book's bias, and learns only from what is left. The reader averages collapse to ≈ 0 (sd 0.02), and the rating spread falls from 0.97★ to 0.82★. This single step takes RMSE from 0.955 to 0.849.

![Rating normalisation](figures/sample/w34_before_after_ratings.png)

**Negative genre votes (C9).** 12,917 works (0.85 %) have negative genre vote counts in the raw metadata. All of them are clipped to 0 before genre shares are computed. Only **5 catalog books** are affected, so this is a correctness fix rather than one that moves results.

![Negative genre votes](figures/sample/w34_before_after_genres.png)

**Model B input (liked-only vs full history).** Using everything a reader has read, not just books rated ≥ 4★, gives the median reader 50 books of evidence instead of 33. This is worth +0.03 to +0.04 recall@10 for every collaborative model (§4.2).

![Model inputs](figures/sample/w34_before_after_inputs.png)

### 8.2 How we evaluate

Both models are tested on **validation readers the models never saw**. Settings are chosen on one half of them (val-tune) and every reported number comes from the other half (val-report). The sealed test readers are untouched.

**Model A: "how much would I like *this* book?"** For each validation reader we hide 20 % of their *rated* books, good and bad, and predict the stars from the rest.

| Metric | What it measures | Why we use it |
|---|---|---|
| **RMSE** (main) / MAE | Average error in stars; RMSE punishes big misses more | The standard rating-prediction metric, and it can't be gamed by imbalance |
| **AUC (liked)** | Chance that a book the reader liked (≥ 4★) is scored above one they didn't; 0.5 = chance | Ignores the 71 : 29 like/dislike imbalance |
| **Concordance** | For two hidden books of the *same* reader, how often the higher-rated one is ranked first | The product question: which of *my* candidate books will I like more? |
| **Call precision / dislike recall** | When it says "you'll like it", how often that's right; what share of the books they disliked it flags | What a user experiences, and the minority class reported separately |
| **Brier score + calibration** | Whether "80 % likely" really happens 80 % of the time | The P(like) number is shown to users, so it has to be honest |
| **Train vs validation RMSE** | Overfitting | |
| **Want-to-read AUC** | Whether it ranks a reader's want-to-read books above unread books of *matched popularity* | The professor's want-to-read question |

**Model B: "what should I read next?"** For each validation reader we hide 20 % of their *liked* books (the Week 2 protocol), give the model the rest, and ask for a top 10.

| Metric | What it measures | Why we use it |
|---|---|---|
| **Recall@10** (main) | Share of the hidden liked books found in the top 10 (out of at most 10) | Directly answers "did we recommend books they went on to like?" and is comparable with the Week 2 baselines |
| Precision@10 · Hit@10 · NDCG@10 | Hits ÷ 10 · readers with ≥ 1 hit · rewards hits near the top | Standard top-N companions |
| **Want-to-read hit@10 / recall@50** | Whether books from the reader's *want-to-read* shelf appear | An **independent target the model never trains on**, which addresses the "unseen = wrong" problem below |
| Coverage · popularity percentile · sequel share | How much of the catalog gets recommended · how mainstream the lists are · how many are the next book in a series they already read | Catches models that win by recommending bestsellers or obvious sequels |
| **Recall by popularity tier** | Recall on popular (top 1 %), mid (next 19 %) and niche (bottom 80 %) hidden books | Shows *what* a model gets right |
| Train gap · bootstrap CIs · seeds 1–2 | Overfitting · whether a difference is real · whether it holds on other splits | |

**What these offline numbers can't tell us.** A recommended book the reader has never seen counts as a miss, even if they would love it. So recall@10 is a **pessimistic lower bound**. It is still a fair way to *compare* models, because all of them face the same hidden books. That is why we added the want-to-read target and the coverage and tier checks. Whether people enjoy the *new* books we surface can only be measured with real readers. A small user study (teammates export their Goodreads library, run `predict`, and rate the 10 suggestions) is the natural next step; see [RUNNING_MODELS.md](RUNNING_MODELS.md).

**How we handle imbalance.** We use no class weights or resampling anywhere, deliberately:

| Imbalance | Size | How it's handled |
|---|---|---|
| Ratings skew positive | 65 % are ≥ 4★, 7 % are 1–2★ | AUC, calibration and dislike recall instead of accuracy. P(like) is *not* reweighted, so its probabilities stay calibrated. Weak spot: low ratings are pulled up toward the reader's average. |
| Readers' rating scales | Reader averages spread 0.44★ | Per-reader bias term (§8.1) |
| Liked vs. not, per reader (Model B) | ≈ 10 hidden books out of ≈ 39 k | Ranking metrics, which ignore the ratio. The LTR trains on a **candidate shortlist** of ≈ 120 books per reader (21,935 positives in 362,261 rows, about 1 : 16) instead of all 39 k. |
| Popularity | Gini 0.73; 57 % of books liked by one reader | Catalog threshold, RP3β's popularity penalty, popularity-matched negatives in the want-to-read test, tier recall |
| Heavy readers | Top 1 % → 52 % of pairs | P99 basket cap for mining; per-reader averaging; results by history length (§4.5) |
| Genre | Fantasy 28 %, poetry 1 % | All genres mined together (readers span a median of 7); diversity re-ranking tested in the Weeks 3–4 rule experiments |

### 8.3 Scoreboard so far (val-report [S])

![Scoreboard](figures/sample/w34_scoreboard.png)

**Model A, rating prediction** ([details](WEEK3.md))

| Model | RMSE ↓ | MAE ↓ | AUC liked ↑ | Concordance ↑ | Call precision ↑ | Dislike recall ↑ |
|---|---|---|---|---|---|---|
| Global mean (dummy) | 0.986 | 0.744 | 0.500 | 0.500 | 0.713 | 0.000 |
| Book's average (single feature) | 0.955 | 0.757 | 0.633 | 0.625 | 0.721 | 0.060 |
| + reader & book bias | 0.849 | 0.658 | 0.764 | 0.629 | 0.778 | 0.352 |
| Item-kNN (best single) | 0.797 | 0.591 | 0.805 | 0.688 | 0.802 | 0.437 |
| **GBM on 48 features (final)** | **0.763** | **0.573** | **0.829** | **0.722** | **0.822** | **0.515** |
| P(like) classifier | – | – | 0.833 | 0.722 | 0.819 | 0.502 |

The P(like) classifier has a Brier score of 0.143 and is well calibrated. The GBM's RMSE on seeds 1 and 2 is 0.769 and 0.767.

**Model B, top-10 recommendation** ([details](#4-results-val-report))

| Model | Input | Recall@10 ↑ | Precision@10 | Hit@10 | NDCG@10 | Want-to-read hit@10 | Coverage | Sequel share |
|---|---|---|---|---|---|---|---|---|
| Random | full | 0.001 | 0.001 | 0.6 % | 0.001 | 1.9 % | 41.7 % | 0.4 % |
| Popularity | full | 0.095 | 0.075 | 38.2 % | 0.109 | 31.4 % | 0.1 % | 20.0 % |
| V1 rules (Week 2) | liked | 0.253 | 0.197 | 66.5 % | 0.278 | 38.1 % | 2.0 % | 46.2 % |
| Tuned rules (AR-best) | liked | 0.312 | 0.240 | 74.7 % | 0.328 | 36.8 % | 7.2 % | 52.4 % |
| Tuned rules (AR-best) | full | 0.346 | 0.267 | 75.9 % | 0.367 | 43.0 % | 7.4 % | 55.3 % |
| EASE | liked | 0.356 | 0.266 | 80.4 % | 0.367 | 49.1 % | 8.6 % | 45.0 % |
| EASE | full | 0.397 | 0.299 | 82.0 % | 0.414 | 56.7 % | 8.4 % | 43.0 % |
| iALS | full | 0.296 | 0.218 | 76.5 % | 0.307 | **57.5 %** | 4.8 % | 28.6 % |
| Rank fusion | full | 0.399 | 0.303 | 82.1 % | 0.413 | 54.8 % | 8.6 % | 48.4 % |
| **LTR + Model A (best)** | full | **0.444** | **0.339** | **83.9 %** | **0.464** | 53.5 % | **12.1 %** | 52.1 % |

The LTR + Model A model beats the tuned rules by +0.097 recall@10 (95 % CI [0.089, 0.105]). EASE beats the rules by +0.045 to +0.049 on all three seeds.

![Recall by popularity tier](figures/sample/w34_tier_recall.png)

**What the tier chart adds:** the best overall model is also the best at finding mid-popularity and niche books. Its niche recall is 0.059, against 0.015 for EASE and 0.020 for the rules. iALS wins on want-to-read but finds almost no niche liked books (0.001). So no single number tells the whole story, which is why we report all of them.

---

## 9. Summary: what worked, what didn't

| Idea | Result vs tuned rules (Recall@10, val-report) | Why |
|---|---|---|
| EASE (linear autoencoder) | ✓ **+0.045** liked / +0.051 full | Uses all of the reader's books with partial (non-double-counted) weights |
| Item-kNN, k = 5 | = +0.006 (n.s.), more coverage | Few strong neighbours, the same lesson as max-confidence rules |
| RP3β (graph walk + popularity penalty) | ✗ −0.032, but best coverage / tail of the accurate models | The β dial trades accuracy for discovery; strong memorisation (train gap 0.27) |
| PureSVD / iALS | ✗ −0.02 to −0.04 on liked (even after a second tuning pass); ✓ **best on want-to-read** (iALS +0.15) | Smooth taste profiles: fewer sequels, more "community" books |
| Content only (shelf tags) | ✗ −0.24 | Text describes books but not which ones a reader's community reads |
| Model A (predicted stars) as ranker | ✗✗ −0.31 | Recommends niche books loved by the few who read them (selection) |
| Full reading history as input | ✓ +0.03–0.04 for every collaborative model (content: −0.006) | 1–3★ reads still place a reader in a reading community |
| Rank fusion | ≈ +0.004 (noise) | Members make overlapping errors |
| **LTR + Model A features** | ✓✓ **+0.097** (CI [0.089, 0.105]) | Learns when to trust which generator, plus author / series / evidence-strength features from Model A |
| + Model A's predicted stars | ≈ +0.0003 | Liking ≠ choosing (Week 3) |

## 10. Limitations and what's next
- **One sample, one test set still sealed.** All numbers are [S] validation. Week 5 runs the full data (disk space permitting) and opens the sealed test set **once**, for the finalists: popularity, AR-best, EASE, fusion and the LTR with Model A.
- **The want-to-read target has no time order.** Some want-to-read books may have been shelved *after* reading similar books, which we can't see. It measures association with intent, not prediction of the future.
- **The LTR is the most complex model.** It needs four generators, Model A's feature pipeline and a GBM. EASE alone gets 89 % of its accuracy with one matrix, so we'd ship EASE first if simplicity matters.
- **EASE models only the 20 k most popular books** (89 % of hidden liked books). On the full data this becomes the main scaling constraint: a 50 k × 50 k inverse needs ~10 GB in float32.
- **Offline metrics reward sequels.** Half of every accurate model's list is the next book in a series. Whether to show those is a product decision (Weeks 3–4 X5), and the want-to-read results suggest readers don't need help finding them.
