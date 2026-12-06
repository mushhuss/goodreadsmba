# Notebook 05: improving Model A, "How much would this reader like *this* book?"

**Where we were after Week 3.** Model A ([WEEK3.md](WEEK3.md)) is a gradient-boosting stack on **48 features**, built on top of four base models: bias, item-kNN, MF and content-kNN. It reaches **RMSE 0.763** and AUC 0.83 on val-report. Three things were left open:
- **Dislikes are weak.** It warns about only half of the books a reader ends up disliking, and 1–2★ ratings are badly predicted (Week 3 §8).
- **Model B's signal isn't used.** Week 4 showed that Model A's features help Model B (+0.035). The reverse was never tried.
- **One regressor predicts one number.** It never models the shape of the star distribution.

**This notebook** keeps Week 3's protocol exactly as it was and tries:
1. **Model B features** from EASE+ ([NOTEBOOK04_MODEL_B_IMPROVEMENTS.md](NOTEBOOK04_MODEL_B_IMPROVEMENTS.md)).
2. **Dislike features**: does this book resemble books *this reader* rated low?
3. **A 5-class star model**, blended with the regressor.

> **[S]**: 3 % user sample, seed 0. Every choice is made on **val-tune**; every reported number is on **val-report** (2,145 readers, 46,084 hidden ratings). Notebook: [`notebooks/05_model_a_improvements.ipynb`](../notebooks/05_model_a_improvements.ipynb) (27 cells, ~15 min to run). It reuses `src/gmba/w34/` unchanged; charts are inside the notebook.

---

## 1. Evaluation design (unchanged from Week 3)

| | What | Why |
|---|---|---|
| **Target** | Week 3's hold-out: a random 20 % of each validation reader's **rated** books (any star value) | Directly comparable with [WEEK3.md](WEEK3.md) |
| **Who is used for what** | **fit** (11,769) fits every base model, **including EASE+**. **stack** (3,000; 62,263 rows) trains the GBM. **val-tune** (42,912 rows) picks every setting. **val-report** (46,084 rows) gives every reported number. | Same leakage protection as Week 3 §1.2. EASE+ never sees stack or validation readers' ratings. |
| **Reproduction check** | Re-fit Week 3's stage 1 (tuned `w3_selected` settings) and the 48-feature GBM | **0.7636 vs 0.7631** published. The 0.0005 gap comes from newer library versions (pandas 3, scikit-learn 1.9). |
| **Metrics** | RMSE, MAE, AUC (liked), concordance, call precision, dislike recall, Brier; **RMSE per true star** | Same as Week 3 §1.3, plus a per-star view to check dislikes |
| **Significance** | Paired bootstrap over readers on **per-reader MSE**, 95 % CI | Same as Week 3 §4 |

**Windows note.** The notebook adds a one-line stand-in for the Unix-only `resource` module. No file in `src/` was changed.

---

## 2. Data preparation: new features (48 → 59)

Every new feature is computed from the reader's **observed** history and **fit-user** models only. The hidden rating is never used.

### 2.1 Model B features (3)

EASE+ (loved star weights, other readers' shelves at 0.5, λ = 100, 20 k books) is re-fitted on **fit users only**.

| Feature | Meaning | Corr. with stars (val-tune) | Missing |
|---|---|---|---|
| `ease_score` | EASE+ score of the target book for this reader | +0.27 | 11 % |
| `ease_pct` | Its percentile among all books the reader hasn't read (1 = top pick) | +0.10 | 11 % |
| `tbr_aff` | How strongly the reader's own want-to-read shelf points to this book (EASE+ weights). The shelf never contains the target, which is a read book. | +0.05 | 14 % |

### 2.2 Dislike features (8)

Week 3's kNN works on rating *residuals*, and its content features compare the book with the reader's liked and disliked books overall. These features ask directly about the reader's **low-rated** books.

| Feature | Meaning | Corr. with stars (val-tune) |
|---|---|---|
| `low_maxsim` / `high_maxsim` | Highest rating-similarity (Week 3's kNN similarity) between the target and the reader's 1–2★ / 4–5★ books | −0.20 / +0.21 |
| `low_mass` | Share of the target's neighbour similarity that falls on the reader's 1–3★ books | **−0.47** |
| `knn_stars` | Similarity-weighted average of the reader's **raw** stars on the 40 nearest books | **+0.53** |
| `auth_low_n` / `auth_high_n` | Books by the same author the reader rated 1–2★ / 4–5★ | −0.15 / +0.18 |
| `u_low_share` / `u_n_low` | How often, and how many times, the reader gives 1–2★ | −0.30 / −0.25 |

**Feature engineering rubric:** like Week 3's personal residuals, these replace high-cardinality information (which books, which authors) with a **per-reader statistic**.

---

## 3. Models and tuning

| Model | What it does | Tuned on val-tune | Chosen |
|---|---|---|---|
| A9 GBM (Week 3) | `HistGradientBoostingRegressor` on 48 features | (Week 3) | lr 0.03, 31 leaves, L2 = 1 |
| **A9 + new features** | Same GBM and settings on 48 + feature groups | feature set {+ Model B, + dislike, + both} | **+ both (59 features)** |
| **A11 5-class star model** | `HistGradientBoostingClassifier` on the 59 features, predicting P(1★) … P(5★). Prediction = expected star Σ k·P(k★); P(like) = P(4★) + P(5★). | — | — |
| **A12 Blend** | α · regressor + (1 − α) · expected star from A11 | α {0, 0.25, 0.5, 0.75, 1} | **α = 0.5** |

**Feature sets, RMSE on val-tune**

| Feature set | RMSE (val-tune) |
|---|---|
| Week 3 (48) | 0.7750 |
| + Model B (51) | 0.7729 |
| + dislike (56) | 0.7747 |
| **+ Model B + dislike (59)** | **0.7728** |

**Blend weight, RMSE on val-tune**

| α (weight on regressor) | 0 (classifier only) | 0.25 | **0.5** | 0.75 | 1 (regressor only) |
|---|---|---|---|---|---|
| RMSE | 0.7719 | 0.7708 | **0.7706** | 0.7713 | 0.7728 |

- **Model B features help on val-tune; dislike features alone don't.** Their information is already in Week 3's kNN residuals.
- **The classifier alone beats the regressor** (0.7719 vs 0.7728), and the 50/50 blend beats both. The two make different errors.

---

## 4. Results (val-report: 2,145 readers, 46,084 hidden ratings)

| Model | RMSE ↓ | MAE ↓ | AUC liked ↑ | Concordance ↑ | "You'll like it" precision | Dislikes caught |
|---|---|---|---|---|---|---|
| A9 GBM, Week 3 (re-fit) | 0.7636 | 0.574 | 0.829 | 0.720 | 82.2 % | 51.4 % |
| A9 + Model B + dislike features | 0.7613 | 0.572 | 0.830 | 0.719 | 82.3 % | 51.8 % |
| **A12 Blend, α = 0.5 (final)** | **0.7588** | **0.568** | **0.831** | **0.722** | **82.3 %** | 51.7 % |

| P(like) model | AUC liked | Brier ↓ | Precision | Dislikes caught |
|---|---|---|---|---|
| A10 GBM classifier (Week 3) | 0.833 | 0.143 | 81.9 % | 50.3 % |
| **A11 5-class model, P(4★) + P(5★)** | **0.835** | **0.142** | 81.9 % | 50.3 % |

**Are the gaps real?** Paired bootstrap over readers on per-reader MSE vs Week 3:

| Comparison | Δ MSE | 95 % CI |
|---|---|---|
| + Model B + dislike features | −0.0022 | [−0.0058, +0.0019] (not significant) |
| **Blend (final)** | **−0.0056** | [−0.0094, −0.0013] |

### 4.1 Dislikes: RMSE by true star

| True rating | Share of hidden ratings | Week 3 GBM | Final blend |
|---|---|---|---|
| 1★ | 2.1 % | 2.112 | 2.116 |
| 2★ | 5.3 % | 1.401 | 1.396 |
| 3★ | 21.3 % | 0.744 | 0.741 |
| 4★ | 35.6 % | 0.445 | 0.438 |
| 5★ | 35.7 % | 0.741 | 0.734 |

**The gain is entirely on 3–5★ books. 1–2★ errors didn't change**, even with eight features built for them.

### 4.2 The Goodreads-wide statistics (leakage check)

Week 3 §2.1 noted that Goodreads-wide averages and counts include our validation readers' own ratings. Week 3's ablation showed they're worth only 0.003. Re-checked for the new feature set:

| Model | RMSE (val-report) |
|---|---|
| A9 + Model B + dislike, **with** Goodreads-wide stats | 0.7613 |
| A9 + Model B + dislike, **without** Goodreads-wide stats | **0.7636** (= Week 3) |

- The new features' gain is **the same size as the Goodreads-wide stats' contribution**. Without those stats, the new feature set is level with Week 3.
- The blend wasn't re-run without them, so its leak-free RMSE isn't measured.

### 4.3 What the comparison tells us

1. **Model B helps Model A.** EASE+'s score is the most useful new feature: it is a top-10 feature in permutation importance and makes the largest val-tune gain (0.7750 → 0.7729). Week 4 showed Model A → Model B; this is the other direction. "Would this reader pick this book?" carries information beyond "how do similar books score?".
2. **Modelling the whole star distribution helps more than any new feature.**
   - The 5-class model makes different errors from the regressor, and blending the two is what makes the improvement significant (CI clear of 0).
   - It also gives slightly better and better-calibrated P(like) (AUC 0.833 → 0.835, Brier 0.143 → 0.142).
   - This is the same lesson as Week 3's stacking: combining models only helps when their errors differ.
3. **Dislike features are informative but redundant.** `knn_stars` (+0.53) and `low_mass` (−0.47) correlate with stars more strongly than any Model B feature. But Week 3's kNN residuals and content similarity already carry that information, so they add nothing on top.
4. **Dislikes are limited by the data, not by the model.** Only 7.5 % of hidden ratings are 1–2★. Readers rarely finish and rate books they dislike, which is the selection bias of Week 3 §8. No feature set we tried moves 1–2★ errors.
5. **The honest headline is "small gain, possibly leakage-driven".**
   - With Goodreads-wide stats, the final model is significantly better than Week 3 (0.7636 → 0.7588).
   - Without them, the new features are level with Week 3.
   - For the report: quote the leak-free comparison as the main result, and 0.7588 as secondary, with this caveat.

---

## 5. Summary: what worked, what didn't

| Idea | Result (RMSE, val-report) | Why |
|---|---|---|
| Model B features (EASE+ score, percentile, shelf affinity) | ✓ best new feature group (val-tune −0.002) | "Would they pick it?" ≠ "how do similar books score?" |
| Dislike features | = redundant (val-tune −0.0003) | Week 3's kNN residuals already encode them |
| Both groups | ~ 0.7613 (−0.002, n.s.) | |
| **5-class star model + 50/50 blend** | ✓ **0.7588** (Δ MSE −0.0056, CI [−0.0094, −0.0013]) | Different errors from the regressor |
| 5-class P(like) | ✓ AUC 0.835, Brier 0.142 (Week 3: 0.833, 0.143) | Probabilities come straight from the star distribution |
| 1–2★ prediction | ✗ unchanged | Too few low ratings (7.5 %) |
| Without Goodreads-wide stats | = 0.7636, same as Week 3 | The new features' gain ≈ the leaky features' gain |

## 6. Limitations and what's next
- **One seed.** Week 3 re-ran on seeds 1 and 2 (§6). Do the same before quoting 0.7588.
- **Leak-free blend not measured.** Re-run the blend without Goodreads-wide stats to get the honest final number.
- **Dislikes.** Try class weights or an ordinal loss that penalises missing a 1–2★ more, and report dislike recall next to RMSE.
- **Close the loop (notebook 06, not built).** Feed the improved Model A features into Model B's re-ranker together with EASE+. Notebook 04 found that the re-ranker is limited by its features ([NOTEBOOK04_MODEL_B_IMPROVEMENTS.md](NOTEBOOK04_MODEL_B_IMPROVEMENTS.md) §4.5).
