CELLS = [
r'''md:# 7. Model B, advanced: better top-10 recommenders

**Starting point:** the best association rules from notebook 5 (Recall@10 ≈ 0.31). The rules use one of the reader's books at a time. The models here combine the reader's whole history.

**How everything is scored** is the same as in notebook 5: hide 20% of each validation reader's liked books, recommend 10 from the rest, and measure **Recall@10**, the share of hidden liked books that made it into the 10.

Every setting is chosen on **val-tune** readers, and every number below is on **val-report** readers (see notebook 6 for the reader groups).

Other scores shown (notebook 4 explains them):
- **Hit@10:** share of readers with at least one hit.
- **Want-to-read hit@10:** share of readers whose top 10 contains a book from their want-to-read shelf. The model never sees that shelf.
- **Coverage:** share of the catalog recommended to anyone.
- **Sequel share:** share of recommendations that are the next book in a series the reader already reads.''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *

import time
from gmba.config import load_config
from gmba.w34.data import Prep
from gmba.w34 import topn                                  # the recommender models
from gmba.w34.exp_w4 import EvalUsers, top_lists, metrics  # the shared evaluation code
from gmba.recommend.rerank import series_matrix

config = load_config("sample")
prep = Prep(config, seed=0)           # Weeks 3-4 data: reading histories, reader groups, hold-outs
catalog = prep.cat
title = catalog.title.fillna("?").to_numpy()

# The project's evaluation code switches matplotlib to "save to file" mode; switch back to showing charts here
%matplotlib inline''',

r'''md:## 1. EASE, the best single model

**EASE** learns, for every book, how much each *other* book in your history should count toward it, **after accounting for the rest of your history**, so the same evidence isn't counted twice. It has a single exact formula:

1. **X** = the reader × book table of training readers (1 = read).
2. **G = Xᵀ X**: how often each pair of books was read by the same readers.
3. Add **λ** (the penalty strength) to the diagonal of G, so the model can't simply memorise.
4. **P = G⁻¹** (the matrix inverse).
5. **B = −P / diag(P)**, with the diagonal set to 0, so a book can't recommend itself.
6. A reader's scores = **their row of X × B**. The 10 highest unread books are the recommendation.

The same formula first on a toy example with 4 books, so each step can be seen:''',

r'''# 5 readers x 4 books (1 = read). Books 0 and 1 are usually read together; so are books 2 and 3.
toy_X = np.array([[1, 1, 0, 0],
                  [1, 1, 0, 0],
                  [1, 0, 0, 0],
                  [0, 0, 1, 1],
                  [0, 1, 1, 1]], dtype=float)
penalty = 0.5

G = toy_X.T @ toy_X                                  # step 2: co-reading counts
G = G + penalty * np.eye(4)                          # step 3: add the penalty to the diagonal
P = np.linalg.inv(G)                                 # step 4: invert
B = -P / np.diag(P)                                  # step 5: divide each column by minus its diagonal
np.fill_diagonal(B, 0)                               #         a book never recommends itself

print("B[i, j] = how much reading book i counts toward recommending book j")
print(pd.DataFrame(B, index=[f"read book {i}" for i in range(4)], columns=[f"book {j}" for j in range(4)]).round(2))

new_reader = np.array([1, 0, 0, 0])                  # someone who read only book 0
print("\nscores for a reader who read only book 0:", (new_reader @ B).round(2), "-> recommend book 1")''',

r'''md:### Fit EASE on the real data (live, about 2 minutes)

The real table has 14,769 training readers. EASE uses the **20,000 most popular books**, which hold 89% of hidden liked books. Inverting a 20,000 × 20,000 matrix with plain `np.linalg.inv` takes about 10 minutes, so the project's `topn.EASE` class does exactly the steps above with a faster method for symmetric matrices (a Cholesky inverse).''',

r'''# Training readers = fit + stack groups. "read" = every book they read (the input that won in section 4)
train_readers = np.concatenate([prep.group("fit"), prep.group("stack")])
X_read, _ = prep.matrix("read", users=train_readers)       # readers x books, 1 = read
X_liked, _ = prep.matrix("pos", users=train_readers)       # readers x books, 1 = rated 4+ stars
print(f"training table: {X_read.shape[0]:,} readers x {X_read.shape[1]:,} books")

start = time.time()
ease = topn.EASE(lam=100, n_top=20000).fit(X_read)        # lambda = 100 was best on val-tune (section 3)
print(f"EASE fitted in {time.time() - start:.0f} seconds")

popularity = topn.Popularity().fit(X_liked)                # baseline: most-liked books first''',

r'''# Score both models on val-report readers, first with only their liked books as input, then their full history
like_counts = np.asarray(X_liked.sum(axis=0)).ravel()       # used to break ties toward more popular books
series = series_matrix(catalog)                            # which books share a series (for the sequel share)

rows = []
for input_books in ["liked", "full"]:
    readers = EvalUsers(prep, "val_report", input_books)
    for name, model in [("popularity", popularity), ("EASE", ease)]:
        lists = top_lists(model, readers, like_counts)          # each reader's ranked list
        scores, _ = metrics(lists, readers, catalog, series)
        rows.append({"model": name, "input": input_books, "readers": scores["n_users"],
                     "Recall@10": scores["recall@10"], "Hit@10": scores["hit@10"],
                     "want-to-read hit@10": scores["tbr_hit10"], "coverage": scores["coverage"],
                     "sequel share": scores["series_obvious"]})
pd.DataFrame(rows)''',

r'''md:This reproduces the reported numbers: EASE **0.356** with liked books as input and **0.397** with the full history, against popularity's 0.088 and 0.095.

### One reader's list''',

r'''readers = EvalUsers(prep, "val_report", "full")
history_sizes = [len(books) for books in readers.obs]
r = int(np.argsort(history_sizes)[len(history_sizes) // 2])       # a reader with a typical (median) history

ease_top10 = top_lists(ease, readers, like_counts)[r, :10]
hidden = set(readers.hidden[r])
want_to_read = set(readers.tbr[r])

print(f"reader {readers.users[r]} has {history_sizes[r]} books in their history, for example:")
for book in readers.obs[r][:6]:
    print("   ", title[book])
pd.DataFrame({"EASE recommends": title[ease_top10],
              "hidden liked book?": ["yes" if b in hidden else "" for b in ease_top10],
              "on their want-to-read shelf?": ["yes" if b in want_to_read else "" for b in ease_top10]})''',

r'''md:## 2. Every algorithm that was tried (input: liked books only)''',

r'''results = load_result("w4_models.csv")
names = {"R1_popularity": "Popularity", "A4_mf_as_ranker": "Model A as a recommender", "B6_content": "Content only (shelf tags)",
         "B5_ials": "iALS", "B4_puresvd": "PureSVD", "B2_rp3beta": "RP3beta", "AR_best_rules": "Best rules (notebook 5)",
         "B1_itemknn": "Item kNN", "B3_ease": "EASE"}
columns = {"recall@10": "Recall@10", "hit@10": "Hit@10", "tbr_hit10": "want-to-read hit@10",
           "coverage": "coverage", "series_obvious": "sequel share"}

liked_input = results[results.input == "liked"].set_index("model").loc[list(names), list(columns)]
liked_input = liked_input.rename(index=names, columns=columns)
liked_input''',

r'''bar_chart(liked_input.index, liked_input["Recall@10"], "Recall@10 on val-report readers (input: liked books)", "Recall@10",
          colors=[GREY, ORANGE, ORANGE, ORANGE, ORANGE, ORANGE, GREY, BLUE, BLUE])''',

r'''md:| Model | What it does | Why it scored what it did |
|---|---|---|
| **EASE** | the formula in section 1 | combines all your books at once, each weighted after accounting for the others; +0.045 over the rules |
| **Item kNN** | for each of your books, add its 5 most similar books (similar = read by the same people) | ties the rules (0.318 vs 0.312) but recommends 1.6× more of the catalog |
| **RP3β** | random walk: reader → their books → other readers → those readers' books, with a penalty on popular books | the popularity penalty is a dial; also the biggest overfitting gap (section 3) |
| **iALS, PureSVD** | matrix factorisation for "read or not" data / compress the reader × book table | worse at finding hidden liked books, but **iALS is best at want-to-read** (0.52): they smooth toward general taste and recommend fewer sequels |
| **Content only** | books whose shelf tags are similar to yours | covers the most of the catalog (18%), but tags can't tell which of thousands of similar novels your community reads |
| **Model A as a recommender** | rank every book by Model A's predicted stars | fails (0.003): everyone gets the same books that devoted fans love. "How much will you like it?" ≠ "what should you read?" |

## 3. How each model's main setting was tuned (val-tune readers)''',

r'''# The first tuning pass plus the second, extended pass (which tried the settings at the edges)
tuning = pd.concat([load_result("w4_tuning.csv"), load_result("w4_tuning_extended.csv")])
tuning = tuning[(tuning.group == "val_tune") & (tuning.input == "liked") & (tuning.train == "read")]

fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))

knn = tuning[(tuning.family == "itemknn") & (tuning.shrink == 10)].sort_values("k")
axes[0].plot(knn.k, knn["recall@10"], marker="o", color=BLUE)
axes[0].set(xscale="log", title="Item kNN: number of neighbours", xlabel="k", ylabel="Recall@10")

rp3 = tuning[(tuning.family == "rp3beta") & (tuning.alpha == 0.5)].sort_values("beta")
axes[1].plot(rp3.beta, rp3["recall@10"], marker="o", color=BLUE)
axes[1].set(title="RP3beta: popularity penalty", xlabel="beta (0 = none, 1 = full)")

ease_grid = tuning[(tuning.family == "ease") & (tuning.n_top == 10000)].sort_values("lam")
axes[2].plot(ease_grid.lam, ease_grid["recall@10"], marker="o", color=BLUE)
axes[2].set(xscale="log", title="EASE: penalty strength (10,000-book version)", xlabel="lambda")
plt.tight_layout()
plt.show()''',

r'''md:**What it showed:**
- **Item kNN works best with very few neighbours (k = 5).** Adding many weak neighbours drags the list back to popular books, the same lesson as "strongest rule beats adding up rules" in notebook 5.
- **RP3β's popularity penalty is a dial:** no penalty (0.155) recommends bestsellers, a full penalty (0.066) recommends obscure books; **0.6** was best.
- **EASE:** λ = 10 overfits and λ = 3,000 underfits; **λ = 100** was best.

### Overfitting check: training readers vs validation readers''',

r'''gap = load_result("w4_train_gap.csv").set_index("model").loc[["R1_popularity", "AR_best_rules", "B1_itemknn", "B5_ials", "B3_ease", "B2_rp3beta"]]
gap = gap.rename(index=names)
two_bar_chart(gap.index, gap["recall@10_train"], gap["recall@10_val"], "training readers", "validation readers",
              "Recall@10 on training vs validation readers", "Recall@10")''',

r'''md:**RP3β has a huge gap (0.553 vs 0.280):** its walk can reach a training reader's own hidden books *through that reader themselves*. Choosing models by training score would have picked one of the worst models. That's why every choice is made on validation readers.

## 4. Give the models the reader's whole history

So far the input was only liked books (4–5★). A real Goodreads export contains *every* book read, including 1–3★ and unrated ones. Even a book someone rated 2★ shows which reading community they belong to.''',

r'''by_input = results[results.model.isin(names)].pivot_table(index="model", columns="input", values="recall@10")
by_input["change"] = by_input.full - by_input.liked
by_input = by_input.rename(index=names).loc[[n for n in names.values() if n != "Model A as a recommender"]]
by_input.columns = ["Recall@10, full history", "Recall@10, liked only", "change"]
by_input[["Recall@10, liked only", "Recall@10, full history", "change"]]''',

r'''md:**Result:** +0.03 to +0.04 for every collaborative model (EASE 0.356 → 0.397, rules 0.312 → 0.346). The one exception is content-only, which treats every input book as "more like this", so disliked books pull it the wrong way. **Kept: the product should ask for the full export, not just favourites.**

## 5. Combine models

| Method | How it works |
|---|---|
| **Rank fusion** | blend 5 models' lists by rank position; 242 weight combinations tried on val-tune |
| **Learning to rank, model ranks only** | take the top 50 from EASE, RP3β, iALS and the rules (≈ 120 candidates per reader); a gradient-boosting model re-orders them using each model's rank |
| **Learning to rank + Model A's features** | the same, plus Model A's features: same-author history, how much evidence kNN had, basket co-occurrence, series |
| **+ Model A's predicted stars** | also give it Model A's star and chance-of-liking predictions |''',

r'''combine = {"B3_ease": "EASE alone", "B7_fusion": "rank fusion", "B8_ltr_generators_only": "learning to rank, model ranks only",
           "B8_ltr_+modelA_features": "learning to rank + Model A's features",
           "B8_ltr_+modelA_features+predictions": "+ Model A's predicted stars"}
combined = results[(results.input == "full") & results.model.isin(combine)].set_index("model").loc[list(combine), list(columns)]
combined.rename(index=combine, columns=columns)''',

r'''ltr = load_result("w4_ltr.csv")
ceiling = ltr[ltr.variant == "candidate_pool_ceiling"].set_index("group")[["pool_size", "recall_ceiling"]]
ceiling.columns = ["candidates per reader", "share of hidden liked books that are among the candidates"]
ceiling''',

r'''md:**What it showed:**
- **Rank fusion: +0.002, which is noise.** The models mostly agree, so blending adds little. **Dropped.**
- **Learning to rank helps (0.408)**: it learns *which model to trust when they disagree*.
- **Adding Model A's features gives the best result: 0.444.** That's +0.097 over the rules, with a confidence interval of [0.089, 0.105].
- **Adding Model A's predicted stars changes nothing** (0.444). The useful features are about *how strong the evidence is* ("you've liked 3 books by this author"), not about how many stars you'd give. Liking a book and choosing to read it are different questions (see the want-to-read test in notebook 6).
- The candidate pool contains 73% of hidden liked books, so re-ranking can at most reach 0.73.

Which features the final model relies on (recall lost when each is shuffled):''',

r'''importance = load_result("w4_ltr_importance.csv").head(10)
bar_chart(importance.feature, importance.recall_drop, "Learning to rank: top 10 features", "Recall@10 lost when shuffled",
          number_format="{:.4f}")''',

r'''md:## 6. Is the improvement real?

**Paired bootstrap:** for every val-report reader, take model A's recall minus model B's recall on the *same* reader, and resample readers 1,000 times. If the 95% interval doesn't include 0, the difference is real.''',

r'''boot = load_result("w4_bootstrap.csv")
vs_rules = boot[(boot.vs == "AR_best_rules") & (boot.metric == "recall") & boot.model.isin(["B1_itemknn", "B3_ease", "B7_fusion", "B8_ltr_+modelA_features+predictions"])]
vs_rules = vs_rules[["model", "input", "diff", "ci_lo", "ci_hi"]].replace({**names, **combine})
vs_rules.columns = ["model", "input", "Recall@10 minus best rules", "95% interval low", "95% interval high"]
vs_rules''',

r'''robust = load_result("w4_robustness.csv")
robust = robust[(robust.input == "liked")].pivot_table(index="model", columns="seed", values="recall@10")
robust.insert(0, 0, results[results.input == "liked"].set_index("model")["recall@10"])
robust = robust.loc[["R1_popularity", "AR_best_rules", "B1_itemknn", "B5_ials", "B2_rp3beta", "B3_ease", "B7_fusion"]].rename(index={**names, **combine})
robust.columns = [f"seed {s}" for s in robust.columns]
print("Recall@10 (liked input) on val-report readers of 3 different splits:")
robust''',

r'''md:EASE beat the rules by +0.045, +0.049 and +0.049 on the three splits, about 7× the split-to-split noise, and the order of the models is the same every time.

## 7. Who does it work for?''',

r'''slices = load_result("w4_slices.csv")
by_history = slices.pivot_table(index="model", columns="obs_bucket", values="recall@10")
by_history = by_history.loc[["R1_popularity", "AR_best_rules", "B1_itemknn", "B5_ials", "B3_ease", "B7_fusion"], ["4-9", "10-49", "50-199", "200+"]]
by_history.rename(index={**names, **combine}).rename_axis(columns="books in the reader's history")''',

r'''md:- **Light readers (4–9 books):** few rules fire, so the rules are weakest; EASE does better.
- **Heavy readers (200+ books):** combining models pays off most, because with long histories the models disagree more.

## Summary

| Final model | Recall@10 (val-report) | Sealed test (notebook 8) |
|---|---|---|
| Popularity | 0.095 | 0.104 |
| Best rules (notebook 5), full history | 0.346 | |
| **EASE alone**, the simple option | **0.397** | **0.392** |
| **Learning to rank + Model A's features**, the best | **0.444** | **0.444** |

**Why keep EASE as an option:** learning to rank needs four recommenders, Model A's feature pipeline and a gradient-boosting model. EASE alone is one matrix and reaches 89% of the best model's accuracy.

**How the two models fit together:** Model B picks candidate books, Model A's features help re-rank them, and when a reader clicks a book Model A gives the predicted stars, the chance they'll like it and the reason.

**Still open:** about half of every accurate list is sequels; whether to show them is a product decision. EASE covers only the 20,000 most popular books, which becomes the main scaling limit on the full data.''',
]
