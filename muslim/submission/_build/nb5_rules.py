CELLS = [
r'''md:# 5. Model B, version 1: association rules

**The question:** given the books a reader has read, which 10 books should they read next?

**Version 1 answers it with market basket analysis.** Each reader's books are one *basket*, like one shopping trip, and we look for books that are often in the same basket.

Terms used throughout:

| Term | Meaning | Example |
|---|---|---|
| **Basket** | The set of books one reader has read | {Hunger Games, Catching Fire, Divergent} |
| **Support** | The share of baskets that contain a set of books | 150 of 15,000 readers read both → 1% |
| **Rule A → C** | "Readers who read A also read C" | Hunger Games → Catching Fire |
| **Confidence** | Of the readers who read A, the share who also read C | 0.80 = 80% |
| **Lift** | Confidence ÷ how common C is overall. Above 1 means A makes C more likely than usual | 5 = five times the usual rate |

**How this notebook is organised:**
- **Part A (live):** build the baskets, mine the rules and score them on validation readers, all in under a minute.
- **Part B (saved experiments):** every improvement step, in the order it was tried, with what was kept and why.

**The score** everywhere is **Recall@10** on validation readers. For each validation reader we hide 20% of their liked books, recommend 10 from the other 80%, and measure the share of hidden books that made it into the 10.''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gmba.config import load_config
from gmba.catalog import load_catalog
from gmba.transactions import build_baskets
from gmba.mining.fim_backend import mine_inprocess, itemsets_to_frame, abs_support
from gmba.mining.rules import generate_rules
from gmba.split import load_holdout

config = load_config("sample")          # settings for the 3% sample (configs/base.yaml + configs/sample.yaml)
catalog = load_catalog(config, seed=0)   # the 38,744 recommendable books
title = catalog.title.to_numpy()         # title[book_number] -> book title''',

r'''md:## Part A. Build and test the final rules model live

### A1. One basket per training reader

We use the settings that won in Part B: a basket holds **every book the reader read** (not only the ones they liked), and baskets bigger than the 99th percentile are **randomly cut down** so a few heavy readers can't dominate (see notebook 3). For these every-book-read baskets the 99th percentile is 731 books; the 733 quoted in the EDA was measured on liked-only baskets.

Only **training** readers are used. Validation and test readers never influence the rules.''',

r'''baskets = build_baskets(config, seed=0, variant="read", cap=True)

# X is a table with one row per reader and one column per book: 1 = the book is in that reader's basket
X = baskets.X
n_baskets, n_books = X.shape

print(f"training readers (baskets): {n_baskets:,}")
print(f"books in the catalog:       {n_books:,}")
print(f"basket size cap (99th pct): {baskets.cap} books")
print(f"average basket size:        {X.sum(axis=1).mean():.0f} books")''',

r'''md:### A2. Find frequent pairs of books (FP-Growth)

A pair of books is **frequent** if at least 0.1% of baskets contain both. That's the minimum support chosen in step 3 of Part B. We only need pairs, because 1-book rules (A → C) won in step 5.''',

r'''# The mining library wants each basket as a plain list of book numbers
transactions = [X[row].indices.tolist() for row in range(n_baskets)]

min_support = 0.001                                  # 0.1% of baskets
min_readers = abs_support(min_support, n_baskets)    # the same threshold as a count of readers
print(f"a pair must be read together by at least {min_readers} readers")

# FP-Growth returns every frequent set of 1 or 2 books, with how many baskets contain it
itemsets = mine_inprocess(transactions, "fpgrowth", min_readers, zmax=2)
print(f"frequent sets of books found: {len(itemsets):,}")''',

r'''md:### A3. Turn the frequent pairs into rules

Every frequent pair {A, C} gives two rules, A → C and C → A. We keep rules with confidence of at least 5%, the same cut-off the pipeline uses.''',

r'''itemset_table = itemsets_to_frame(itemsets)
rules = generate_rules(itemset_table, n_baskets, n_books, max_ante=1)   # max_ante=1: one book on the left
rules = rules[rules.confidence >= 0.05]
print(f"rules: {len(rules):,}")

# Show the rules with titles instead of book numbers
readable = pd.DataFrame({
    "if you read": title[rules.ante1],
    "you may like": title[rules.cons],
    "readers of both": rules.n_rule,
    "confidence": rules.confidence,
    "lift": rules.lift,
})
readable.sort_values("confidence", ascending=False).head(8)''',

r'''md:**The strongest rules are sequels.** "Book 5 of a series → book 4" has confidence close to 1, because almost nobody reads book 5 without book 4. Correct, but obvious.

Not every strong rule is a sequel. Here is a pair from a very specific reading community: two Romanian classics often set as school reading.''',

r'''is_ion = rules.ante1 == np.flatnonzero(title == "Ion")[0]
is_moara = rules.cons == np.flatnonzero(title == "Moara cu Noroc")[0]
readable[is_ion & is_moara]''',

r'''md:A lift in the hundreds means that readers of *Ion* are hundreds of times more likely than average to have read *Moara cu Noroc*. Global popularity can never find a connection like this.

### A4. Recommend with the rules

For every book the reader doesn't have yet, find **the strongest rule pointing at it** from any book they have read. The 10 highest-scoring books are the recommendation. (Step 4 of Part B shows why the strongest rule beats adding up all rules.)''',

r'''# A book x book table: confidence[A, C] = confidence of the rule A -> C (0 if there is no rule)
confidence = sp.csr_matrix((rules.confidence, (rules.ante1, rules.cons)), shape=(n_books, n_books))


def recommend_with_rules(reader_books, k=10):
    """Top-k books, each scored by its strongest rule from any of the reader's books."""
    # Book numbers are in popularity order (0 = most popular). Rules exist almost only between popular
    # books, so the pipeline uses at most the reader's 200 most popular books; we do the same.
    books = np.sort(reader_books)[:200]
    scores = confidence[books].max(axis=0).toarray().ravel()   # strongest rule pointing at each book
    scores[reader_books] = 0                                   # never recommend a book they already have
    ranked = np.argsort(-scores, kind="stable")                # highest first; ties go to the more popular book
    return [book for book in ranked[:k] if scores[book] > 0]


def recommend_popular(reader_books, k=10):
    """Baseline: the k most-liked books the reader doesn't have (the same list for everyone)."""
    already = set(reader_books)
    return [book for book in range(n_books) if book not in already][:k]''',

r'''md:### A5. One validation reader, as an example''',

r'''holdout = load_holdout(config, "val", seed=0)   # validation readers' liked books; 20% are marked hidden

reader = holdout.user_id.unique()[7]
books = holdout[holdout.user_id == reader]
shown = books.item_idx[~books.hidden].to_numpy()    # what the model is allowed to see
hidden = books.item_idx[books.hidden].to_numpy()    # what we hope it finds

print(f"The reader liked {len(shown) + len(hidden)} books. The model sees {len(shown)}, and {len(hidden)} are hidden.")
print("Some of the books it sees:", ", ".join(title[shown[:5]]))

top10 = recommend_with_rules(shown)
pd.DataFrame({"recommended": title[top10], "was it a hidden liked book?": ["yes" if b in hidden else "" for b in top10]})''',

r'''md:### A6. Score on every validation reader

Recall@10 = (hidden liked books that appear in the top 10) ÷ (number of hidden books, at most 10).''',

r'''def recall_at_10(recommend):
    """Average Recall@10 of a recommend function over all validation readers."""
    recalls = []
    for reader, books in holdout.groupby("user_id"):
        shown = books.item_idx[~books.hidden].to_numpy()
        hidden = books.item_idx[books.hidden].to_numpy()
        hits = np.isin(recommend(shown), hidden).sum()
        recalls.append(hits / min(10, len(hidden)))
    return np.mean(recalls), len(recalls)


rules_recall, n_readers = recall_at_10(recommend_with_rules)
popular_recall, _ = recall_at_10(recommend_popular)

print(f"validation readers:        {n_readers:,}")
print(f"popularity   Recall@10 = {popular_recall:.3f}")
print(f"best rules   Recall@10 = {rules_recall:.3f}   ({rules_recall / popular_recall:.1f}x popularity)")''',

r'''md:This matches the 0.310 reported by the full pipeline (`python -m gmba --profile sample x5`). Part B shows how each setting above was chosen.

---
## Part B. Every step, in the order it was tried

All tables come from the saved experiment results. One setting was changed at a time and kept only if validation Recall@10 improved.

### Step 1. Baselines: what do the rules have to beat?

| Baseline | What it does |
|---|---|
| Random | 10 random unread books |
| Popularity | The 10 most-liked books, the same list for everyone |
| Co-occurrence | Adds up "readers of A also read C" over all of a reader's books, with no minimum support |
| Rules, version 1 | The textbook setup: 1-book rules, ranked by confidence, minimum support 0.5% |

"Train" readers are training readers with 20% of their books hidden. A large train/validation gap means overfitting.''',

r'''x0 = load_result("x0_baselines.csv")
x0 = x0[x0.lists == "pure"]          # "pure" = only the model's own recommendations, no popularity fill-in

names = {"R0_random": "Random", "R1_popularity": "Popularity", "R2_cooccur": "Co-occurrence",
         "V1_rules_conf_a1": "Rules, version 1"}

# Average over the 3 random splits (seeds 0, 1, 2), separately for train and validation readers
step1 = x0.pivot_table(index="model", columns="split", values="recall@10", aggfunc="mean")
step1["validation spread across splits (±)"] = x0[x0.split == "val"].groupby("model")["recall@10"].std()
step1 = step1.rename(index=names, columns={"trainsample": "train Recall@10", "val": "validation Recall@10"})
step1.loc[list(names.values())]''',

r'''md:**What it showed:**
- **Random is about zero.** With 38,744 possible books, guessing is hopeless, so anything above zero is real signal.
- **Popularity is about 200× random**, but everyone gets the same books.
- **Even the simplest rules beat popularity by 2.8×.** The spread across splits (±0.007) is tiny next to that gap.
- **Co-occurrence overfit**: 0.187 on training readers but 0.147 on new ones. The rules barely dropped (0.260 → 0.246), so the **minimum support acts as regularisation**: it stops the model from memorising rare coincidences.

### Step 2. Mining algorithm: Apriori vs FP-Growth vs Eclat

All three are exact algorithms for finding frequent sets, so they must return the same sets; only speed and memory can differ. Each was run in a fresh process on the training baskets (sets of up to 3 books, no cap).''',

r'''x1 = load_result("x1_feasibility.csv")
x1 = x1[(x1.frac == 1.0) & (x1.zmax == 3) & (~x1.cap)].drop_duplicates(["algo", "s_rel"])

step2 = x1.pivot_table(index="s_rel", columns="algo", values="seconds")
step2["frequent sets"] = x1.groupby("s_rel")["n_itemsets"].first()
step2.index = [f"{s:.2%}" for s in step2.index]
step2.index.name = "min support"
print("Same frequent sets from all three algorithms in every run:", load_result("x1_feasibility.csv").identical_to_fpgrowth.all())
step2.iloc[::-1]       # lowest support (hardest) at the bottom''',

r'''md:**Decision:** the choice doesn't affect accuracy, because the rules are identical in all 72 runs. At our scale Eclat was fastest and FP-Growth slowest, the opposite of the textbook claim, because our baskets are small and the slow part is the sheer number of frequent sets (7.2 million at 0.1%).

### Step 3. Minimum support: how rare can a pattern be?

**Why try lower support:** it lets rarer books into the rules, so more readers get recommendations and more of the catalog can be recommended.''',

r'''x2 = load_result("x2_support.csv")
x2 = x2[x2.lists == "pure"]
no_cap = x2[~x2.cap]

step3 = no_cap.pivot_table(index="s_rel", columns="split", values="recall@10")
step3["gap (train - validation)"] = step3.trainsample - step3.val
step3["rules"] = no_cap.groupby("s_rel")["n_rules"].first()
step3["catalog covered"] = no_cap[no_cap.split == "val"].groupby("s_rel")["coverage"].first()
step3 = step3.rename(columns={"trainsample": "train Recall@10", "val": "validation Recall@10"})
step3.index = [f"{s:.2%}" for s in step3.index]
step3.index.name = "min support"
step3.iloc[::-1]''',

r'''fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(step3.index[::-1], step3["train Recall@10"].iloc[::-1], marker="o", color=GREY, label="training readers")
ax.plot(step3.index[::-1], step3["validation Recall@10"].iloc[::-1], marker="o", color=BLUE, label="validation readers")
ax.set(title="Lower support helps, until it starts to overfit", xlabel="minimum support", ylabel="Recall@10")
ax.legend()
plt.show()''',

r'''md:**What it showed:** validation recall rises until 0.25% and then stops, while training recall keeps climbing. Below 0.25%, a pattern can rest on only about 15 readers, so it describes *those* readers rather than readers in general. That is overfitting.

### Step 4. Cap huge baskets at the 99th percentile

**Why try it (from the EDA):** a reader with *n* books creates n(n−1)/2 pairs, so the top 1% of readers create 52% of all pairs.''',

r'''at_lowest_support = x2[(x2.s_rel == 0.001)]
step4 = at_lowest_support.pivot_table(index="cap", columns="split", values="recall@10")
step4["rules"] = at_lowest_support.groupby("cap")["n_rules"].first()
step4.index = ["no cap", "P99 cap"]
step4.rename(columns={"trainsample": "train Recall@10", "val": "validation Recall@10"})''',

r'''md:**Result:** with the cap, validation recall rises (0.278 → 0.286) while training recall falls, so the gap shrinks. The cap works as regularisation exactly where overfitting started. **Kept**, together with 0.1% support.

### Step 5. How to rank the books a reader's rules point to

Three questions were tested together:
- **Confidence or lift?** Lift favours surprising, less popular books. The setting β moves smoothly between the two: β = 0 is confidence, β = 1 is lift.
- **Strongest rule or the sum of all rules** pointing at a book?
- **1-book rules (A → C) or 2-book rules ({A, B} → C)?**''',

r'''x3 = load_result("x3_ranking.csv")
x3 = x3[x3.lists == "pure"]

# Confidence ranking (beta = 0): strongest rule vs sum, 1-book vs 2-book rules
confidence_only = x3[x3.beta == 0][["agg", "max_ante", "recall@10", "coverage"]]
confidence_only = confidence_only.rename(columns={"agg": "combine rules by", "max_ante": "books on the left",
                                                  "coverage": "catalog covered"})
confidence_only.sort_values("recall@10", ascending=False)''',

r'''# The confidence -> lift dial (strongest 1-book rule)
dial = x3[(x3["agg"] == "max") & (x3["max_ante"] == 1)][["beta", "recall@10", "coverage", "rec_pop_percentile"]]
dial.rename(columns={"beta": "beta (0 = confidence, 1 = lift)", "coverage": "catalog covered",
                     "rec_pop_percentile": "popularity of recommended books (percentile)"})''',

r'''md:**What it showed:**
- **Strongest rule (0.300) beats adding them up (0.150).** A popular book is the target of many weak rules, so adding them up drifts back toward bestsellers.
- **1-book rules (0.300) beat 2-book rules (0.286).** Few readers share any particular *pair* of books, so confidence built on so few readers is unreliable.
- **Lift doubles catalog coverage (8% → 15.5%) but cuts recall to 0.121.** Lift favours rare books, whose patterns are noisy. **Kept confidence.**

### Step 6. What goes in a basket

The baskets so far held only **liked** books (4–5★). Four versions were compared, all with 0.1% support, the cap, and the strongest 1-book rule.''',

r'''x4 = load_result("x4_baskets.csv")
x4 = x4[x4.lists == "pure"]
basket_names = {"read": "every book read", "pos": "liked (4-5 stars)", "five": "5 stars only",
                "rel": "liked AND above the reader's own average"}
step6 = x4.set_index("variant")[["recall@10", "mean_basket", "n_rules", "coverage"]].rename(index=basket_names)
step6.columns = ["validation Recall@10", "average basket size", "rules", "catalog covered"]
step6.sort_values("validation Recall@10", ascending=False)''',

r'''md:**Result:** every book read wins (0.310). More evidence about *who reads what* beats a smaller, "purer" basket. Even a 2★ book shows which reading community someone belongs to. Adjusting for each reader's own average (0.291) threw away useful books. **Kept every book read.**

### Step 7. Blend the rules with co-occurrence and popularity''',

r'''x5 = load_result("x5_series_diversity_hybrid.csv")
x5 = x5[(x5.lists == "pure") & (x5.seed == 0)]

blends = x5[x5.block == "hybrid"][["w_cooccur", "w_pop", "recall@10"]]
blends.columns = ["weight on co-occurrence", "weight on popularity", "validation Recall@10"]
blends.sort_values("validation Recall@10", ascending=False)''',

r'''md:**Result:** every non-zero weight made it worse. The rules already give recommendations to 99.7% of readers, so blending only adds weaker signals. **Dropped.**

### Step 8. Sequels and genre variety (product choices)

- **Series filter:** remove any book from a series the reader is already reading.
- **Genre variety:** each extra book from the same genre is down-weighted (λ = 0.7 or 0.5), so the list spreads across genres.''',

r'''options = x5[x5.block.isin(["series", "mmr"])].set_index("model")
options = options[["recall@10", "series_obvious", "genres_per_list", "coverage"]]
options.columns = ["validation Recall@10", "share of list that is sequels", "genres per list", "catalog covered"]
options.loc[["AR_best", "AR_best+series", "AR_best+mmr0.7", "AR_best+mmr0.5", "R1_popularity", "R1_popularity+series"]]''',

r'''md:**What it showed:**
- **About half of the best rules' list is sequels** (51%). Removing them cuts recall by 65% (0.310 → 0.108). Even then the rules still beat popularity with the same filter (0.108 vs 0.041).
- **Genre variety** raised genres per list from 3.2 to 5.8, at a 15% recall cost.
- **Decision:** both kept as **optional settings**, not defaults. Whether to show sequels is a product choice, not something these scores can settle.

### Step 9. Is it a fluke? The same model on all 3 splits''',

r'''all_x5 = load_result("x5_series_diversity_hybrid.csv")
best = all_x5[(all_x5.model == "AR_best") & (all_x5.lists == "pure")]
# seed 0 was run in the "series" block, seeds 1 and 2 in the "robustness" block
splits = best[best.block.isin(["series", "robustness"])].set_index("seed")[["recall@10"]]
print(f"mean {splits['recall@10'].mean():.3f}  ±  {splits['recall@10'].std():.3f}")
splits''',

r'''md:The three splits agree within ±0.009, far smaller than any improvement above.

## Summary: from version 1 to the best rules''',

r'''summary = pd.Series({
    "Popularity": step1.loc["Popularity", "validation Recall@10"],
    "Rules, version 1": step1.loc["Rules, version 1", "validation Recall@10"],
    "+ support 0.1% and basket cap": step4.loc["P99 cap", "val"],
    "+ strongest 1-book rule": confidence_only["recall@10"].max(),
    "+ every book read in the basket": step6["validation Recall@10"].max(),
})
bar_chart(summary.index, summary.values, "Model B v1: Recall@10 on validation readers as each change was kept",
          "Recall@10", colors=[GREY] + [BLUE] * 4)''',

r'''md:| Setting | Final choice | Why |
|---|---|---|
| Basket | every book read | more evidence about who reads what |
| Minimum support | 0.1% | rarer books reach the rules |
| Basket cap | 99th percentile (733 books) | stops heavy readers from writing the rules; cuts overfitting |
| Rule size | 1 book → 1 book | pairs of books are too rare to give reliable confidence |
| Ranking | strongest rule, by confidence | adding rules up or using lift drifts to bestsellers or to noisy rare books |
| Sequel filter, genre variety | optional | product choices |

**Best rules: Recall@10 0.310 on validation (0.302 ± 0.009 over 3 splits), about 3.5× popularity.** On the sealed test set it scored 0.315 (notebook 8).

**Honest catch:** about half of the gain is sequels, and the rules favour well-known books. Notebook 7 tries models that combine a reader's whole history instead of one book at a time.''',
]
