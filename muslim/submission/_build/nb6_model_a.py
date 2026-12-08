CELLS = [
r'''md:# 6. Model A: how many stars would this reader give this book?

**The question:** a reader is looking at one specific book. How many stars would they give it, and what's the chance they'll like it (4★ or more)?

**Input:** the reader's history with their star ratings. **Output:** predicted stars (1–5), the chance they'll like it, and the most similar book they rated, which serves as the reason.

**How it's tested:** for each validation reader with at least 5 rated books, 20% of their **rated** books (good *and* bad) are hidden, and the model predicts the stars of those hidden books.

**Scores used** (explained in notebook 4):
- **RMSE (root mean squared error):** the typical size of the error in stars, with big misses counted extra. Lower is better.
- **MAE (mean absolute error):** the plain average miss in stars.
- **AUC:** pick one book the reader liked and one they didn't. How often does the model score the liked one higher? 0.5 is a coin flip, 1.0 is perfect.

**Reader groups** (so that no number is optimistic):

| Group | Readers | Used for |
|---|---|---|
| fit | 11,769 | train the base models (kNN, matrix factorisation, …) |
| stack | 3,000 | train the model that combines them; the base models never saw these readers |
| val-tune | ≈ 2,200 | choose every setting |
| val-report | ≈ 2,100 | every number reported below; nothing was chosen by looking at them |''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *

import json
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from gmba.w34.rating import FEATURES, FEATURE_GROUPS

W34 = DATA / "w34" / "s0"     # Weeks 3-4 data for seed 0''',

r'''md:## 1. The task in numbers''',

r'''task = json.loads((RESULTS / "w34_data_s0.json").read_text())
print("readers per group:", task["groups"])
print(f"hidden ratings to predict: {task['rating_holdout_hidden']:,} from {task['rating_holdout_users']:,} stack + validation readers")
pd.Series(task["hidden_rating_dist"], name="share of hidden ratings").rename(lambda s: f"{s} stars")''',

r'''md:**What this shows:** 72% of hidden ratings are 4 or 5 stars and only 7% are 1–2 stars. People rarely finish and rate books they hate, so the model sees few real dislikes. That's also why **plain accuracy is useless here**: always saying "you'll like it" would be right 71% of the time.

## 2. Step 1: simple baselines''',

r'''models = load_result("w3_models.csv").set_index("model")

baselines = models.loc[["A0_global_mean", "A1_book_mean", "A1b_goodreads_avg", "A2_baseline"], ["rmse", "mae", "auc_like"]]
baselines.index = ["predict the overall average (3.99 stars)", "predict the book's average in our sample",
                   "predict the book's Goodreads-wide average", "bias model: average + reader bias + book bias"]
baselines.columns = ["RMSE", "MAE", "AUC"]
baselines''',

r'''md:**What it showed:**
- **The book's average barely helps** (0.986 → 0.955). Most books average between 3.8 and 4.2 stars, so "the average" says almost nothing. Whether you like a book depends far more on *you* than on the book.
- **The bias model was the biggest single improvement** (0.955 → 0.849). Predicted stars = overall average + *reader bias* ("this person rates 0.4 higher than average") + *book bias* ("this book gets 0.2 more than average"). Both biases are pulled toward zero (regularisation) so a reader with 3 ratings can't get an extreme bias. This uses the EDA finding that readers use the star scale differently.

## 3. Step 2: single models, and how each was tuned

| Model | What it does |
|---|---|
| **Matrix factorisation** | Learns a small set of hidden "taste" numbers for each reader and each book; the rating is how well they match |
| **Content kNN** | Finds the books you rated whose shelf tags ("dystopian", "book-club", …) are most similar to the target, and averages your ratings on them |
| **Item kNN** | Finds the *k* books you rated that other readers rate most similarly to the target (k-nearest neighbours), and averages your ratings on them |

Every setting was chosen on **val-tune** readers.''',

r'''tuning = load_result("w3_tuning_components.csv")

# Item kNN: number of neighbours k x shrinkage (shrinkage down-weights similarities based on few shared readers)
knn = tuning[tuning.component == "A3_knn"].pivot_table(index="k", columns="shrink", values="rmse")
knn.columns = [f"shrink {int(c)}" for c in knn.columns]
knn.index = [f"k = {int(k)}" for k in knn.index]
print("Item kNN, RMSE on val-tune:")
knn''',

r'''# Matrix factorisation: number of hidden taste numbers (f) x regularisation strength (lambda)
mf = tuning[tuning.component == "A4_mf"].pivot_table(index="f", columns="lam", values="rmse")
mf.columns = [f"lambda {c}" for c in mf.columns]
mf.index = [f"{int(f)} taste numbers" for f in mf.index]
print("Matrix factorisation, RMSE on val-tune:")
mf''',

r'''# Content kNN: shelf tags vs publisher descriptions, and the number of neighbours
content = tuning[tuning.component == "A5_content"].pivot_table(index="k", columns="text", values="rmse")
content.index = [f"k = {int(k)}" for k in content.index]
print("Content kNN, RMSE on val-tune:")
content''',

r'''md:**What the tuning showed:**
- **Item kNN:** 5 neighbours is noisy (0.84) and very many dilute the signal. **k = 40 with shrinkage 50** was best.
- **Matrix factorisation:** too little regularisation (λ = 0.03) overfits at every size; too much shrinks everything back to the bias model. **64 numbers, λ = 0.1.**
- **Content:** **shelf tags beat publisher descriptions** (0.824 vs 0.843). What readers call a book predicts taste better than what the publisher says about it.

Results on **val-report** readers:''',

r'''single = models.loc[["A2_baseline", "A4_mf", "A5_content_knn", "A3_item_knn"], ["rmse", "mae", "auc_like"]]
single.index = ["bias model (from step 1)", "matrix factorisation", "content kNN (shelf tags)", "item kNN (k = 40)"]
single.columns = ["RMSE", "MAE", "AUC"]
single''',

r'''md:**Why item kNN beat matrix factorisation:** to place a *new* reader in matrix factorisation's taste space, it has to estimate their hidden numbers from about 80 ratings, which is noisy. kNN uses the reader's own ratings on the most similar books directly. (Section 7 shows matrix factorisation wins for readers with fewer than 10 ratings.)

## 4. Step 3: combine the models (stacking), live

**Stacking** means training a second model that takes the other models' predictions as inputs and learns how to combine them.

For every (reader, hidden book) pair we built **48 features**. None of them uses the hidden rating itself.''',

r'''groups = {
    "book": "averages, Goodreads-wide stats, popularity, pages, year, genre shares",
    "user": "how many books the reader rated, their average, their bias",
    "cf": "the predictions of the bias model, item kNN and matrix factorisation, and how much evidence kNN had",
    "content": "the content-kNN prediction and tag similarity to books the reader liked or disliked",
    "personal": "how this reader rated other books by the same author, in the same series, in the same genre",
    "basket": "Model B's co-occurrence confidence: readers who liked your books also liked this one",
}
pd.DataFrame({"what it is": groups, "number of features": {g: len(FEATURE_GROUPS[g]) for g in groups},
              "feature names": {g: ", ".join(FEATURE_GROUPS[g]) for g in groups}})''',

r'''# Feature tables saved by the pipeline: one row per (reader, hidden book), plus the true rating
stack = pd.read_parquet(W34 / "w3_frame_stack.parquet")             # training rows for the combiner
report = pd.read_parquet(W34 / "w3_frame_val_report.parquet")       # val-report rows, for the score
print(f"training rows (stack readers):  {len(stack):,}")
print(f"scoring rows (val-report readers): {len(report):,}")
report[["user_id", "item_idx", "rating", "base_pred", "knn_pred", "mf_pred", "cnt_pred", "auth_n", "auth_resid"]].head()''',

r'''def rmse(true_stars, predicted_stars):
    """Root mean squared error, with predictions kept inside 1-5 stars."""
    predicted_stars = np.clip(predicted_stars, 1, 5)
    return np.sqrt(np.mean((true_stars - predicted_stars) ** 2))


# First try: no learning at all, just the plain average of the three single models
plain_average = report[["knn_pred", "mf_pred", "cnt_pred"]].mean(axis=1)
print(f"plain average of the 3 models: RMSE {rmse(report.rating, plain_average):.3f}")''',

r'''# Gradient boosting: decision trees built one at a time, each one fixing the previous trees' mistakes.
# The settings below were chosen on val-tune readers (docs/results/sample/w3_selected.json).
model_a = HistGradientBoostingRegressor(
    learning_rate=0.03,          # small steps: each tree corrects only a little
    max_leaf_nodes=31,           # how detailed each tree can be
    l2_regularization=1.0,       # penalty that keeps the trees from fitting noise
    min_samples_leaf=40,         # each rule in a tree must cover at least 40 rows
    max_iter=2000,               # an upper limit; early stopping decides the real number of trees
    early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
    random_state=0,
)
model_a.fit(stack[FEATURES], stack.rating)          # learns ONLY from stack readers

predicted = model_a.predict(report[FEATURES])
print(f"trees used: {model_a.n_iter_}")
print(f"gradient boosting on val-report readers: RMSE {rmse(report.rating, predicted):.3f}   "
      f"MAE {np.mean(np.abs(report.rating - np.clip(predicted, 1, 5))):.3f}")''',

r'''md:This reproduces the reported RMSE of **0.763**. The other combiners that were tried (from the saved run):''',

r'''combiners = models.loc[["A6_average", "A7_ridge", "A8_forest", "A9_gbm", "A9r_gbm_resid"], ["rmse", "rmse_train"]]
combiners.index = ["plain average of the 3 models (no learning)", "ridge regression (linear, penalised)",
                   "random forest (many trees, averaged)", "gradient boosting (kept)",
                   "gradient boosting predicting rating minus the bias model"]
combiners.columns = ["RMSE val-report", "RMSE on its own training rows"]
combiners''',

r'''md:**What it showed:**
- **Averaging can't know when to trust which model.** Gradient boosting learns rules like "trust kNN when it found many neighbours; trust matrix factorisation when the reader has few ratings".
- **Ridge regression got about 85% of the gain**, so most of it comes from the *features*, not from a complicated model.
- **The random forest overfit most:** 0.665 on its own training rows but 0.766 on new readers. Dropped.
- **Predicting "rating minus the bias model"** made no difference (0.765), because trees can learn the baseline themselves. Dropped.

## 5. Step 4: a separate "chance you'll like it" model, live

Users see a percentage, so it should come from a model trained for exactly that, not be derived from the stars. Same gradient boosting, but trained on "rated 4★ or more: yes or no".''',

r'''like_model = HistGradientBoostingClassifier(
    learning_rate=0.03, max_leaf_nodes=31, l2_regularization=1.0, min_samples_leaf=40,
    max_iter=2000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=0,
)
like_model.fit(stack[FEATURES], stack.rating >= 4)

chance_of_liking = like_model.predict_proba(report[FEATURES])[:, 1]
liked = report.rating >= 4
print(f"AUC of the chance-you'll-like-it model: {roc_auc_score(liked, chance_of_liking):.3f}")
print(f"AUC of the predicted stars:              {roc_auc_score(liked, predicted):.3f}")''',

r'''md:**Calibration:** when the model says "80% chance", is it right about 80% of the time? We group the predictions into 10 bins and compare the average prediction with what actually happened.''',

r'''bins = pd.cut(chance_of_liking, bins=np.linspace(0, 1, 11))
calibration = pd.DataFrame({"predicted": chance_of_liking, "actually liked": liked}).groupby(bins, observed=True).mean()

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", label="perfect calibration")
ax.plot(calibration.predicted, calibration["actually liked"], marker="o", color=BLUE, label="Model A")
ax.set(title="When Model A says X%, it's right about X% of the time", xlabel="predicted chance of liking",
       ylabel="share actually liked")
ax.legend()
plt.show()''',

r'''md:Every bin sits within about 3 points of the diagonal: books given an 85% chance were liked 84% of the time.

## 6. What does the final model rely on?

**Feature importance:** shuffle one feature at a time on val-report readers and measure how much worse the RMSE gets. **Ablation:** retrain without a whole group of features.''',

r'''importance = load_result("w3_importance.csv").head(10)
bar_chart(importance.feature + "  (" + importance.group + ")", importance.rmse_increase,
          "Top 10 features: how much worse RMSE gets when each is shuffled", "RMSE increase (stars)", number_format="{:.4f}")''',

r'''ablation = load_result("w3_ablation.csv")[["variant", "n_features", "rmse", "delta_vs_full"]]
ablation.columns = ["retrained without / with only", "features", "RMSE", "worse than the full model by"]
ablation''',

r'''md:**What it showed:** the item-kNN prediction matters most, then content, then the reader's history with the same **author**, Model B's **basket** signal and the same-**series** history. With book and reader information only (no collaborative signal) the model falls back to 0.848, the plain bias model: **book information alone can't personalise.**

## 7. Who does it work for?''',

r'''slices = load_result("w3_slices.csv")
by_history = slices[slices.slice == "hist_bucket"].pivot_table(index="value", columns="model", values="rmse")
by_history = by_history.loc[["<10", "10-49", "50-199", "200+"], ["A2_baseline", "A4_mf", "A3_item_knn", "A9_gbm"]]
by_history.columns = ["bias model", "matrix factorisation", "item kNN", "final (gradient boosting)"]
by_history.index.name = "books the reader rated"
by_history''',

r'''md:**What it showed:** with fewer than 10 rated books, item kNN is poor (0.891) because there are almost no neighbours to average, and matrix factorisation is best (0.774). With 200+ books, kNN shines. The final model is close to the best in every group because it learned *when* to trust which model.

## 8. The want-to-read test (professor's suggestion)

For each reader, up to 10 books on their **want-to-read** shelf were compared with 10 books of the **same popularity** that they never touched. Does the model score the want-to-read books higher? (AUC: 0.5 = no better than chance.) Matching on popularity matters, because want-to-read books are mostly popular and any popularity-aware model would "win" for the wrong reason.''',

r'''tbr = load_result("w3_tbr.csv").set_index("model")[["auc_vs_matched", "auc_vs_random"]]
tbr.columns = ["AUC vs same-popularity books", "AUC vs random books"]
tbr''',

r'''md:**What it showed:** the rating models are barely better than a coin flip (0.47–0.59), while Model B's co-occurrence signal scores 0.72. **Want-to-read measures interest, not expected enjoyment.** People shelve what their reading community is reading, and rating models are built to remove exactly that signal so they can isolate how much *you* would like a book. This is the strongest reason for having two separate models.

## 9. Is it a fluke? The same models on 3 splits''',

r'''robust = load_result("w3_robustness.csv")
seeds = robust.pivot_table(index="model", columns="seed", values="rmse")
seeds.insert(0, 0, models.rmse)            # seed 0 = the results above
seeds = seeds.loc[["A1_book_mean", "A2_baseline", "A4_mf", "A5_content_knn", "A3_item_knn", "A9_gbm"]]
seeds.columns = [f"RMSE seed {s}" for s in seeds.columns]
seeds''',

r'''md:The final model scored 0.763, 0.769 and 0.767, and the order of the models is the same on every split.

## 10. Example: one validation reader''',

r'''from IPython.display import Markdown
Markdown((RESULTS / "w3_demo.md").read_text())''',

r'''md:## Summary

| | Book's average | **Final Model A** |
|---|---|---|
| RMSE (stars) | 0.955 | **0.763** |
| AUC (liked vs not) | 0.633 | **0.833** (chance-you'll-like-it model) |
| "You'll like it" is right | 72% | **82%** (always guessing "yes": 71%) |
| Dislikes caught | 6% | **52%** |

On the sealed test set: RMSE **0.772**, AUC **0.825** (notebook 8).

**Steps kept:** bias model → single models (item kNN best) → gradient boosting on 48 features → a separate chance-you'll-like-it model. **Dropped:** plain averaging, random forest, predicting the residual.

**Limitation:** only 7% of hidden ratings are 1–2★, so the model sees few real dislikes.''',
]
