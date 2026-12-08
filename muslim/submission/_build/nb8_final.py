CELLS = [
r'''md:# 8. Final results on the sealed test set

In Week 1, **before any analysis**, 20% of readers were set aside as the **test set**. Their hold-out was written to a separate `sealed/` folder that only the `final` commands are allowed to read. No model was trained on these readers, and no setting was chosen by looking at them.

The test set was opened **once**, at the end, on the finalists only:

| Command | What it tests |
|---|---|
| `python -m gmba --profile sample final` | Model B version 1 (association rules) and the Weeks 1–2 baselines |
| `python -m gmba --profile sample w34final` | Model A and the Weeks 3–4 Model B finalists, using the saved final models |

Both commands write a lock file and refuse to run a second time.

**This notebook only reads the saved results.** It never touches the test data, so it's safe to re-run.''',

r'''# Shared helpers: finds the project folder, loads saved results, draws charts (see helpers.py)
from helpers import *
import json''',

r'''md:## 1. Proof the test set was opened once

Each lock file records when the run started and finished, and the git commit of the exact code that ran.''',

r'''for lock_file in ["FINAL_TEST_W34_LOCK.json", "FINAL_TEST_LOCK.json"]:
    lock = json.loads((RESULTS / lock_file).read_text())
    print(f"{lock_file}: started {lock['started']}, finished {lock['finished']}, code version {lock['git_sha'][:7]}")''',

r'''md:## 2. Before opening it: a dry run on validation readers

Test readers were never part of the Weeks 3–4 data, so `w34final` builds their inputs from scratch. To check that code **without looking at any test reader**, the same code was first run on val-report readers (`w34final_check`). It had to:

1. rebuild their reading histories and want-to-read shelves **row for row** identical to the stored data, and
2. reproduce the validation numbers already reported (notebooks 6 and 7).''',

r'''check_a = load_result("final_w34_check_model_a.csv").set_index("model")
check_b = load_result("final_w34_check_model_b.csv").set_index("model")

pd.DataFrame({
    "reported in notebooks 6 and 7": [0.763, 0.444, 0.391],
    "dry run with the test code": [check_a.loc["A9 stacked GBM (final, stars)", "rmse"],
                                   check_b.loc["B8_ltr_+modelA (final)", "recall@10"],
                                   check_b.loc["B3_ease", "recall@10"]],
}, index=["Model A RMSE", "Model B learning to rank, Recall@10", "Model B EASE, Recall@10"])''',

r'''md:They match, so the test code computes exactly what the validation code computed. Only after this check was `w34final` run.

## 3. Model A: star rating

For each test reader with at least 5 rated books, 20% of their rated books were hidden, and the saved Model A predicted their stars.''',

r'''test_a = load_result("final_w34_model_a.csv").set_index("model")
names_a = {"A0 global mean": "predict the overall average", "A2 bias baseline": "bias model",
           "A4 matrix factorisation": "matrix factorisation", "A5 content kNN": "content kNN",
           "A3 item-kNN": "item kNN", "A9 stacked GBM (final, stars)": "final model (gradient boosting)",
           "A10 GBM classifier P(like)": "final chance-you'll-like-it model"}

model_a = pd.DataFrame({
    "RMSE validation": check_a.rmse, "RMSE test": test_a.rmse, "MAE test": test_a.mae,
    "AUC validation": check_a.auc_like, "AUC test": test_a.auc_like,
}).loc[list(names_a)].rename(index=names_a)
# The chance-you'll-like-it model predicts a probability, not stars, so it has no RMSE of its own
model_a.loc["final chance-you'll-like-it model", ["RMSE validation", "RMSE test", "MAE test"]] = np.nan
print(f"test readers: {int(test_a.readers.iloc[0]):,}   hidden ratings: {int(test_a.hidden_ratings.iloc[0]):,}")
model_a''',

r'''stars_models = model_a.drop(index="final chance-you'll-like-it model")
two_bar_chart(stars_models.index, stars_models["RMSE validation"], stars_models["RMSE test"],
              "validation readers", "test readers (sealed)", "Model A: error in stars (lower is better)",
              "RMSE (stars)", ylim=(0.6, 1.0))''',

r'''md:**What it shows:**
- The final model is off by **0.77 stars** (RMSE) on readers it has never seen, against 0.76 on validation. A drop of about 0.01 stars is the normal, small cost of moving to fresh readers.
- **The order of the models is the same as on validation**, so every step that helped on validation also helps on test.
- **Chance-you'll-like-it AUC 0.825** (0.833 on validation): given one liked and one not-liked book, it ranks the liked one higher about 83% of the time.

## 4. Model B: top 10 (full reading history as input)

For each test reader with at least 5 liked books, 20% of their liked books were hidden. The 95% interval comes from resampling readers 200 times (the sample profile's setting in configs/sample.yaml).''',

r'''test_b = load_result("final_w34_model_b.csv").set_index("model")
names_b = {"R1_popularity": "popularity", "B2_rp3beta": "RP3beta", "B5_ials": "iALS", "AR_best_rules": "rules (refit)",
           "B1_itemknn": "item kNN", "B3_ease": "EASE", "B7_fusion": "rank fusion",
           "B8_ltr_+modelA (final)": "learning to rank + Model A (final)"}

model_b = pd.DataFrame({
    "Recall@10 validation": check_b["recall@10"], "Recall@10 test": test_b["recall@10"],
    "95% interval low": test_b.recall_ci_lo, "95% interval high": test_b.recall_ci_hi,
    "Hit@10 test": test_b["hit@10"], "want-to-read hit@10 test": test_b.tbr_hit10, "coverage test": test_b.coverage,
}).loc[list(names_b)].rename(index=names_b)
print(f"test readers: {int(test_b.n_users.iloc[0]):,}")
model_b''',

r'''two_bar_chart(model_b.index, model_b["Recall@10 validation"], model_b["Recall@10 test"],
              "validation readers", "test readers (sealed)", "Model B: Recall@10 (higher is better)", "Recall@10")''',

r'''md:**What it shows:**
- **The final model finds 44.4% of a reader's hidden liked books in its top 10 on test**, exactly as on validation. Its interval (0.434–0.455) doesn't overlap EASE's (0.383–0.401), so the gain from Model A's features holds on new readers.
- It's **4.3× popularity**, and 84% of test readers get at least one hidden liked book in their top 10.
- Every model lands within its interval of its validation score: **choosing settings on val-tune readers did not overfit.**
- iALS and EASE hit the want-to-read shelf slightly more often (0.56) than learning to rank (0.52). The final model is best at finding books readers *liked*, not at predicting what they *plan* to read.

*"Rules (refit)" here is the rules model refitted on the fit readers only, with the full history as input, which is why it differs from section 5.*

## 5. Model B version 1: association rules (input: liked books only, as in notebook 5)''',

r'''test_rules = load_result("final_test.csv")
test_rules = test_rules[test_rules.lists == "pure"].set_index("model")

# Validation numbers for the same models on seed 0 (from notebook 5's experiments)
x5 = load_result("x5_series_diversity_hybrid.csv")
x5 = x5[(x5.seed == 0) & (x5.lists == "pure") & (x5.block == "series")].set_index("model")

names_r = {"R1_popularity": "popularity", "R2_cooccur": "co-occurrence",
           "AR_best+series": "best rules, sequels removed", "AR_best": "best rules"}
rules = pd.DataFrame({
    "Recall@10 validation": x5["recall@10"], "Recall@10 test": test_rules["recall@10"],
    "95% interval low": test_rules.recall_ci_lo, "95% interval high": test_rules.recall_ci_hi,
    "Hit@10 test": test_rules["hit@10"],
}).loc[list(names_r)].rename(index=names_r)
print(f"best rules vs popularity on test: {rules.loc['best rules', 'Recall@10 test'] / rules.loc['popularity', 'Recall@10 test']:.1f}x")
rules''',

r'''two_bar_chart(rules.index, rules["Recall@10 validation"], rules["Recall@10 test"],
              "validation readers", "test readers (sealed)", "Model B v1: rules vs popularity", "Recall@10")''',

r'''md:**Is the gain over popularity real?** A paired bootstrap: for every test reader, the model's recall minus popularity's recall on the *same* reader, resampled 200 times.''',

r'''paired = load_result("final_vs_popularity.csv")
paired = paired[(paired.lists == "pure") & (paired.metric == "recall") & paired.model.isin(["R2_cooccur", "AR_best", "AR_best+series"])]
paired = paired.set_index("model")[["diff", "ci_lo", "ci_hi"]].rename(index=names_r)
paired.columns = ["Recall@10 minus popularity", "95% interval low", "95% interval high"]
paired''',

r'''md:- The best rules find **31.5% of hidden liked books on test** (31.0% on validation), **3.3× popularity**, with a gain of +0.219 whose interval is far from zero.
- With sequels removed they still beat popularity (+0.014, interval 0.008–0.020), but most of the margin disappears. A large part of what the rules find is the next book in a series.

## 6. Summary

| | Validation | **Sealed test** |
|---|---|---|
| Model A: RMSE of the final model | 0.763 | **0.772** |
| Model A: chance-you'll-like-it AUC | 0.833 | **0.825** |
| Model B final (learning to rank + Model A): Recall@10 | 0.444 | **0.444** |
| Model B: EASE alone, Recall@10 | 0.391 | **0.392** |
| Model B: popularity, Recall@10 | 0.096 | 0.103 |
| Model B v1, best rules (liked-books input): Recall@10 | 0.310 | **0.315** (3.3× popularity) |

**Takeaways**
1. Test results match validation for every model, so **the models generalise to new readers** and the reported numbers aren't inflated by tuning.
2. The order of the models is the same on test as on validation, so each improvement we kept is real.
3. **Limits:** this is the 3% sample (26,316 readers) and one test split. The full-data run wasn't done because of disk space.''',
]
