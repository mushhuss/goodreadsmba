"""Generate notebooks/14_final_test_results.ipynb (run from the repo root):

    python notebooks/_build_final_test_notebook.py

The notebook only READS the saved results of the one-time test run (docs/results/sample/final_*.csv and the
lock files). It never opens the sealed test data, so it can be re-run any number of times.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = '''import sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from gmba import viz
import matplotlib.pyplot as plt
%matplotlib inline

RES = ROOT / "docs" / "results" / "sample"
OUT = ROOT / "docs" / "figures" / "sample" / "deck"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.float_format", "{:,.4f}".format)
pd.set_option("display.width", 160)

BG = "#F7F5EF"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 13, "font.size": 13, "figure.dpi": 90, "savefig.dpi": 160})
BLUE, ORANGE = viz.SERIES[0], viz.SERIES[1]
GREY = "#a8a6a0"

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.show()

def label_bars(ax, bars, fmt="{:.3f}", dx=0.004, horiz=False):
    for b in bars:
        if horiz:
            ax.text(b.get_width() + dx, b.get_y() + b.get_height() / 2, fmt.format(b.get_width()), va="center", fontsize=12)
        else:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dx, fmt.format(b.get_height()), ha="center", fontsize=12)'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "gmba", "display_name": "Python (gmba)", "language": "python"}
    n.metadata["language_info"] = {"name": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
               for c in cells]
    return n


CELLS = [
'''md:# Final results on the sealed test set

In Week 1, before any analysis, **20% of readers were set aside as the test set**. Their hold-out was written to `data/processed/sample/sealed/`, and only the `final` commands are allowed to read it. No model was trained on these readers and no setting was chosen by looking at them.

The test set was opened **once**, at the end, on the finalists only:

| Command | What it tests | Result files |
|---|---|---|
| `python -m gmba --profile sample final` | Model B version 1: association rules and the Weeks 1–2 baselines | `final_test.csv`, `final_vs_popularity.csv`, `final_slices.csv` |
| `python -m gmba --profile sample w34final` | Model A (star rating) and the Weeks 3–4 Model B finalists, using the saved final models | `final_w34_model_a.csv`, `final_w34_model_b.csv` |

Both commands write a lock file and refuse to run a second time.

**This notebook only reads the saved results.** It never touches the test data, so it's safe to re-run.''',

SETUP,

'''md:## 1. Proof the test set was opened once

Each lock file records when the run started and finished, and the git commit of the code that ran.''',

'''for f in ["FINAL_TEST_W34_LOCK.json", "FINAL_TEST_LOCK.json"]:
    print(f, json.dumps(json.loads((RES / f).read_text()), indent=1), sep="\\n", end="\\n\\n")''',

'''md:## 2. Before opening it: a dry run on validation readers

Test readers were never part of the Weeks 3–4 data, so `w34final` builds their inputs from scratch. To check that code **without looking at any test reader**, the same code was first run on the val-report readers (`w34final_check`). It had to:

1. rebuild their reading histories and want-to-read shelves **row for row** identical to the stored Weeks 3–4 data (it did: 244,989 and 175,936 rows), and
2. reproduce the validation numbers already in the reports: Model A RMSE 0.763, learning-to-rank Recall@10 0.444, EASE 0.391.''',

'''chk_a = pd.read_csv(RES / "final_w34_check_model_a.csv").set_index("model")
chk_b = pd.read_csv(RES / "final_w34_check_model_b.csv").set_index("model")
pd.DataFrame({"reported in WEEK3/WEEK4": [0.763, 0.444, 0.391],
              "dry run (same code as the test)": [chk_a.loc["A9 stacked GBM (final, stars)", "rmse"],
                                                  chk_b.loc["B8_ltr_+modelA (final)", "recall@10"],
                                                  chk_b.loc["B3_ease", "recall@10"]]},
             index=["Model A RMSE", "Model B learning-to-rank Recall@10", "Model B EASE Recall@10"])''',

'''md:**Result:** identical, so the test code computes exactly what the validation code computed. Only after this was `w34final` run.

## 3. Model A: how many stars would this reader give?

For each test reader with at least 5 rated books, 20% of their **rated** books (any star value) were hidden. The saved Model A predicted those stars from the rest of their history.

- **RMSE (root mean squared error):** the typical size of the error, in stars. Lower is better.
- **MAE (mean absolute error):** the average error in stars, less affected by a few big misses.
- **AUC (liked?):** if you pick one book the reader liked (4★ or more) and one they didn't, how often the model scores the liked one higher. 0.5 is a coin flip, 1.0 is perfect.''',

'''a_test = pd.read_csv(RES / "final_w34_model_a.csv").set_index("model")
a_val = chk_a
rows = ["A0 global mean", "A2 bias baseline", "A4 matrix factorisation", "A5 content kNN", "A3 item-kNN",
        "A9 stacked GBM (final, stars)", "A10 GBM classifier P(like)"]
ta = pd.DataFrame({"RMSE validation": a_val.loc[rows, "rmse"], "RMSE test": a_test.loc[rows, "rmse"],
                   "MAE test": a_test.loc[rows, "mae"],
                   "AUC validation": a_val.loc[rows, "auc_like"], "AUC test": a_test.loc[rows, "auc_like"]})
print(f"test readers: {int(a_test.readers.iat[0]):,}   hidden ratings: {int(a_test.hidden_ratings.iat[0]):,}")
ta''',

'''show = rows[:-1]
labels = ["Global mean", "Bias baseline", "Matrix\\nfactorisation", "Content kNN", "Item-kNN", "Stacked GBM\\n(final)"]
x = np.arange(len(show))
fig, ax = plt.subplots(figsize=(12, 5))
b1 = ax.bar(x - 0.2, a_val.loc[show, "rmse"], 0.38, color=GREY, label="validation readers")
b2 = ax.bar(x + 0.2, a_test.loc[show, "rmse"], 0.38, color=[BLUE if s.startswith("A9") else "#8fb6e6" for s in show],
            label="test readers (sealed)")
label_bars(ax, b2, dx=0.008)
ax.set_xticks(x, labels); ax.set_ylim(0.6, 1.02)
ax.set(title="Model A on the sealed test set: error in stars (lower is better)", ylabel="RMSE (stars)")
ax.legend(loc="upper right")
save(fig, "30_final_test_modelA")''',

'''md:**What it shows:**
- The final stacked model is off by **0.77 stars** (RMSE) on readers it has never seen, against 0.76 on validation. A drop of about 0.01 stars is the normal, small cost of moving to fresh readers.
- The **ordering of models is the same** as on validation: global mean → bias baseline → matrix factorisation → content → item-kNN → stacked GBM. Every step that helped on validation also helps on test.
- **P(like) AUC 0.825** on test (0.833 on validation): given one liked and one not-liked book, the model ranks the liked one higher about 83% of the time.

## 4. Model B: what should this reader read next?

For each test reader with at least 5 liked catalog books, 20% of their **liked** books were hidden. Each model produced a top 10 from the rest of their reading history.

- **Recall@10:** the share of the reader's hidden liked books that made it into the top 10.
- **Hit@10:** the share of readers with at least one hidden liked book in the top 10.
- **Want-to-read hit@10:** the share of readers whose top 10 contains a book from their want-to-read shelf.
- **Coverage:** the share of the 38,744-book catalog that appears in anyone's top 10.
- **Sequel share:** the share of recommendations that are in a series the reader is already reading.

The 95% confidence interval comes from resampling readers 200 times (the sample profile's setting in configs/sample.yaml) (bootstrap). These are the saved final models, fitted on training readers only.''',

'''b_test = pd.read_csv(RES / "final_w34_model_b.csv").set_index("model")
b_val = chk_b
order = ["R1_popularity", "B2_rp3beta", "B5_ials", "AR_best_rules", "B1_itemknn", "B3_ease", "B7_fusion", "B8_ltr_+modelA (final)"]
names = {"R1_popularity": "Popularity", "B2_rp3beta": "RP3β", "B5_ials": "iALS", "AR_best_rules": "Rules (refit)",
         "B1_itemknn": "Item-kNN", "B3_ease": "EASE", "B7_fusion": "Fusion", "B8_ltr_+modelA (final)": "Learning-to-rank\\n+ Model A (final)"}
tb = pd.DataFrame({"Recall@10 validation": b_val.loc[order, "recall@10"], "Recall@10 test": b_test.loc[order, "recall@10"],
                   "95% CI low": b_test.loc[order, "recall_ci_lo"], "95% CI high": b_test.loc[order, "recall_ci_hi"],
                   "Hit@10 test": b_test.loc[order, "hit@10"], "Want-to-read hit@10 test": b_test.loc[order, "tbr_hit10"],
                   "Coverage test": b_test.loc[order, "coverage"], "Sequel share test": b_test.loc[order, "series_obvious"]})
print(f"test readers: {int(b_test.n_users.iat[0]):,}")
tb''',

'''y = np.arange(len(order))
fig, ax = plt.subplots(figsize=(12, 6.2))
ax.barh(y + 0.2, b_val.loc[order, "recall@10"], 0.38, color=GREY, label="validation readers")
t = b_test.loc[order]
bars = ax.barh(y - 0.2, t["recall@10"], 0.38, color=[BLUE if o.startswith("B8") else "#8fb6e6" for o in order],
               xerr=[t["recall@10"] - t.recall_ci_lo, t.recall_ci_hi - t["recall@10"]], ecolor="#333", capsize=3,
               label="test readers (sealed), 95% CI")
label_bars(ax, bars, horiz=True, dx=0.015)
ax.set_yticks(y, [names[o] for o in order]); ax.set_xlim(0, 0.53)
ax.set(title="Model B on the sealed test set: Recall@10 (higher is better)", xlabel="share of hidden liked books found in the top 10")
ax.legend(loc="lower right")
save(fig, "31_final_test_modelB")''',

'''md:**What it shows:**
- The final model, **learning-to-rank with Model A's predictions as features, finds 44.4% of a reader's hidden liked books in its top 10** on test, exactly as on validation. Its 95% interval (0.434–0.455) doesn't overlap EASE's (0.383–0.401), so the gain from adding Model A holds on new readers.
- It's **4.3× popularity** (0.444 vs 0.104), and 84% of test readers get at least one hidden liked book in their top 10.
- Every model lands within its confidence interval of its validation score. **Choosing settings on val-tune didn't overfit.**
- Trade-off to mention: iALS and EASE hit the want-to-read shelf slightly more often (0.56) than learning-to-rank (0.52). Learning-to-rank is the best at finding books readers *liked*, not at predicting what they *plan* to read.

## 5. Model B version 1: association rules (Weeks 1–2 protocol)

This is the original question of the project: do association rules beat recommending popular books? Here, as in Weeks 1–2, the input is only the reader's **liked** books, and the rules use the settings chosen in experiments X2–X5 (every read book in the basket, 0.1% support, P99 basket cap, 1-book rules, strongest matching rule).''',

'''f = pd.read_csv(RES / "final_test.csv").query("lists == 'pure'").set_index("model")
x5 = pd.read_csv(RES / "x5_series_diversity_hybrid.csv").query("seed == 0 and lists == 'pure' and split == 'val'").drop_duplicates("model").set_index("model")
x0 = pd.read_csv(RES / "x0_baselines.csv").query("seed == 0 and lists == 'pure' and split == 'val'").set_index("model")
val = {"R0_random": x0.loc["R0_random", "recall@10"], "R1_popularity": x5.loc["R1_popularity", "recall@10"],
       "R2_cooccur": x5.loc["R2_cooccur", "recall@10"], "AR_best": x5.loc["AR_best", "recall@10"],
       "AR_best+series": x5.loc["AR_best+series", "recall@10"]}
o1 = list(val)
t1 = pd.DataFrame({"Recall@10 validation (seed 0)": pd.Series(val), "Recall@10 test": f.loc[o1, "recall@10"],
                   "95% CI low": f.loc[o1, "recall_ci_lo"], "95% CI high": f.loc[o1, "recall_ci_hi"],
                   "Hit@10 test": f.loc[o1, "hit@10"], "Coverage test": f.loc[o1, "coverage"]})
print(f"best rules vs popularity on test: {f.loc['AR_best', 'recall@10'] / f.loc['R1_popularity', 'recall@10']:.1f}x")
t1''',

'''vp = pd.read_csv(RES / "final_vs_popularity.csv").query("lists == 'pure' and metric == 'recall'").set_index("model")
vp[["diff", "ci_lo", "ci_hi", "p_le_0"]].rename(columns={"diff": "Recall@10 minus popularity", "ci_lo": "95% CI low",
                                                          "ci_hi": "95% CI high", "p_le_0": "chance it's not better"})''',

'''md:The table above is a **paired bootstrap**: for each test reader, the model's recall minus popularity's recall on the *same* reader, resampled 200 times. The best rules beat popularity by +0.219 Recall@10, with an interval of 0.210–0.227 that is far from zero.''',

'''lab = {"R0_random": "Random", "R1_popularity": "Popularity", "R2_cooccur": "Co-occurrence",
       "AR_best+series": "Best rules,\\nsequels removed", "AR_best": "Best rules"}
o2 = ["R0_random", "R1_popularity", "R2_cooccur", "AR_best+series", "AR_best"]
x = np.arange(len(o2))
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - 0.2, [val[o] for o in o2], 0.38, color=GREY, label="validation readers")
bars = ax.bar(x + 0.2, f.loc[o2, "recall@10"], 0.38, color=[BLUE if o == "AR_best" else "#8fb6e6" for o in o2],
              yerr=[f.loc[o2, "recall@10"] - f.loc[o2, "recall_ci_lo"], f.loc[o2, "recall_ci_hi"] - f.loc[o2, "recall@10"]],
              ecolor="#333", capsize=3, label="test readers (sealed), 95% CI")
label_bars(ax, bars, dx=0.012)
ax.set_xticks(x, [lab[o] for o in o2]); ax.set_ylim(0, 0.38)
ax.set(title="Model B v1 on the sealed test set: rules vs popularity", ylabel="Recall@10")
ax.legend(loc="upper left")
save(fig, "32_final_test_rules")''',

'''md:**What it shows:**
- The best rules find **31.5% of hidden liked books on test** (31.0% on validation), **3.3× popularity**.
- With sequels removed they still beat popularity (0.110 vs 0.096, a paired gain of +0.014, CI 0.008–0.020), but most of the margin disappears. As on validation, a large part of what the rules find is the next book in a series.

### Who do the rules work for? (test readers, by history size)''',

'''sl = pd.read_csv(RES / "final_slices.csv").query("lists == 'pure'")
sl.pivot(index="model", columns="obs_bucket", values="recall@10")[["4-9", "10-49", "50+"]].loc[o2].rename(index=lambda m: lab[m].replace("\\n", " "))''',

'''md:Readers with 50+ books in their history get the most out of the rules (0.43 Recall@10), because more of their books trigger rules. Readers with few books still get 3–3.5× popularity.

## 6. Summary

| Question | Validation | **Sealed test** |
|---|---|---|
| Model A: error in stars (RMSE), final model | 0.763 | **0.772** |
| Model A: P(like) AUC | 0.833 | **0.825** |
| Model B final (learning-to-rank + Model A): Recall@10 | 0.444 | **0.444** |
| Model B: popularity Recall@10 | 0.096 | 0.104 |
| Model B v1, best rules (liked-books input): Recall@10 | 0.310 | **0.315**, 3.3× popularity |

**Takeaways**
1. Test results match validation for every model, so **the models generalise to new readers** and the reported numbers aren't inflated by tuning.
2. The model ranking is the same on test as on validation: each improvement we kept is real.
3. **Limits:** this is the 3% sample (26,316 readers) and one test split. The full-data run wasn't done because of disk space.''',
]

if __name__ == "__main__":
    nbf.write(nb(CELLS), HERE / "14_final_test_results.ipynb")
    print("wrote", HERE / "14_final_test_results.ipynb")
