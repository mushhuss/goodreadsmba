"""Generate notebooks/13_presentation_figures.ipynb (run from the repo root):

    python notebooks/_build_presentation_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/13_presentation_figures.ipynb

One section per presentation slide, in the order of the talk. Each section loads the data or the
result table behind the slide, shows it, draws the chart, and saves it to docs/figures/sample/deck/.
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
import duckdb
from gmba import viz
import matplotlib.pyplot as plt
%matplotlib inline
from gmba.config import load_config, META, RAW_FILES

cfg = load_config("sample")
P = cfg["paths"].processed
RES = ROOT / "docs" / "results" / "sample"
OUT = ROOT / "docs" / "figures" / "sample" / "deck"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.float_format", "{:,.4f}".format)
pd.set_option("display.width", 160)

# Slide style: same palette as the report, larger type, background matching the deck.
BG = "#F7F5EF"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 13, "font.size": 13, "figure.dpi": 90, "savefig.dpi": 160})
BLUE, ORANGE, AQUA, YELLOW = viz.SERIES[0], viz.SERIES[1], viz.SERIES[2], viz.SERIES[3]
GREY = "#a8a6a0"
WORKED, FAILED, CONTEXT = BLUE, ORANGE, GREY

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.show()

def label_bars(ax, bars, fmt="{:.3f}", dx=0.004, horiz=False, **kw):
    for b in bars:
        if horiz:
            ax.text(b.get_width() + dx, b.get_y() + b.get_height() / 2, fmt.format(b.get_width()), va="center", fontsize=13, **kw)
        else:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dx, fmt.format(b.get_height()), ha="center", fontsize=13, **kw)

con = duckdb.connect(); con.execute("SET threads=6")
q = lambda s: con.sql(s).df()
con.execute(f"CREATE TEMP VIEW uw AS SELECT * FROM '{P / 'user_work.parquet'}'")
con.execute(f"CREATE TEMP VIEW roles AS SELECT user_id, role_s0 AS role FROM '{P / 'user_split.parquet'}'")
con.execute("CREATE TEMP VIEW tr AS SELECT uw.* FROM uw JOIN roles USING (user_id) WHERE role = 'train'")
INTER = cfg["paths"].interim / "interactions.parquet"
eda = json.loads((RES / "eda.json").read_text())'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "gmba", "display_name": "Python (gmba)", "language": "python"}
    n.metadata["language_info"] = {"name": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
               for c in cells]
    return n


CELLS = [
'''md:# Presentation figures: the whole project, step by step

This notebook follows the presentation **slide by slide**. Every chart in the deck comes from here, computed from the data (`data/`) or the saved experiment results (`docs/results/sample/`), so any number on a slide can be traced back.

Colours used everywhere: **blue = what worked / what we kept**, **orange = what we tried that didn't work**, grey = reference points.

The deeper "what does the data look like at this step" notebooks are:
- [10 raw data](10_data_raw.ipynb) → [11 combined](11_data_combined.ipynb) → [12 transformed](12_data_transformed.ipynb)
- [01 Weeks 1–2 EDA and baselines](01_weeks1-2_eda_baselines.ipynb) · [02 Model A](02_week3_model_a_rating.ipynb) · [03 Model B](03_week4_model_b_recommend.ipynb)

Charts are saved to `docs/figures/sample/deck/`. Runtime ≈ 1 minute (one scan of the 4 GB raw CSV).''',
SETUP,

# ------------------------------------------------------------------ PART 1: DATA
'''md:## Part 1: Data

### Slide: "Half the raw rows are not reads"
**Data:** the full raw interactions file (228,648,342 rows), no changes.''',
'''IN = f"read_csv('{RAW_FILES['interactions']}', header=true)"
st = q(f"SELECT is_read, rating, count(*) AS n FROM {IN} GROUP BY ALL ORDER BY ALL").groupby(["is_read", "rating"]).n.sum()
lab = {(0, 0): "shelved only\\n(want to read)", (1, 0): "read,\\nunrated"}
lab.update({(1, r): f"read\\n{r}★" for r in range(1, 6)})
share = st / st.sum() * 100
fig, ax = plt.subplots(figsize=(12, 5.2))
bars = ax.bar([lab[k] for k in st.index], share, width=0.62, color=[FAILED, YELLOW] + [BLUE] * 5)
label_bars(ax, bars, "{:.1f}%", dx=0.8)
ax.set(ylabel="% of all 228 M raw rows")
save(fig, "01_row_types")
pd.DataFrame({"rows": st, "share %": share})''',
'''md:### Slide: "One book, hundreds of editions"
**Data:** the editions file and the 3 % sample joined to works.''',
'''wm = pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "n_editions", "title"])
n_ed = int(pd.read_parquet(META / "books.parquet", columns=["book_id"]).shape[0])
multi = q(f"""SELECT avg(CASE WHEN w.n_editions > 1 THEN 1 ELSE 0 END) AS s
    FROM '{INTER}' i JOIN '{META / "book2work.parquet"}' bw ON i.book_id = bw.book_id_csv
    JOIN '{META / "works_meta.parquet"}' w ON w.work_key = bw.work_key WHERE i.is_read = 1""").s[0]
top = wm.nlargest(6, "n_editions")[["title", "n_editions"]]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.5]})
b = axes[0].bar(["editions", "works"], [n_ed / 1e6, len(wm) / 1e6], color=[FAILED, BLUE], width=0.55)
label_bars(axes[0], b, "{:.2f} M", dx=0.03)
axes[0].set(ylabel="items (millions)")
b = axes[1].barh(top.title.str.slice(0, 32)[::-1], top.n_editions[::-1], color=BLUE, height=0.6)
label_bars(axes[1], b, "{:.0f}", dx=5, horiz=True)
axes[1].set(xlabel="editions of the same book")
plt.tight_layout(); save(fig, "02_editions")
print(f"{multi:.1%} of read rows are of multi-edition books"); top''',
'''md:### Slide: "The cleaning funnel"''',
'''pre = json.loads((RES / "preprocess.json").read_text())
steps = pd.Series({"raw rows (3 % sample)": pre["raw_rows"],
                   "1 row per (user, work)  [C1–C3]": pre["user_work_pairs_all"],
                   "read or rated only  [C5]": pre["user_work_rows_read_or_rated"],
                   "liked (≥ 4★)": pre["positives_rating_ge_4"]})
fig, ax = plt.subplots(figsize=(12, 4.6))
b = ax.barh(steps.index[::-1], steps.values[::-1] / 1e6, color=[BLUE, BLUE, CONTEXT, CONTEXT], height=0.6)
label_bars(ax, b, "{:.2f} M", dx=0.06, horiz=True)
ax.set(xlabel="rows (millions)", xlim=(0, 7.8))
save(fig, "03_funnel"); steps''',
'''md:### Slide: "Two labels that lied: genre and series"''',
'''from gmba.ingest import GENRES
rw = q(f"SELECT DISTINCT work_key FROM uw")
w = rw.merge(pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "primary_genre", *GENRES]), on="work_key", how="left")
votes = w[GENRES].fillna(0)
naive = pd.Series(np.where(votes.sum(axis=1) == 0, "unknown", votes.idxmax(axis=1)))
both = pd.DataFrame({"top-voted genre (raw)": naive.value_counts(normalize=True),
                     "most-voted SPECIFIC genre (C6)": w.primary_genre.fillna("unknown").value_counts(normalize=True)}).fillna(0)
both = both.sort_values("most-voted SPECIFIC genre (C6)")
fig, ax = plt.subplots(figsize=(10, 6))
(both * 100).plot.barh(ax=ax, color=[FAILED, BLUE], width=0.8)
ax.set(xlabel="% of works users read", ylabel="")
ax.legend(loc="lower right")
save(fig, "04_genre_fix"); (both * 100).round(1)''',
'''md:### Slide: "Heavy readers would write the rules"
**Data:** seed-0 training users (EDA was never run on validation or test users).''',
'''bs = q("SELECT user_id, count(*) AS n FROM tr WHERE rating >= 4 GROUP BY 1").n.to_numpy()
x = np.sort(bs)
p99 = eda["basket_size"]["p99"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
axes[0].loglog(x[::-1], np.arange(1, len(x) + 1) / len(x), color=BLUE)
axes[0].axvline(p99, color=FAILED, ls="--"); axes[0].text(p99 * 1.1, 0.3, f"P99 = {p99:.0f}\\nliked books", color=FAILED, fontsize=13)
axes[0].set(xlabel="liked books per reader", ylabel="share of readers with ≥ x")
s = eda["basket_size"]["share_of_pairs_from_top1pct_users"]
b = axes[1].bar(["top 1 % of\\nreaders", "other 99 %"], [s * 100, (1 - s) * 100], color=[FAILED, BLUE], width=0.55)
label_bars(axes[1], b, "{:.0f}%", dx=1)
axes[1].set(ylabel="% of all book PAIRS")
plt.tight_layout(); save(fig, "05_heavy_tail")
eda["basket_size"]''',
'''md:### Slide: "Most books are too rare to ever recommend"''',
'''cs = pd.DataFrame(eda["catalog_sensitivity"])
cs = pd.concat([pd.DataFrame([{"m": 1, "catalog_size": eda["popularity"]["works_with_positive"], "positive_share": 1.0}]), cs])
fig, ax = plt.subplots(figsize=(11, 5.2))
ax.plot(cs.catalog_size / 1e3, cs.positive_share * 100, "o-", color=BLUE)
for _, r in cs.iterrows():
    hi = r.m == 5
    ax.annotate(f"≥ {int(r.m)} likes", (r.catalog_size / 1e3, r.positive_share * 100), textcoords="offset points",
                xytext=(8, -16), fontsize=13, color=FAILED if hi else viz.INK2, weight="bold" if hi else "normal")
ax.set_xscale("log")
ax.set(xlabel="books in the catalog (thousands, log scale)", ylabel="% of all likes still covered")
save(fig, "06_catalog"); cs''',
'''md:### Slide: "Ratings skew high, and readers use the scale differently"''',
'''rs = pd.Series(eda["rating_share"]).rename(index={"0": "unrated"})
um = q("SELECT user_id, avg(rating) AS m FROM tr WHERE rating > 0 GROUP BY 1 HAVING count(*) >= 5").m
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
b = axes[0].bar(rs.index, rs * 100, color=[YELLOW, GREY, GREY, GREY, BLUE, BLUE], width=0.6)
label_bars(axes[0], b, "{:.0f}%", dx=0.6)
axes[0].set(xlabel="rating of a read book", ylabel="% of read books")
axes[1].hist(um, bins=45, color=BLUE)
for v in (3.5, 4.5):
    axes[1].axvline(v, color=FAILED, ls="--")
axes[1].set(xlabel="a reader's average rating", ylabel="readers")
plt.tight_layout(); save(fig, "07_ratings")
print(f"readers averaging ≥ 4.5: {(um >= 4.5).mean():.0%}, ≤ 3.5: {(um <= 3.5).mean():.0%}")''',

# ------------------------------------------------------------------ PART 2: RULES
'''md:## Part 2: Model B, version 1: association rules

### Slide: "Baselines: random → popularity → basic rules"
Validation Recall@10, mean ± sd over 3 train/val splits (`x0_baselines_summary.csv`).''',
'''x0 = pd.read_csv(RES / "x0_baselines_summary.csv", header=[0, 1], index_col=[0, 1, 2])
v = x0.xs(("pure", "val"), level=("lists", "split"))["recall@10"]
t = x0.xs(("pure", "trainsample"), level=("lists", "split"))["recall@10"]
order = ["R0_random", "R1_popularity", "R2_cooccur", "V1_rules_conf_a1"]
names = ["random", "popularity", "co-occurrence\\n(no threshold)", "basic association\\nrules (v1)"]
fig, ax = plt.subplots(figsize=(12, 5.2))
xx = np.arange(4)
ax.bar(xx - 0.2, t.loc[order, "mean"], 0.38, color=GREY, label="training readers")
b = ax.bar(xx + 0.2, v.loc[order, "mean"], 0.38, yerr=v.loc[order, "std"], color=[GREY, BLUE, FAILED, BLUE],
           capsize=4, label="validation readers")
label_bars(ax, b, "{:.3f}", dx=0.012)
from matplotlib.patches import Patch
ax.set_xticks(xx, names); ax.set(ylabel="Recall@10")
ax.legend(handles=[Patch(color=GREY, label="training readers"), Patch(color=BLUE, label="validation readers (kept)"), Patch(color=FAILED, label="validation readers (dropped)")], loc="upper left")
save(fig, "08_baselines"); pd.DataFrame({"train": t.loc[order, "mean"], "val": v.loc[order, "mean"], "val sd": v.loc[order, "std"]})''',
'''md:### Slide: "Apriori vs FP-Growth vs Eclat: same answer, different cost"''',
'''x1 = pd.read_csv(RES / "x1_feasibility.csv")
d = x1[(x1.zmax == 3) & (~x1.cap) & (x1.frac == 1.0)]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for algo, col in zip(["apriori", "fpgrowth", "eclat"], [BLUE, ORANGE, AQUA]):
    a = d[d.algo == algo].sort_values("s_rel", ascending=False)
    axes[0].plot(a.s_rel * 100, a.seconds, "o-", color=col, label=algo)
    axes[1].plot(a.s_rel * 100, a.peak_rss_mb / 1e3, "o-", color=col, label=algo)
for ax, yl in zip(axes, ["mining time (s)", "peak memory (GB)"]):
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set(xlabel="minimum support (%)", ylabel=yl); ax.legend()
plt.tight_layout(); save(fig, "09_algorithms")
print("identical itemsets to FP-Growth in all runs:", bool(x1.identical_to_fpgrowth.all()), f"({len(x1)} runs)")
d[["algo", "s_rel", "seconds", "peak_rss_mb", "n_itemsets"]]''',
'''md:### Slide: "Lower support helps, until it memorises"''',
'''x2 = pd.read_csv(RES / "x2_support.csv")
x2 = x2[(x2.lists == "pure") & (x2.seed == 0)]
fig, ax = plt.subplots(figsize=(12, 5.4))
for cap, ls in ((False, "--"), (True, "-")):
    for split, col in (("trainsample", GREY), ("val", BLUE if cap else FAILED)):
        d = x2[(x2.cap == cap) & (x2.split == split)].sort_values("s_rel", ascending=False)
        ax.plot(d.s_rel * 100, d["recall@10"], "o" + ls, color=col,
                label=f"{'training' if split == 'trainsample' else 'validation'}, {'P99 cap' if cap else 'no cap'}")
ax.set_xscale("log"); ax.invert_xaxis()
ax.set(xlabel="minimum support (%), lower = more rules", ylabel="Recall@10"); ax.legend(loc="upper left")
save(fig, "10_support")
x2.pivot_table(index="s_rel", columns=["cap", "split"], values="recall@10").sort_index(ascending=False)''',
'''md:### Slide: "How to rank: the obvious choices lost"''',
'''x3 = pd.read_csv(RES / "x3_ranking.csv"); x3 = x3[x3.lists == "pure"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
d = x3[(x3["agg"] == "max") & (x3.max_ante == 1)].sort_values("beta")
axes[0].plot(d.beta, d["recall@10"], "o-", color=BLUE, label="Recall@10")
axes[0].plot(d.beta, d.coverage, "s--", color=FAILED, label="catalog coverage")
axes[0].set(xlabel="β: 0 = confidence … 1 = lift", ylabel="share"); axes[0].legend()
e = x3[x3.beta == 0].set_index(["agg", "max_ante"])["recall@10"]
lbl = ["strongest rule,\\n1-book", "strongest rule,\\n2-book", "sum of rules,\\n1-book", "sum of rules,\\n2-book"]
vals = [e[("max", 1)], e[("max", 2)], e[("sum", 1)], e[("sum", 2)]]
b = axes[1].bar(lbl, vals, color=[BLUE, FAILED, FAILED, FAILED], width=0.6)
label_bars(axes[1], b, "{:.3f}", dx=0.006)
axes[1].set(ylabel="Recall@10 (confidence ranking)")
plt.tight_layout(); save(fig, "11_ranking")
x3[["beta", "agg", "max_ante", "recall@10", "coverage"]]''',
'''md:### Slide: "What goes in a basket?"''',
'''x4 = pd.read_csv(RES / "x4_baskets.csv"); x4 = x4[x4.lists == "pure"].set_index("variant")
nm = {"read": "all read books", "pos": "rated ≥ 4", "rel": "≥ 4 and above\\nthe reader's mean", "five": "5★ only"}
o = ["read", "pos", "rel", "five"]
fig, ax = plt.subplots(figsize=(12, 5))
b = ax.bar([nm[k] for k in o], x4.loc[o, "recall@10"], color=[BLUE, GREY, FAILED, FAILED], width=0.6)
label_bars(ax, b, "{:.3f}", dx=0.004)
for i, k in enumerate(o):
    ax.text(i, 0.02, f"{x4.loc[k, 'mean_basket']:.0f} books\\nper basket", ha="center", color="white", fontsize=13)
ax.set(ylabel="Recall@10", ylim=(0, 0.35))
save(fig, "12_baskets"); x4.loc[o, ["recall@10", "mean_basket", "n_rules"]]''',
'''md:### Slide: "Blending and re-ranking cost accuracy"''',
'''x5 = pd.read_csv(RES / "x5_series_diversity_hybrid.csv"); x5 = x5[(x5.lists == "pure") & (x5.seed == 0)]
h = x5[x5.block == "hybrid"].pivot_table(index="w_cooccur", columns="w_pop", values="recall@10")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.2]})
im = axes[0].imshow(h.values, cmap="Blues", vmin=0.15, vmax=0.32)
for i in range(3):
    for j in range(3):
        axes[0].text(j, i, f"{h.values[i, j]:.3f}", ha="center", va="center", fontsize=13,
                     color="white" if h.values[i, j] > 0.26 else viz.INK)
axes[0].set_xticks(range(3), [f"{c:g}" for c in h.columns]); axes[0].set_yticks(range(3), [f"{c:g}" for c in h.index])
axes[0].set(xlabel="weight on popularity", ylabel="weight on co-occurrence"); axes[0].grid(False)
s = x5[x5.block.isin(["series", "mmr"])].set_index("model")
rows = {"rules (best)": "AR_best", "+ hide sequels": "AR_best+series", "+ genre variety\\n(λ = 0.7)": "AR_best+mmr0.7"}
b = axes[1].bar(list(rows), [s.loc[v, "recall@10"] for v in rows.values()], color=[BLUE, FAILED, FAILED], width=0.6)
label_bars(axes[1], b, "{:.3f}", dx=0.006)
axes[1].set(ylabel="Recall@10")
plt.tight_layout(); save(fig, "13_blend_rerank")
s.loc[list(rows.values()), ["recall@10", "series_obvious", "genres_per_list"]]''',
'''md:### Slide: "Rules, step by step"
Validation Recall@10, seed 0 (the same readers at every step).''',
'''stairs = pd.Series({
    "popularity": v.loc["R1_popularity", "mean"],
    "basic rules\\n(0.5 % support)": v.loc["V1_rules_conf_a1", "mean"],
    "+ 0.1 % support\\n+ P99 cap": x2[(x2.cap) & (x2.split == "val") & (x2.s_rel == 0.001)]["recall@10"].iloc[0],
    "+ strongest\\n1-book rule": e[("max", 1)],
    "+ all-read\\nbaskets": x4.loc["read", "recall@10"]})
fig, ax = plt.subplots(figsize=(13, 5.4))
b = ax.bar(stairs.index, stairs.values, color=[GREY] + [BLUE] * 4, width=0.62)
label_bars(ax, b, "{:.3f}", dx=0.006)
ax.set(ylabel="Recall@10", ylim=(0, 0.36))
save(fig, "14_rules_staircase"); stairs''',

# ------------------------------------------------------------------ PART 3: MODEL A
'''md:## Part 3: Model A: "how many stars would I give it?"

### Slide: "Model A, from a constant to a stacked model"
RMSE on held-out ratings of `val_report` readers (lower is better; `w3_models.csv`).''',
'''m3 = pd.read_csv(RES / "w3_models.csv").set_index("model")
o = ["A0_global_mean", "A1_book_mean", "A1b_goodreads_avg", "A2_baseline", "A4_mf", "A5_content_knn", "A3_item_knn",
     "A6_average", "A7_ridge", "A8_forest", "A9_gbm"]
nm = {"A0_global_mean": "always 3.99★", "A1_book_mean": "book's average", "A1b_goodreads_avg": "Goodreads-wide average",
      "A2_baseline": "+ reader & book bias", "A4_mf": "matrix factorisation", "A5_content_knn": "content (shelf tags)",
      "A3_item_knn": "item-kNN", "A6_average": "plain average of 3", "A7_ridge": "ridge stack (48 features)",
      "A8_forest": "random forest stack", "A9_gbm": "gradient boosting stack"}
col = {"A0_global_mean": GREY, "A1_book_mean": FAILED, "A1b_goodreads_avg": FAILED, "A2_baseline": BLUE, "A4_mf": FAILED,
       "A5_content_knn": BLUE, "A3_item_knn": BLUE, "A6_average": FAILED, "A7_ridge": BLUE, "A8_forest": BLUE, "A9_gbm": BLUE}
fig, ax = plt.subplots(figsize=(12, 6.2))
b = ax.barh([nm[k] for k in o][::-1], m3.loc[o, "rmse"][::-1], color=[col[k] for k in o][::-1], height=0.65)
label_bars(ax, b, "{:.3f}", dx=0.004, horiz=True)
ax.set(xlabel="RMSE in stars (lower is better)", xlim=(0.7, 1.02))
save(fig, "15_modelA_ladder"); m3.loc[o, ["rmse", "auc_like", "call_accuracy", "call_dislike_recall"]]''',
'''md:### Slide: "Overfitting check and what the features are worth"''',
'''ab = pd.read_csv(RES / "w3_ablation.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.4]})
sel = ["A7_ridge", "A8_forest", "A9_gbm"]; xx = np.arange(3)
axes[0].bar(xx - 0.2, m3.loc[sel, "rmse_train"], 0.38, color=GREY, label="training rows")
b = axes[0].bar(xx + 0.2, m3.loc[sel, "rmse"], 0.38, color=BLUE, label="validation")
label_bars(axes[0], b, "{:.3f}", dx=0.004)
axes[0].set_xticks(xx, ["ridge", "forest", "boosting"]); axes[0].set(ylabel="RMSE", ylim=(0.6, 0.82)); axes[0].legend(loc="upper left")
a = ab[ab.variant.str.startswith("-")].copy()
a["name"] = a.variant.str.replace("- ", "remove ", regex=False).str.replace(r" \\(.*", "", regex=True)
a = a.sort_values("delta_vs_full")
b = axes[1].barh(a.name, a.delta_vs_full, color=BLUE, height=0.6)
label_bars(axes[1], b, "+{:.4f}", dx=0.0002, horiz=True)
axes[1].set(xlabel="RMSE increase when the group is removed", xlim=(0, 0.011))
plt.tight_layout(); save(fig, "16_modelA_overfit_ablation"); ab''',
'''md:### Slide: "When it says 85 %, it means 85 %"''',
'''cal = pd.read_csv(RES / "w3_calibration.csv")
fig, ax = plt.subplots(figsize=(8, 5.6))
ax.plot([0, 1], [0, 1], ls="--", color=GREY, label="perfect calibration")
ax.plot(cal.pred, cal.actual, "o-", color=BLUE, label="Model A, P(like)")
ax.set(xlabel="predicted chance the reader likes it", ylabel="share they actually liked"); ax.legend(loc="upper left")
save(fig, "17_calibration"); cal''',
'''md:### Slide: "Rating models can't predict what people WANT to read"''',
'''tb = pd.read_csv(RES / "w3_tbr.csv").set_index("model")
o = ["A1_book_mean", "A2_baseline", "A4_mf", "A3_item_knn", "A9_gbm", "popularity", "co_occurrence (Week-2 basket signal)"]
nm = ["book average", "bias baseline", "matrix fact.", "item-kNN", "Model A (GBM)", "popularity", "co-occurrence\\n(basket signal)"]
fig, ax = plt.subplots(figsize=(12, 5.4))
b = ax.bar(nm, tb.loc[o, "auc_vs_matched"], color=[FAILED] * 5 + [GREY, BLUE], width=0.62)
label_bars(ax, b, "{:.2f}", dx=0.008)
ax.axhline(0.5, color=viz.INK2, ls="--"); ax.text(-0.45, 0.505, "chance", color=viz.INK2)
ax.set(ylabel="AUC: want-to-read vs similar\\nbooks they ignored", ylim=(0.4, 0.78))
plt.xticks(rotation=0); save(fig, "18_tbr"); tb''',

# ------------------------------------------------------------------ PART 4: MODEL B
'''md:## Part 4: Model B, advanced: "what should I read next?"

### Slide: "Every recommender we tried"
`val_report` readers, full reading history as input (`w4_models.csv`).''',
'''m4 = pd.read_csv(RES / "w4_models.csv"); full = m4[m4.input == "full"].set_index("model")
o = ["R1_popularity", "A1_book_bias_as_ranker", "A4_mf_as_ranker", "B6_content", "V1_rules", "B2_rp3beta", "B5_ials",
     "B4_puresvd", "AR_best_rules", "B1_itemknn", "B3_ease", "B7_fusion", "B8_ltr_+modelA_features"]
nm = {"R1_popularity": "popularity", "A1_book_bias_as_ranker": "Model A stars as ranker", "A4_mf_as_ranker": "Model A MF as ranker",
      "B6_content": "content only", "V1_rules": "basic rules (v1)", "B2_rp3beta": "RP3β graph walk", "B5_ials": "iALS",
      "B4_puresvd": "PureSVD", "AR_best_rules": "tuned rules", "B1_itemknn": "item-kNN", "B3_ease": "EASE",
      "B7_fusion": "rank fusion", "B8_ltr_+modelA_features": "learning-to-rank + Model A"}
good = {"AR_best_rules", "B1_itemknn", "B3_ease", "B8_ltr_+modelA_features"}
o = sorted(o, key=lambda k: full.loc[k, "recall@10"])
fig, ax = plt.subplots(figsize=(12, 6.6))
b = ax.barh([nm[k] for k in o], full.loc[o, "recall@10"],
            color=[GREY if k in ("R1_popularity", "V1_rules") else BLUE if k in good else FAILED for k in o], height=0.66)
label_bars(ax, b, "{:.3f}", dx=0.004, horiz=True)
ax.set(xlabel="Recall@10 (share of hidden liked books found in the top 10)", xlim=(0, 0.5))
save(fig, "19_modelB_all"); full.loc[o, ["recall@10", "ndcg@10", "hit@10", "tbr_hit10", "coverage"]]''',
'''md:### Slide: "Tuning: few strong signals beat many weak ones"''',
'''t4 = pd.read_csv(RES / "w4_tuning.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
k = t4[(t4.family == "itemknn") & (t4.train == "read") & (t4.shrink == 10)].sort_values("k")
axes[0].plot(k.k, k["recall@10"], "o-", color=BLUE); axes[0].set_xscale("log")
axes[0].set(xlabel="item-kNN: neighbours k", ylabel="Recall@10 (val-tune)")
r = t4[(t4.family == "rp3beta") & (t4.alpha == 1.0) & (t4.train == "read")].sort_values("beta")
axes[1].plot(r.beta, r["recall@10"], "o-", color=BLUE); axes[1].set(xlabel="RP3β: popularity penalty β")
ea = t4[(t4.family == "ease") & (t4.n_top == 20000) & (t4.train == "read")].sort_values("lam")
axes[2].plot(ea.lam, ea["recall@10"], "o-", color=BLUE); axes[2].set_xscale("log"); axes[2].set(xlabel="EASE: regularisation λ")
for ax, d, c in ((axes[0], k, "k"), (axes[1], r, "beta"), (axes[2], ea, "lam")):
    best = d.loc[d["recall@10"].idxmax()]
    ax.plot(best[c], best["recall@10"], "o", ms=13, mfc="none", mec=FAILED, mew=2.5)
plt.tight_layout(); save(fig, "20_tuning")''',
'''md:### Slide: "Training scores lie"''',
'''g = pd.read_csv(RES / "w4_train_gap.csv").set_index("model")
o = ["R1_popularity", "AR_best_rules", "B1_itemknn", "B5_ials", "B3_ease", "B2_rp3beta"]
nm = ["popularity", "tuned rules", "item-kNN", "iALS", "EASE", "RP3β"]
fig, ax = plt.subplots(figsize=(12, 5.2)); xx = np.arange(len(o))
ax.bar(xx - 0.2, g.loc[o, "recall@10_train"], 0.38, color=GREY, label="training readers")
b = ax.bar(xx + 0.2, g.loc[o, "recall@10_val"], 0.38, color=BLUE, label="validation readers")
for i, kk in enumerate(o):
    ax.text(i, g.loc[kk, "recall@10_train"] + 0.012, f"gap {g.loc[kk, 'gap']:.2f}", ha="center", fontsize=13,
            color=FAILED if g.loc[kk, "gap"] > 0.05 else viz.INK2)
ax.set_xticks(xx, nm); ax.set(ylabel="Recall@10 (liked input)", ylim=(0, 0.62)); ax.legend(loc="upper left")
save(fig, "21_train_gap"); g''',
'''md:### Slide: "Fusion didn't help; learning-to-rank did"''',
'''ltr = pd.read_csv(RES / "w4_ltr.csv").set_index("variant")
steps = pd.Series({"EASE alone\\n(fit readers)": full.loc["LTR_input_ease_fitonly", "recall@10"],
                   "rank fusion\\n(5 models)": full.loc["B7_fusion", "recall@10"],
                   "LTR: ranks of\\n4 generators": full.loc["B8_ltr_generators_only", "recall@10"],
                   "+ Model A\\nfeatures": full.loc["B8_ltr_+modelA_features", "recall@10"],
                   "+ Model A\\npredicted stars": full.loc["B8_ltr_+modelA_features+predictions", "recall@10"]})
fig, ax = plt.subplots(figsize=(13, 5.4))
b = ax.bar(steps.index, steps.values, color=[GREY, FAILED, BLUE, BLUE, FAILED], width=0.62)
label_bars(ax, b, "{:.3f}", dx=0.006)
ax.set(ylabel="Recall@10", ylim=(0.3, 0.47))
save(fig, "22_ltr_steps")
print("candidate pool ceiling (val_report):", round(ltr.loc["candidate_pool_ceiling"].query("group == 'val_report'").recall_ceiling.iloc[0], 3))
steps''',
'''md:### Slide: "The whole journey"
All bars use the same `val_report` readers. The first four use only the reader's liked books as input (the Weeks 1–2 protocol); the last three use their full reading history.''',
'''liked = m4[m4.input == "liked"].set_index("model")
journey = pd.Series({"random": liked.loc["R0_random", "recall@10"],
                     "popularity": liked.loc["R1_popularity", "recall@10"],
                     "basic rules": liked.loc["V1_rules", "recall@10"],
                     "tuned rules": liked.loc["AR_best_rules", "recall@10"],
                     "EASE": liked.loc["B3_ease", "recall@10"],
                     "EASE,\\nfull history": full.loc["B3_ease", "recall@10"],
                     "LTR +\\nModel A": full.loc["B8_ltr_+modelA_features", "recall@10"]})
fig, ax = plt.subplots(figsize=(14, 5.6))
b = ax.bar(journey.index, journey.values, color=[GREY, GREY, BLUE, BLUE, BLUE, BLUE, BLUE], width=0.62)
b[-1].set_color(viz.INK)
label_bars(ax, b, "{:.3f}", dx=0.006)
ax.axvline(4.5, color=GREY, ls=":"); ax.text(4.6, 0.46, "full history as input →", color=viz.INK2)
ax.set(ylabel="Recall@10", ylim=(0, 0.5))
save(fig, "23_journey"); journey''',
'''md:### Slide: "Who it works for"''',
'''o = ["R1_popularity", "AR_best_rules", "B3_ease", "B8_ltr_+modelA_features"]
nm = ["popularity", "tuned rules", "EASE", "final (LTR + A)"]
tiers = full.loc[o, ["recall_head", "recall_torso", "recall_tail"]]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
xx = np.arange(3)
for i, (kk, n, c) in enumerate(zip(o, nm, [GREY, AQUA, BLUE, viz.INK])):
    axes[0].bar(xx + (i - 1.5) * 0.2, tiers.loc[kk], 0.2, color=c, label=n)
axes[0].set_xticks(xx, ["head (top 1 %)", "torso (next 19 %)", "tail (other 80 %)"])
axes[0].set(ylabel="Recall@10 by book popularity"); axes[0].legend()
o2 = ["R1_popularity", "AR_best_rules", "B5_ials", "B3_ease", "B8_ltr_+modelA_features"]
b = axes[1].bar(["popularity", "tuned rules", "iALS", "EASE", "final"], full.loc[o2, "tbr_hit10"],
                color=[GREY, AQUA, BLUE, BLUE, viz.INK], width=0.6)
label_bars(axes[1], b, "{:.0%}", dx=0.01)
axes[1].set(ylabel="want-to-read hit rate @10", ylim=(0, 0.7))
plt.tight_layout(); save(fig, "24_who_it_works_for")
full.loc[o2, ["recall_head", "recall_torso", "recall_tail", "tbr_hit10", "coverage"]]''',
'''md:## Saved figures''',
'''sorted(p.name for p in OUT.glob("*.png"))''',
]


if __name__ == "__main__":
    nbf.write(nb(CELLS), HERE / "13_presentation_figures.ipynb")
    print("wrote", HERE / "13_presentation_figures.ipynb")
