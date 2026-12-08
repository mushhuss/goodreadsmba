"""Generate notebook 06 (run from the repo root), then execute it:

    python notebooks/_build_06_rule_measures.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/06_rule_measures_vs_tiered.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

CELLS = [
'''md:# Notebook 06: popularity-penalising rule scores vs the tiered ensemble

**Question.** The association-rule recommender ranks books by a rule score. Confidence favours popular books.
Which way of correcting that works best: a different **score** (lift, conviction, cosine, phi, chi-square), or
a different **list structure** (the tiered ensemble: a next-in-series slot plus fixed popular / mid / niche slots)?

**Setup (identical for every model).**
- Same rules: the selected configuration (`read` baskets, minimum support 0.001, single-book antecedents, max aggregation).
- Same readers: the validation readers of the 3 % user sample, on all three train/val seeds (≈ 4,250 readers each).
- Same input and exclusions: rules see the reader's liked history; nothing the reader has already read is recommended.
- Same list length: 10 slots; empty slots are filled with the most-read unread books.
- Target: the reader's hidden liked books (20 % hidden at random).

Code: `src/gmba/recommend/rules_rec.py` (scores), `src/gmba/recommend/tiered.py` (ensemble). Related pipeline stages: `x6` (scores) and `x7` (ensemble); phi and chi-square appear only in this notebook. Runs in about a minute after `python -m gmba --profile sample all`.''',

'''import sys, time
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from gmba import viz
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams["figure.dpi"] = 100
from gmba.config import load_config, META
from gmba.evaluate.stats import paired_bootstrap
from gmba.experiments import Lab, _zmax
from gmba.recommend.rules_rec import RulesRec
from gmba.recommend.tiered import TieredConviction, reader_histories, TIERS

cfg = load_config("sample")
lab = Lab(cfg)
sel = lab.selected()
VARIANT, K = sel["variant"], lab.k
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 180)
print(sel)''',

'''md:## 1. The rule scores

Every score is computed from four counts per rule X → Y: n_XY (baskets with both), n_X, n_Y and N (all baskets).

| Score | Formula | How it treats a popular consequent Y | Null-invariant? |
|---|---|---|---|
| confidence | n_XY / n_X | no correction: popular Y wins | yes |
| lift | conf / P(Y) | divides by popularity: the strongest penalty | no |
| conviction (Laplace) | log[(1 − P(Y)) / (1 − conf_s)], conf_s = (n_XY+1)/(n_X+2) | mild: ranks like conf − P(Y) | no |
| cosine | n_XY / √(n_X n_Y) | divides by √n_Y | **yes** |
| phi | (N n_XY − n_X n_Y) / √(n_X n_Y (N−n_X)(N−n_Y)) | correlation of the two 0/1 columns | no |
| chi-square | N · phi² (positive rules only) | same as phi, squared | no |

*Null-invariant* means baskets containing neither book do not change the score. Phi and chi-square depend on N;
for a fixed model N is the same for every candidate, so this matters for comparing datasets, not for ranking here.

**Phi vs chi-square.** Chi-square = N · phi², and N is constant, so with **max** aggregation (one best rule per book)
the two produce *identical* lists. They only differ under **sum** aggregation, where squaring makes strong rules
count for more. Both are shown with sum aggregation too. Chi-square ignores direction (a strong *negative*
association also has a large chi-square), so negatively associated rules are set to 0.

**The tiered ensemble** (`tiered + series`): slot 1 is the next book in the series the reader has read most of
(skipped if they rated the furthest book 1–2 stars); slots 2–4 popular, 5–7 mid, 8–10 niche, each filled by the
best smoothed-conviction picks, then sorted from most to least read. Tiers are tertiles of read counts over the
books the rules can recommend. `tiered` is the same without the series slot.''',

'''md:## 2. Run every model on the same readers''',

'''uw = pd.read_parquet(lab.P.processed / "user_work.parquet", columns=["user_id", "work_key", "is_read", "rating"])
wm = pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "title", "author_id"])

MODELS = [  # (name, measure, beta, agg, tiers, series)
    ("confidence", "conf", 0.0, "max", False, False),
    ("lift", "conf", 1.0, "max", False, False),
    ("conviction", "conviction", 0.0, "max", False, False),
    ("cosine", "cosine", 0.0, "max", False, False),
    ("phi", "phi", 0.0, "max", False, False),
    ("chi-square", "chi2", 0.0, "max", False, False),
    ("phi (sum)", "phi", 0.0, "sum", False, False),
    ("chi-square (sum)", "chi2", 0.0, "sum", False, False),
    ("tiered", "conviction", 0.0, "max", True, False),
    ("tiered + series", "conviction", 0.0, "max", True, True),
]

per_user, lists, context = [], {}, {}
for seed in cfg["seeds"]:
    t0 = time.time()
    c = lab.ctx(seed, VARIANT, sel["cap"])
    cat = c.catalog
    rules = lab.rules(seed, variant=VARIANT, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
    es = lab.es("val", seed)
    reads = np.asarray(lab.ctx(seed, "read", False).baskets.X.sum(axis=0)).ravel()
    fitted = {}
    models = {}
    for name, measure, beta, agg, tiers, series in MODELS:
        key = (measure, beta, agg)
        if key not in fitted:
            fitted[key] = RulesRec(rules, beta=beta, agg=agg, max_ante=sel["max_ante"], measure=measure).fit(c)
        models[name] = (TieredConviction(fitted[key], reads, tiers=tiers), series)
    tier = models["tiered"][0].tier                  # one popularity-tier definition for every model
    tail = (cat.pop_tier == "tail").to_numpy()
    nxt, readers = reader_histories(uw, wm, cat, es)
    for u, obs, hid, (read, shist) in zip(es.user_ids, es.observed, es.hidden, readers):
        spick = nxt.pick(shist, set(read.tolist()))
        for name, (m, series) in models.items():
            recs, info = m.recommend(obs, read, spick if series else -1, K)
            hit = np.isin(recs, hid)
            per_user.append({"seed": seed, "user_id": u, "model": name, "hit": float(hit.any()),
                             "hit_disc": float(hit[1:].any()), "recall": hit.sum() / min(K, len(hid)),
                             "tail_hits": int((hit & tail[recs]).sum()), "n_tail": int(tail[hid].sum()),
                             "pop_pct": float((1 - recs / len(cat)).mean()),
                             **{f"share_{t}": float((tier[recs] == i).mean()) for i, t in enumerate(TIERS)}})
            if seed == cfg["seeds"][0]:
                lists[(u, name)] = recs
    context[seed] = {"catalog": cat, "es": es, "readers": readers, "tier": tier, "reads": reads,
                     "cuts": models["tiered"][0].cuts, "n_recommendable": len(models["tiered"][0].recommendable)}
    print(f"seed {seed}: {len(es.user_ids)} readers, {time.time() - t0:.0f}s")
pu = pd.DataFrame(per_user)
order = [m[0] for m in MODELS]''',

'''md:## 3. Results

Averages over the three seeds. **hit@10**: share of readers with at least one hidden liked book in their 10.
**discovery hit**: the same for slots 2–10 only (for `tiered + series` this excludes the series slot; for every other
model it drops their best pick, so compare it only with care). **recall@10**: share of hidden liked books found
(out of at most 10). **tail recall**: recall on books in the bottom 80 % of the catalog by popularity.
**popularity percentile**: 1.0 = the most popular book. **niche share**: share of the 10 slots that are niche-tier books.''',

'''def summarise(d):
    return pd.Series({"hit@10": d.hit.mean(), "discovery hit": d.hit_disc.mean(), "recall@10": d.recall.mean(),
                      "tail recall": d.tail_hits.sum() / d.n_tail.sum(), "popularity pct": d.pop_pct.mean(),
                      "niche share": d.share_niche.mean()})

by_seed = pu.groupby(["model", "seed"]).apply(summarise)
cov = {name: len(np.unique(np.concatenate([v for (u, n), v in lists.items() if n == name]))) /
       len(context[cfg["seeds"][0]]["catalog"]) for name in order}
res = by_seed.groupby("model").mean().reindex(order)
res["coverage (seed 0)"] = pd.Series(cov)
c0 = context[cfg["seeds"][0]]
print(f"recommendable books (seed 0): {c0['n_recommendable']:,}; "
      f"popular >= {c0['cuts'][0]:.0f} readers, niche < {c0['cuts'][1]:.0f} readers")
res''',

'''md:### Accuracy vs reaching less popular books

Each dot is one model (average over the seeds). Up = more accurate; right = more hidden long-tail books found.
Phi and chi-square give identical lists under max aggregation, so they share a dot.''',

'''SHOW = ["confidence", "lift", "conviction", "cosine", "phi", "tiered", "tiered + series"]
COL = {n: viz.SERIES[i] for i, n in enumerate(SHOW)}
LABEL = {"phi": "phi = chi-square"}
OFF = {"conviction": (8, 3, "left"), "confidence": (8, -12, "left"), "cosine": (-9, 7, "right"),
       "phi": (8, -14, "left"), "tiered": (6, 7, "left"), "tiered + series": (8, -13, "left"), "lift": (-9, 7, "right")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (x, xlab) in zip(axes, [("tail recall", "tail recall (bottom 80 % of catalog)"),
                                 ("popularity pct", "average popularity percentile of the list (1 = most popular)")]):
    for n in SHOW:
        sd = by_seed.loc[n]
        ax.errorbar(res.loc[n, x], res.loc[n, "recall@10"], xerr=[[res.loc[n, x] - sd[x].min()], [sd[x].max() - res.loc[n, x]]],
                    yerr=[[res.loc[n, "recall@10"] - sd["recall@10"].min()], [sd["recall@10"].max() - res.loc[n, "recall@10"]]],
                    fmt="o", ms=8, color=COL[n], mec=viz.SURFACE, mew=1.5, elinewidth=1.5, capsize=0)
        dx, dy, ha = OFF[n]
        ax.annotate(LABEL.get(n, n), (res.loc[n, x], res.loc[n, "recall@10"]), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=9, color=viz.INK)
    ax.set_xlabel(xlab)
axes[0].set_ylabel("recall@10")
axes[0].set_title("Accuracy vs long-tail recall")
axes[1].set_title("Accuracy vs popularity of the list")
axes[1].invert_xaxis()
fig.text(0.5, -0.04, "error bars: range over the 3 seeds", ha="center", fontsize=9, color=viz.INK2)
plt.show()''',

'''md:### What each model actually recommends

Share of the 10 slots that go to popular, mid and niche books (tiers defined on the books the rules can recommend).''',

'''shares = pu.groupby("model")[[f"share_{t}" for t in TIERS]].mean().reindex(order[::-1])
fig, ax = plt.subplots(figsize=(9, 4.4))
ramp = plt.get_cmap("Blues")([0.85, 0.55, 0.3])
left = np.zeros(len(shares))
for i, t in enumerate(TIERS):
    v = shares[f"share_{t}"].to_numpy()
    ax.barh(shares.index, v, left=left, color=ramp[i], edgecolor=viz.SURFACE, linewidth=2, label=t, height=0.7)
    for y, (l, w) in enumerate(zip(left, v)):
        if w > 0.08:
            ax.text(l + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if i == 0 else viz.INK)
    left += v
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.grid(axis="y", visible=False)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), title="popularity tier of recommended books")
ax.set_title("Where the 10 slots go")
plt.show()''',

'''md:### Is the difference real? Paired comparison with the tiered ensemble

For each model: its score minus `tiered + series`, on the same readers. 95 % paired bootstrap interval over readers
(1,000 resamples), one line per seed. Left of the dashed line = worse than the ensemble.''',

'''def boot_tail(a, b, n_boot, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    dh = (a.tail_hits.to_numpy() - b.tail_hits.to_numpy())
    nt = a.n_tail.to_numpy()
    bs = dh[idx].sum(1) / nt[idx].sum(1)
    return dh.sum() / nt.sum(), *np.percentile(bs, [2.5, 97.5])

REF = "tiered + series"
rows = []
for seed in cfg["seeds"]:
    ref = pu[(pu.seed == seed) & (pu.model == REF)].reset_index(drop=True)
    for n in order:
        if n == REF:
            continue
        d = pu[(pu.seed == seed) & (pu.model == n)].reset_index(drop=True)
        r = {"seed": seed, "model": n}
        for col in ("hit", "recall"):
            b = paired_bootstrap(d[col].to_numpy(), ref[col].to_numpy(), 1000, seed)
            r[col], r[col + "_lo"], r[col + "_hi"] = b["diff"], b["ci_lo"], b["ci_hi"]
        r["tail"], r["tail_lo"], r["tail_hi"] = boot_tail(d, ref, 1000, seed)
        rows.append(r)
cmp_ = pd.DataFrame(rows)

FOREST = [n for n in SHOW if n != REF]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, (col, title) in zip(axes, [("hit", "Δ hit@10"), ("recall", "Δ recall@10"), ("tail", "Δ tail recall")]):
    ax.axvline(0, color=viz.INK2, lw=1, ls="--")
    for y, n in enumerate(FOREST[::-1]):
        for j, (_, r) in enumerate(cmp_[cmp_.model == n].sort_values("seed").iterrows()):
            yy = y + (1 - j) * 0.2
            ax.hlines(yy, r[col + "_lo"], r[col + "_hi"], color=COL[n], lw=2)
            ax.plot(r[col], yy, "o", ms=6, color=COL[n], mec=viz.SURFACE, mew=1.5)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(FOREST)), [LABEL.get(n, n) for n in FOREST[::-1]])
fig.suptitle("Each model minus the tiered ensemble (tiered + series): 95 % paired bootstrap CI, one line per seed",
             fontsize=11, color=viz.INK2, y=1.04)
plt.show()
cmp_.groupby("model")[["hit", "recall", "tail"]].mean().reindex(FOREST)''',

'''md:## 4. One reader, side by side

The first validation reader (seed 0) with 6–12 liked books who gets a series pick and whose five lists all differ.
Not chosen for having hits. Each cell: title, then the book's popularity tier.''',

'''c0 = context[cfg["seeds"][0]]
cat0, es0 = c0["catalog"], c0["es"]
titles = cat0.set_index("item_idx").title.str.slice(0, 44)
SIDE = ["tiered + series", "conviction", "lift", "cosine", "phi"]
for u, obs, hid in zip(es0.user_ids, es0.observed, es0.hidden):
    has_series = lists[(u, "tiered + series")][0] not in set(lists[(u, "tiered")].tolist())
    if 6 <= len(obs) <= 12 and has_series and len({tuple(lists[(u, n)]) for n in SIDE}) == len(SIDE):
        break
print("History (liked):", "; ".join(titles[i] for i in obs))
hidden = set(hid.tolist())
tbl = pd.DataFrame({n: [f"{'✓ ' if i in hidden else ''}{titles[i]} [{TIERS[c0['tier'][i]]}]" for i in lists[(u, n)]]
                    for n in SIDE}, index=range(1, K + 1))
print("✓ = one of this reader's hidden liked books")
pd.set_option("display.max_colwidth", 80)
tbl''',

'''md:## 5. Findings

Numbers are 3-seed averages on validation readers (3 % sample).

1. **Changing the score moves along one trade-off curve.** Confidence and conviction are the most accurate
   (recall@10 0.339 / 0.351) and fill about 90 % of slots with popular books. Cosine and phi give up about
   6 points of recall for about 60 % more long-tail recall (0.037 / 0.038 vs 0.023). Lift goes furthest: the
   most long-tail recall (0.081) but recall falls to 0.119 and only 44 % of readers get any hit.

2. **The tiered ensemble beats that curve.** `tiered` has the same recall as cosine and phi (0.285 vs 0.286 / 0.285)
   but 1.4–1.5× their long-tail recall (0.054), a higher hit rate (0.733 vs 0.695 / 0.691), a quarter of its slots
   on niche books (vs 7–9 %) and wider catalog coverage. Fixing *how many* slots each popularity tier gets loses
   less accuracy than penalising popularity *inside* the score, which pushes popular hits out of the top 10.

3. **Conviction is the most accurate single score**, slightly above confidence, but it barely changes what is
   recommended (90 % popular slots). It is an accuracy improvement, not a popularity fix.

4. **Phi and chi-square give identical lists under max aggregation**, as expected (chi-square = N · phi²).
   Phi also behaves almost exactly like cosine: when N is much larger than n_X and n_Y,
   phi ≈ (n_XY − n_X n_Y / N) / √(n_X n_Y) ≈ cosine. Under **sum** aggregation both swing back to popular books
   (88–95 % popular slots), because popular books collect many weak rules; chi-square (sum) is the more accurate of
   the two because squaring lets the strongest rule dominate, which is closer to max.

5. **The series slot is a product choice, not an accuracy gain.** Compared with `tiered`, adding it lowers recall
   (0.285 → 0.266) and hit rate slightly, and raises long-tail recall a little. The rule picks in slots 2–10 still
   reach a discovery hit rate of 0.705.

**Caveats.** Sample profile only (no full-data run); the hold-out hides 20 % of liked books at random, because the
data has no timestamps; popularity tiers are defined on the books the rules can recommend, not the whole catalog.''',
]


def build() -> None:
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "gmba", "display_name": "Python (gmba)", "language": "python"}
    n.metadata["language_info"] = {"name": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
               for c in CELLS]
    nbf.write(n, HERE / "06_rule_measures_vs_tiered.ipynb")


if __name__ == "__main__":
    build()
