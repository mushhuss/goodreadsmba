"""Experiments X0-X5, interpretability analysis and the single final test run.

Selection rule (declared before running): every choice is made on VALIDATION
Recall@10 with popularity backfill. Ties go to the simpler or cheaper option.
Choices are written to <reports>/selected.json and read by later experiments.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import viz
from .catalog import load_catalog
from .config import ROOT
from .evaluate.runner import EvalSet, evaluate
from .evaluate.stats import bootstrap_mean, paired_bootstrap
from .mining.fim_backend import itemset_signature, run_mining
from .mining.rules import generate_rules
from .recommend.base import FitContext
from .recommend.baselines import PopularityRec, RandomRec
from .recommend.cooccur import CooccurRec
from .recommend.rerank import GenreMMR, Hybrid, SeriesFilter, series_matrix
from .recommend.rules_rec import RulesRec
from .split import load_holdout
from .transactions import build_baskets

plt = viz.plt
K = "recall@10"


class Lab:
    """Caches baskets, eval sets and mined itemsets across experiments."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.P = cfg["paths"]
        self._ctx, self._es, self._rules = {}, {}, {}
        self.k = cfg["eval"]["k"]

    # -- data --------------------------------------------------------------------
    def ctx(self, seed: int = 0, variant: str = "pos", cap: bool = False) -> FitContext:
        key = (seed, variant, cap)
        if key not in self._ctx:
            self._ctx[key] = FitContext(build_baskets(self.cfg, seed, variant, cap),
                                        load_catalog(self.cfg, seed), self.cfg, seed)
        return self._ctx[key]

    def es(self, name: str, seed: int = 0) -> EvalSet:
        key = (name, seed)
        if key not in self._es:
            mx = self.cfg["eval"]["max_users"] if name == "val" else None
            self._es[key] = EvalSet.from_holdout(load_holdout(self.cfg, name, seed), mx)
        return self._es[key]

    # -- mining --------------------------------------------------------------------
    def mine(self, seed, variant, cap, s, zmax, algo="fpgrowth", frac=1.0) -> dict:
        ctx = self.ctx(seed, variant, cap)
        X = ctx.baskets.X
        tag = f"s{seed}_{variant}_cap{int(cap)}_f{frac}"
        if frac < 1.0:
            rows = np.sort(np.random.default_rng(7000).choice(X.shape[0], int(frac * X.shape[0]), replace=False))
            X = X[rows]
        return run_mining(X, algo, s, zmax, self.P.runs / "mining" / tag, self.cfg["mining"]["timeout_s"])

    def rules(self, seed=0, variant="pos", cap=False, s=None, zmax=3) -> pd.DataFrame | None:
        s = s if s is not None else self.cfg["mining"]["default_support"]
        key = (seed, variant, cap, s, zmax)
        if key not in self._rules:
            tag = f"s{seed}_{variant}_cap{int(cap)}_f1.0"
            path = self.P.runs / "mining" / tag / f"itemsets_fpgrowth_s{s}_z{zmax}.parquet"
            if not path.exists():
                rec = self.mine(seed, variant, cap, s, zmax)
                if rec["status"] != "ok":
                    self._rules[key] = None
                    return None
            ctx = self.ctx(seed, variant, cap)
            self._rules[key] = generate_rules(pd.read_parquet(path), ctx.baskets.n, ctx.n_items,
                                              self.cfg["mining"]["min_conf"])
        return self._rules[key]

    # -- evaluation ---------------------------------------------------------------------
    def run(self, rec, seed=0, splits=("val",), **tags) -> list[dict]:
        out = []
        for split in splits:
            res = evaluate(rec, self.es(split, seed), self.ctx(seed).catalog, self.k)
            for lists, (summary, _) in res.items():
                out.append({**tags, "seed": seed, "split": split, **summary})
        return out

    # -- bookkeeping ------------------------------------------------------------------
    def save(self, name: str, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df.to_csv(self.P.reports / f"{name}.csv", index=False)
        return df

    def selected(self) -> dict:
        p = self.P.reports / "selected.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def select(self, **kw) -> dict:
        sel = {**self.selected(), **kw}
        (self.P.reports / "selected.json").write_text(json.dumps(sel, indent=2))
        return sel


def _support_axis(ax, supports) -> None:
    ticks = sorted(x * 100 for x in supports)
    ax.set_xticks(ticks, [f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    ax.invert_xaxis()


def _best(df: pd.DataFrame, where: dict | None = None) -> pd.Series:
    d = df[(df.split == "val") & (df.lists == "backfill")]
    for k, v in (where or {}).items():
        d = d[d[k] == v]
    return d.sort_values(K, ascending=False, kind="stable").iloc[0]


# ======================================================================================
def x0_baselines(lab: Lab) -> pd.DataFrame:
    """Baselines 1-3 (+ co-occurrence), train vs val, across 3 train/val splits."""
    rows = []
    for seed in lab.cfg["seeds"]:
        c = lab.ctx(seed)
        rules = lab.rules(seed, s=lab.cfg["mining"]["default_support"], zmax=2)
        models = [RandomRec().fit(c), PopularityRec().fit(c),
                  RulesRec(rules, max_ante=1, name="V1_rules_conf_a1").fit(c),
                  CooccurRec(lab.cfg["cooccur"]["topk_neighbors"]).fit(c)]
        for m in models:
            rows += lab.run(m, seed, splits=("trainsample", "val"))
    df = lab.save("x0_baselines", rows)
    agg = (df.groupby(["model", "lists", "split"])[[K, "precision@10", "hit@10", "ndcg@10", "availability_full", "coverage"]]
             .agg(["mean", "std"]).round(4))
    agg.to_csv(lab.P.reports / "x0_baselines_summary.csv")
    d = df[df.lists == "pure"].groupby(["model", "split"])[K].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    order = ["R0_random", "R1_popularity", "V1_rules_conf_a1", "R2_cooccur"]
    x = np.arange(len(order))
    for j, (split, lab_) in enumerate((("trainsample", "train users (seen in mining)"), ("val", "validation users"))):
        dd = d[d.split == split].set_index("model").reindex(order)
        ax.bar(x + (j - 0.5) * 0.36, dd["mean"], 0.34, yerr=dd["std"], label=lab_, color=viz.SERIES[j],
               error_kw={"ecolor": viz.INK2, "lw": 1})
    ax.set_xticks(x, ["Random", "Popularity", "Rules v1\n(1-book antecedent)", "Item co-occurrence"])
    ax.set(title="Baselines: Recall@10, train vs validation (mean ± sd over 3 splits)", ylabel="Recall@10")
    ax.legend()
    viz.save(fig, lab.P.figures / "x0_baselines.png")
    return df


def x1_feasibility(lab: Lab) -> pd.DataFrame:
    """[E] Apriori vs FP-Growth vs Eclat: runtime / peak memory / identical output."""
    mc = lab.cfg["mining"]
    rows = []
    for cap in (False, True):
        for zmax in (2, 3):
            for algo in mc["algos"]:
                for s in sorted(mc["supports"], reverse=True):
                    rec = lab.mine(0, "pos", cap, s, zmax, algo)
                    rows.append({**rec, "cap": cap, "frac": 1.0})
                    if rec["status"] != "ok":
                        break       # lower supports only get harder
    for algo in ("apriori", "fpgrowth", "eclat"):
        for f in mc["sampling_fracs"]:
            rec = lab.mine(0, "pos", False, mc["default_support"], 3, algo, frac=f)
            rows.append({**rec, "cap": False, "frac": f})
    df = pd.DataFrame(rows)
    # identical-output check: every finished algorithm vs FP-Growth at the same setting
    sig = {}
    for i, r in df[df.status == "ok"].iterrows():
        sig[i] = itemset_signature(pd.read_parquet(r.itemsets_path))
    df["signature"] = pd.Series(sig)
    ref = df[df.algo == "fpgrowth"].set_index(["cap", "zmax", "s_rel", "frac"]).signature
    ref = ref[~ref.index.duplicated()]
    df["identical_to_fpgrowth"] = [
        (r.signature == ref.get((r.cap, r.zmax, r.s_rel, r.frac))) if isinstance(r.signature, str) else np.nan
        for r in df.itertuples()]
    df = df.drop(columns=["itemsets_path"])
    lab.save("x1_feasibility", df.to_dict("records"))

    full = df[(df.frac == 1.0) & (df.status == "ok") & (~df.cap)].drop_duplicates(["algo", "zmax", "s_rel"])
    for metric, ylab, fname in (("seconds", "mining time (s, log)", "x1_runtime.png"),
                                ("peak_rss_mb", "peak memory (MB, log)", "x1_memory.png")):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, zmax in zip(axes, (2, 3)):
            for j, algo in enumerate(mc["algos"]):
                d = full[(full.algo == algo) & (full.zmax == zmax)].sort_values("s_rel")
                ax.loglog(d.s_rel * 100, d[metric], marker="o", label=algo, color=viz.SERIES[j])
            _support_axis(ax, mc["supports"])
            ax.set(title=f"itemsets up to {zmax} books", xlabel="min support (% of baskets, log)")
        axes[0].set_ylabel(ylab)
        axes[0].legend()
        fig.suptitle("Mining cost grows as support falls (no basket cap)", color=viz.INK, fontweight="bold", y=1.04)
        viz.save(fig, lab.P.figures / fname)
    samp = df[(df.frac < 1.0) | ((df.frac == 1.0) & (df.s_rel == mc["default_support"]) & (df.zmax == 3) & (~df.cap))]
    samp = samp[samp.status == "ok"].drop_duplicates(["algo", "frac"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for j, algo in enumerate(mc["algos"]):
        d = samp[samp.algo == algo].sort_values("n_baskets")
        ax.plot(d.n_baskets / 1e3, d.seconds, marker="o", label=algo, color=viz.SERIES[j])
    ax.set(title=f"Scaling with number of baskets (support {mc['default_support']:.1%}, ≤3 books)",
           xlabel="baskets (thousands)", ylabel="mining time (s)")
    ax.legend()
    viz.save(fig, lab.P.figures / "x1_scaling.png")
    return df


def x2_support(lab: Lab) -> pd.DataFrame:
    """[Q+E] min-support sweep for AR-conf: accuracy, availability, rules, overfitting gap."""
    rows = []
    feas = pd.read_csv(lab.P.reports / "x1_feasibility.csv")
    for cap in (False, True):
        for s in sorted(lab.cfg["mining"]["supports"], reverse=True):
            ok = feas[(feas.algo == "fpgrowth") & (feas.cap == cap) & (feas.zmax == 3) & (feas.s_rel == s) & (feas.frac == 1.0)]
            if ok.empty or ok.iloc[0].status != "ok":
                continue
            rules = lab.rules(0, cap=cap, s=s, zmax=3)
            c = lab.ctx(0, cap=cap)
            m = RulesRec(rules, name="AR_conf").fit(c)
            for r in lab.run(m, 0, splits=("trainsample", "val")):
                rows.append({**r, "cap": cap, "s_rel": s, "n_rules": len(rules),
                             "n_rules_2ante": int((rules.ante2 >= 0).sum()),
                             "mining_seconds": float(ok.iloc[0].seconds)})
    df = lab.save("x2_support", rows)
    best = _best(df)
    lab.select(support=float(best.s_rel), cap=bool(best.cap))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for j, (split, lists, label) in enumerate((("val", "pure", "val, rules only"), ("val", "backfill", "val, + popularity backfill"),
                                               ("trainsample", "pure", "train users, rules only"))):
        d = df[(df.split == split) & (df.lists == lists) & (~df.cap)].sort_values("s_rel")
        axes[0].semilogx(d.s_rel * 100, d[K], marker="o", label=label, color=viz.SERIES[j])
    _support_axis(axes[0], lab.cfg["mining"]["supports"])
    axes[0].set(title="Recall@10 vs min support", xlabel="min support (%, log)", ylabel="Recall@10")
    axes[0].legend()
    d = df[(df.split == "val") & (df.lists == "pure") & (~df.cap)].sort_values("s_rel")
    axes[1].semilogx(d.s_rel * 100, d.availability_full * 100, marker="o", color=viz.SERIES[0], label="10 rule-based recs")
    axes[1].semilogx(d.s_rel * 100, d.availability_any * 100, marker="o", color=viz.SERIES[1], label="≥1 rule-based rec")
    _support_axis(axes[1], lab.cfg["mining"]["supports"])
    axes[1].set(title="Availability: users the rules can serve", xlabel="min support (%, log)", ylabel="% of val users")
    axes[1].legend()
    viz.save(fig, lab.P.figures / "x2_support.png")
    return df


def x3_ranking(lab: Lab) -> pd.DataFrame:
    """[Q+I] confidence -> lift continuum (beta), max vs sum aggregation, 1 vs <=2-book antecedents."""
    sel = lab.selected()
    c = lab.ctx(0, cap=sel["cap"])
    rules = lab.rules(0, cap=sel["cap"], s=sel["support"])
    rows = []
    for beta in lab.cfg["ranking"]["betas"]:
        for agg in ("max", "sum"):
            for ante in (1, 2):
                m = RulesRec(rules, beta=beta, agg=agg, max_ante=ante).fit(c)
                rows += lab.run(m, 0, beta=beta, agg=agg, max_ante=ante)
    df = lab.save("x3_ranking", rows)
    best = _best(df)
    lab.select(beta=float(best["beta"]), agg=str(best["agg"]), max_ante=int(best["max_ante"]))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    j = 0
    for agg in ("max", "sum"):
        for ante in (1, 2):
            d = df[(df.split == "val") & (df.lists == "backfill") & (df.agg == agg) & (df.max_ante == ante)].sort_values("beta")
            lbl = f"{agg}, {'1-book' if ante == 1 else '≤2-book'} antecedents"
            axes[0].plot(d.beta, d[K], marker="o", label=lbl, color=viz.SERIES[j])
            axes[1].plot(d.beta, d.rec_pop_percentile * 100, marker="o", label=lbl, color=viz.SERIES[j])
            j += 1
    axes[0].set(title="Accuracy: confidence (β=0) → lift (β=1)", xlabel="β (popularity penalty)", ylabel="Recall@10")
    axes[1].set(title="Novelty: popularity of recommended books", xlabel="β (popularity penalty)",
                ylabel="mean popularity percentile")
    axes[0].legend(fontsize=8)
    viz.save(fig, lab.P.figures / "x3_ranking.png")
    return df


def _zmax(sel: dict) -> int:
    # X3 chooses the antecedent size; a 1-book antecedent only needs pairs, which yields
    # identical rules at a fraction of the memory of mining triples.
    return int(sel.get("max_ante", 2)) + 1


def _ar(lab: Lab, sel: dict, c: FitContext, variant: str | None = None, seed: int = 0) -> RulesRec:
    rules = lab.rules(seed, variant=variant or sel.get("variant", "pos"), cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
    return RulesRec(rules, beta=sel["beta"], agg=sel["agg"], max_ante=sel["max_ante"], name="AR_best").fit(c)


def x4_baskets(lab: Lab) -> pd.DataFrame:
    """[Q+I] What counts as a basket: all read / rating>=4 / 5-star / above the user's own mean."""
    sel = lab.selected()
    rows = []
    for variant in ("read", "pos", "five", "rel"):
        cv = lab.ctx(0, variant, sel["cap"])
        rules = lab.rules(0, variant=variant, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
        if rules is None:
            continue
        m = RulesRec(rules, beta=sel["beta"], agg=sel["agg"], max_ante=sel["max_ante"], name=f"AR_{variant}").fit(cv)
        for r in lab.run(m, 0, variant=variant):
            rows.append({**r, "n_baskets": cv.baskets.n, "n_rules": len(rules),
                         "mean_basket": float(cv.baskets.X.nnz / cv.baskets.n)})
    df = lab.save("x4_baskets", rows)
    lab.select(variant=str(_best(df).variant))
    d = df[(df.split == "val")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names = {"read": "all read", "pos": "rating ≥ 4", "five": "5 stars", "rel": "≥ 4 and ≥ user mean"}
    x = np.arange(len(d.variant.unique()))
    for j, lists in enumerate(("pure", "backfill")):
        dd = d[d.lists == lists].set_index("variant").reindex([v for v in names if v in set(d.variant)])
        ax.bar(x + (j - 0.5) * 0.36, dd[K], 0.34, label="rules only" if lists == "pure" else "+ popularity backfill",
               color=viz.SERIES[j])
    ax.set_xticks(x, [names[v] for v in names if v in set(d.variant)])
    ax.set(title="Basket definition used for mining (val Recall@10)", ylabel="Recall@10")
    ax.legend()
    viz.save(fig, lab.P.figures / "x4_baskets.png")
    return df


def x5_series_diversity_hybrid(lab: Lab) -> pd.DataFrame:
    """[I+Q] series filtering, genre diversification, hybrid ensemble, robustness over seeds."""
    sel = lab.selected()
    c = lab.ctx(0, sel.get("variant", "pos"), sel["cap"])
    c0 = lab.ctx(0)
    ar = _ar(lab, sel, c)
    pop, co = PopularityRec().fit(c0), CooccurRec(lab.cfg["cooccur"]["topk_neighbors"]).fit(c0)
    rows = []
    for m in (ar, SeriesFilter(ar).fit(c), co, SeriesFilter(co).fit(c0), pop, SeriesFilter(pop).fit(c0)):
        rows += lab.run(m, 0, block="series")
    for lam in lab.cfg["mmr"]["lams"]:
        rows += lab.run(GenreMMR(ar, lam=lam).fit(c), 0, block="mmr", lam=lam)
    for wc in lab.cfg["hybrid"]["w_cooccur"]:
        for wp in lab.cfg["hybrid"]["w_pop"]:
            h = Hybrid([(ar, 1.0), (co, wc), (pop, wp)], name=f"hybrid_co{wc}_pop{wp}").fit(c)
            rows += lab.run(h, 0, block="hybrid", w_cooccur=wc, w_pop=wp)
    df = pd.DataFrame(rows)
    hb = _best(df, {"block": "hybrid"})
    lab.select(w_cooccur=float(hb.w_cooccur), w_pop=float(hb.w_pop))
    # robustness of the chosen AR and hybrid over the other train/val splits
    for seed in lab.cfg["seeds"][1:]:
        cs, cs0 = lab.ctx(seed, sel.get("variant", "pos"), sel["cap"]), lab.ctx(seed)
        ars = _ar(lab, sel, cs, seed=seed)
        hs = Hybrid([(ars, 1.0), (CooccurRec(lab.cfg["cooccur"]["topk_neighbors"]).fit(cs0), hb.w_cooccur),
                     (PopularityRec().fit(cs0), hb.w_pop)], name=hb.model).fit(cs)
        for m in (ars, hs):
            rows += lab.run(m, seed, block="robustness")
    df = lab.save("x5_series_diversity_hybrid", rows)
    d = df[(df.block == "series") & (df.split == "val") & (df.lists == "backfill")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    labels = [n.replace("+series", "\n+ series filter") for n in d.model]
    axes[0].barh(labels, d[K], color=viz.SERIES[0], height=0.6)
    axes[0].set(title="Accuracy (val Recall@10)", xlabel="Recall@10")
    axes[1].barh(labels, d.series_obvious * 100, color=viz.SERIES[1], height=0.6)
    axes[1].set(title="Obviousness: recs in a series the user reads", xlabel="% of recommendations")
    axes[1].set_yticklabels([])
    viz.save(fig, lab.P.figures / "x5_series.png")
    return df


MEASURE_RUNS = [  # (label, measure, beta)
    ("confidence", "conf", 0.0), ("lift", "conf", 1.0),
    ("conviction", "conviction", 0.0), ("cosine", "cosine", 0.0), ("jaccard", "jaccard", 0.0)]


def x6_measures(lab: Lab) -> pd.DataFrame:
    """[Q+I] Popularity-penalising interestingness measures as the rule score.

    The rules are the selected configuration (X2-X4); only the per-rule ranking score changes.
    confidence (no penalty) and lift (beta = 1, the strongest penalty) bracket conviction, cosine and Jaccard.
    This is a reported comparison: selected.json is not changed, so later stages are unaffected.
    """
    sel = lab.selected()
    variant = sel.get("variant", "pos")
    c = lab.ctx(0, variant, sel["cap"])
    rules = lab.rules(0, variant=variant, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
    rows = []
    for label, measure, beta in MEASURE_RUNS:
        for agg in ("max", "sum"):
            m = RulesRec(rules, beta=beta, agg=agg, max_ante=sel["max_ante"], measure=measure,
                         name=f"AR_{label}_{agg}").fit(c)
            rows += lab.run(m, 0, measure=label, agg=agg)
    df = lab.save("x6_measures", rows)
    d = df[(df.split == "val") & (df.lists == "backfill")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (x, xlab) in zip(axes, (("rec_pop_percentile", "mean popularity percentile of recommendations"),
                                    ("recall_tail", "Recall on tail books (bottom 80 % of catalog)"))):
        for j, (label, _, _) in enumerate(MEASURE_RUNS):
            for agg, marker in (("max", "o"), ("sum", "s")):
                p = d[(d.measure == label) & (d["agg"] == agg)]  # d.agg is DataFrame.agg, not the column
                ax.scatter(p[x], p[K], color=viz.SERIES[j], marker=marker, s=40,
                           label=f"{label} ({agg})")
        ax.set(xlabel=xlab)
    axes[0].set(ylabel="Recall@10", title="Accuracy vs popularity of the list")
    axes[1].set(title="Accuracy vs long-tail recall")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, ncol=5, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), frameon=False)  # below the axes: both panels are crowded at the top
    viz.save(fig, lab.P.figures / "x6_measures.png")
    return df


X7_VARIANTS = [("conviction", False, False), ("conviction+series", False, True),
               ("tiered", True, False), ("tiered+series", True, True)]   # (name, tier quotas, series slot)


def x7_tiered(lab: Lab) -> pd.DataFrame:
    """[Q+N] Tiered ensemble (recommend/tiered.py): series slot + popular/mid/niche quotas by conviction.

    A 2x2 design separates the two ideas: tier quotas on/off x series slot on/off, on the same readers.
    Rules get the usual observed (liked) history. The series slot and the "already read" exclusion use the
    reader's full read history with ratings, minus the hidden books, as the recommend CLI would.
    hit@10 counts a hit anywhere in the list; discovery hit counts slots 2-10 only, so the series slot
    can't hide how the rule picks do. A series hit is a "gap fill" when the reader also read a later book
    of that series (hidden at random): a time-ordered split could not produce that hit.
    Reported comparison: selected.json is not changed.
    """
    from .config import META
    from .recommend.tiered import TieredConviction, reader_histories
    sel = lab.selected()
    variant = sel.get("variant", "pos")
    uw = pd.read_parquet(lab.P.processed / "user_work.parquet", columns=["user_id", "work_key", "is_read", "rating"])
    uw = uw[uw.is_read == 1]
    wm = pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "title", "author_id"])
    summary = []
    for seed in lab.cfg["seeds"]:
        c = lab.ctx(seed, variant, sel["cap"])
        cat = c.catalog
        rules = lab.rules(seed, variant=variant, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
        es = lab.es("val", seed)
        reads = np.asarray(lab.ctx(seed, "read", False).baskets.X.sum(axis=0)).ravel()   # train readers per book
        base = RulesRec(rules, agg="max", max_ante=sel["max_ante"], measure="conviction").fit(c)
        models = {False: TieredConviction(base, reads, tiers=False), True: TieredConviction(base, reads, tiers=True)}
        nxt, readers = reader_histories(uw, wm, cat, es)
        tail = (cat.pop_tier == "tail").to_numpy()
        rows = []
        for obs, hid, (read, series_hist) in zip(es.observed, es.hidden, readers):
            spick = nxt.pick(series_hist, set(read.tolist()))
            hid_set = set(hid.tolist())
            for name, tiers, series in X7_VARIANTS:
                pick = spick if series else -1
                recs, info = models[tiers].recommend(obs, read, pick, lab.k)
                inl = np.isin(recs, hid)
                gap = (pick >= 0 and pick in hid_set and any(
                    nxt.item_sid.get(h) == nxt.item_sid[pick] and nxt.item_pos[h] > nxt.item_pos[pick] for h in hid))
                rows.append({"variant": name, "hits": int(inl.sum()), "hit": float(inl.any()),
                             "hit_disc": float(inl[1:].any()), "recall": inl.sum() / min(lab.k, len(hid)),
                             "has_series": pick >= 0, "series_hit": pick >= 0 and pick in hid_set,
                             "series_gap": bool(gap), "tail_hits": int((inl & tail[recs]).sum()),
                             "n_tail": int(tail[hid].sum()), "pop_pct": float((1 - recs / len(cat)).mean()),
                             "tier_short": info["tier_short"] > 0, "backfill": info["backfill"] > 0,
                             "recs": recs})
        pu = pd.DataFrame(rows)
        base_pu = pu[pu.variant == "conviction"]
        for name, tiers, series in X7_VARIANTS:
            d = pu[pu.variant == name]
            hs = d[d.has_series]
            r = {"seed": seed, "variant": name, "n_users": len(d),
                 "hit@10": d.hit.mean(), "discovery_hit@2-10": d.hit_disc.mean(), "recall@10": d.recall.mean(),
                 "tail_recall": d.tail_hits.sum() / d.n_tail.sum(), "rec_pop_percentile": d.pop_pct.mean(),
                 "coverage": len(np.unique(np.concatenate(d.recs.to_list()))) / len(cat),
                 "series_share": d.has_series.mean() if series else np.nan,
                 "series_slot_hit": hs.series_hit.mean() if series and len(hs) else np.nan,
                 "series_gap_share": (hs.series_gap.sum() / hs.series_hit.sum()) if series and hs.series_hit.sum() else np.nan,
                 "tier_short_share": d.tier_short.mean() if tiers else np.nan,
                 "backfill_share": d.backfill.mean(),
                 "n_recommendable": len(models[True].recommendable),
                 "cut_popular_reads": models[True].cuts[0], "cut_niche_reads": models[True].cuts[1]}
            if name != "conviction":
                for col, out in (("hit", "hit@10"), ("hit_disc", "discovery_hit@2-10")):
                    b = paired_bootstrap(d[col].to_numpy(), base_pu[col].to_numpy(), lab.cfg["eval"]["bootstrap"], seed)
                    r[f"d_{out}"], r[f"d_{out}_lo"], r[f"d_{out}_hi"] = b["diff"], b["ci_lo"], b["ci_hi"]
            summary.append(r)
    return lab.save("x7_tiered", summary)


def interpretability(lab: Lab) -> dict:
    """[I] What do the rules say? top rules, series-internal and cross-genre shares, genre flow."""
    sel = lab.selected()
    c = lab.ctx(0, sel.get("variant", "pos"), sel["cap"])
    rules = lab.rules(0, variant=sel.get("variant", "pos"), cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
    cat = c.catalog
    Z = series_matrix(cat)
    genre = cat.primary_genre.to_numpy()
    title = (cat.title.fillna("?").str.slice(0, 45)).to_numpy()
    a1, a2, cs = rules.ante1.to_numpy(), rules.ante2.to_numpy(), rules.cons.to_numpy()
    shares = np.asarray((Z[a1].multiply(Z[cs])).sum(axis=1)).ravel() > 0
    m2 = a2 >= 0
    shares[m2] |= np.asarray((Z[a2[m2]].multiply(Z[cs[m2]])).sum(axis=1)).ravel() > 0
    rules = rules.assign(series_internal=shares, cross_genre=(genre[a1] != genre[cs]) & (~m2 | (genre[a2.clip(0)] != genre[cs])))
    out = {"n_rules": len(rules), "series_internal_share": float(rules.series_internal.mean()),
           "cross_genre_share": float(rules.cross_genre.mean()),
           "series_internal_share_top1000_conf": float(rules.nlargest(1000, "confidence").series_internal.mean()),
           "median_lift": float(rules.lift.median())}

    def fmt(df):
        lines = ["| antecedent | → consequent | conf | lift | support | same series |", "|---|---|---|---|---|---|"]
        for r in df.itertuples():
            ante = title[r.ante1] + (f" + {title[r.ante2]}" if r.ante2 >= 0 else "")
            lines.append(f"| {ante} | {title[r.cons]} | {r.confidence:.2f} | {r.lift:.1f} | {r.support:.4f} | "
                         f"{'yes' if r.series_internal else 'no'} |")
        return "\n".join(lines)

    md = ["## Top rules by confidence", fmt(rules.nlargest(15, "confidence")),
          "\n## Top rules by lift", fmt(rules.nlargest(15, "lift")),
          "\n## Top cross-genre, non-series rules by lift (confidence ≥ 0.2)",
          fmt(rules[rules.cross_genre & ~rules.series_internal & (rules.confidence >= 0.2)].nlargest(15, "lift"))]
    (lab.P.reports / "rules_top.md").write_text("\n".join(md) + "\n")
    single = rules[~m2 & (rules.lift > 1)]
    gs = sorted(set(genre))
    M = pd.crosstab(genre[single.ante1], genre[single.cons]).reindex(index=gs, columns=gs, fill_value=0)
    Mn = M.div(M.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(Mn.to_numpy(), cmap=viz.SEQ, vmin=0, vmax=1)
    short = [g.split(",")[0] for g in gs]
    ax.set_xticks(range(len(gs)), short, rotation=45, ha="right")
    ax.set_yticks(range(len(gs)), short)
    ax.grid(False)
    ax.set(title="Where rules lead: antecedent genre → consequent genre\n(share of 1-book rules with lift > 1, per row)",
           xlabel="consequent genre", ylabel="antecedent genre")
    fig.colorbar(im, ax=ax, shrink=0.8)
    viz.save(fig, lab.P.figures / "rules_genre_flow.png")
    (lab.P.reports / "interpretability.json").write_text(json.dumps(out, indent=2))
    return out


def final_test(lab: Lab, force: bool = False) -> pd.DataFrame:
    """The ONE evaluation on the reserved test users. Refuses to run twice."""
    lock = lab.P.reports / "FINAL_TEST_LOCK.json"
    if lock.exists() and not force:
        raise SystemExit(f"Final test already run ({lock}). Use --force only with a logged reason.")
    sel = lab.selected()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    lock.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "git_sha": sha, "selected": sel}, indent=2))
    c = lab.ctx(0, sel.get("variant", "pos"), sel["cap"])
    c0 = lab.ctx(0)
    ar = _ar(lab, sel, c)
    co, pop = CooccurRec(lab.cfg["cooccur"]["topk_neighbors"]).fit(c0), PopularityRec().fit(c0)
    hyb = Hybrid([(ar, 1.0), (co, sel["w_cooccur"]), (pop, sel["w_pop"])], name="hybrid_best").fit(c)
    es = EvalSet.from_holdout(load_holdout(lab.cfg, "test", 0, final=True))
    rows, per = [], {}
    for m in (RandomRec().fit(c0), pop, co, ar, SeriesFilter(ar).fit(c), hyb):
        res = evaluate(m, es, c0.catalog, lab.k)
        for lists, (summary, pu) in res.items():
            lo, hi = bootstrap_mean(pu.recall.to_numpy(), lab.cfg["eval"]["bootstrap"])
            rows.append({**summary, "split": "test", "recall_ci_lo": lo, "recall_ci_hi": hi})
            per[(m.name, lists)] = pu
    df = pd.DataFrame(rows)
    comps = []
    for (name, lists), pu in per.items():
        if name == "R1_popularity":
            continue
        base = per[("R1_popularity", lists)]
        for metric in ("recall", "ndcg", "hit"):
            comps.append({"model": name, "lists": lists, "metric": metric,
                          **paired_bootstrap(pu[metric].to_numpy(), base[metric].to_numpy(), lab.cfg["eval"]["bootstrap"])})
    pd.DataFrame(comps).to_csv(lab.P.reports / "final_vs_popularity.csv", index=False)
    # slice by size of the user's observed history
    slices = []
    for (name, lists), pu in per.items():
        b = pd.cut(pu.obs_size, [0, 9, 49, 10**6], labels=["4-9", "10-49", "50+"])
        for g, d in pu.groupby(b, observed=True):
            slices.append({"model": name, "lists": lists, "obs_bucket": str(g), "users": len(d),
                           K: d.recall.mean(), "availability_full": (d.n_model >= lab.k).mean()})
    pd.DataFrame(slices).to_csv(lab.P.reports / "final_slices.csv", index=False)
    df.to_csv(lab.P.reports / "final_test.csv", index=False)
    meta = json.loads(lock.read_text())
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    lock.write_text(json.dumps(meta, indent=2))
    return df


EXPERIMENTS = {"x0": x0_baselines, "x1": x1_feasibility, "x2": x2_support, "x3": x3_ranking,
               "x4": x4_baskets, "x5": x5_series_diversity_hybrid, "x6": x6_measures, "x7": x7_tiered, "interp": interpretability}
