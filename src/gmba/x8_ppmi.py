"""X8 [Q+N]: item2vec-style embeddings (PPMI + SVD) as the score inside the tiered quota.

Question: conviction can only score books that are the consequent of a mined rule (about 10.9k of the
38.7k catalog books). Item embeddings score every catalog book. Does an embedding score raise
long-tail recall, and what does it cost in hit rate, with the same popular/mid/niche quotas?

Same setup as X7 (no series slot, so the score is the only thing that changes):
  * same selected rule configuration, train baskets, val readers and hidden books per seed
  * same popularity tiers (tertiles of train read counts over the rule-recommendable books) and
    quotas (4 popular / 3 mid / 3 niche), same "already read" exclusion and popularity backfill
  * the embedding is fitted on the SAME train baskets the rules were mined from

Variants
  conviction      plain conviction top-10                         (reproduces X7 "conviction")
  tiered          conviction fills the three tiers                (reproduces X7 "tiered")
  ppmi            plain PPMI-SVD top-10
  ppmi_tiered     PPMI-SVD fills the three tiers
  hybrid_tiered   conviction fills popular + mid, PPMI-SVD fills niche

Embedding settings were fixed before running, from the word2vec literature (not tuned on val):
dim 128, context smoothing 0.75, eigenvalue weight 0.5. A dim 64/128/256 sensitivity check on
seed 0 is reported separately and changes no choice.

Run: python -m gmba.x8_ppmi [--profile sample]            (main comparison, seeds 0-2)
     python -m gmba.x8_ppmi --max-followup                 (X8b: max aggregation, seeds 1-2)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import viz
from .config import load_config
from .experiments import Lab, _zmax
from .recommend.ppmi_svd import PPMISVD
from .recommend.rules_rec import RulesRec
from .recommend.tiered import TieredConviction

plt = viz.plt
VARIANTS = {  # name: (tiers on?, scorer per tier (popular, mid, niche), scorer for leftover slots)
    "conviction": (False, None, "conv"),
    "tiered": (True, ("conv", "conv", "conv"), "conv"),
    "ppmi": (False, None, "ppmi"),
    "ppmi_tiered": (True, ("ppmi", "ppmi", "ppmi"), "ppmi"),
    "hybrid_tiered": (True, ("conv", "conv", "ppmi"), "conv"),
}
# Follow-up (X8b): max instead of sum over the reader's liked books. Found on seed 0 after the main run,
# so it is confirmed on seeds 1 and 2 only, which played no part in finding it.
VARIANTS_MAX = {
    "conviction": VARIANTS["conviction"], "tiered": VARIANTS["tiered"], "ppmi": VARIANTS["ppmi"],
    "ppmi_max": (False, None, "ppmi_max"),
    "ppmi_max_tiered": (True, ("ppmi_max", "ppmi_max", "ppmi_max"), "ppmi_max"),
    "hybrid_max_tiered": (True, ("conv", "conv", "ppmi_max"), "conv"),
}


def read_sets(uw: pd.DataFrame, cat: pd.DataFrame, es) -> list[np.ndarray]:
    """Per eval reader: every catalog book read (any rating) minus that reader's hidden books, plus the
    observed ones. Matches tiered.reader_histories without the series parsing."""
    hist = uw[uw.user_id.isin(es.user_ids)].merge(cat[["work_key", "item_idx"]], on="work_key")
    by_user = {u: g.item_idx.to_numpy(np.int64) for u, g in hist.groupby("user_id")}
    empty = np.empty(0, np.int64)
    return [np.union1d(np.setdiff1d(by_user.get(u, empty), hid), obs)
            for u, obs, hid in zip(es.user_ids, es.observed, es.hidden)]


def _best(s: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
    cand = np.flatnonzero(mask & (s > 0))
    return cand[np.lexsort((cand, -s[cand]))][:n].tolist()   # ties: more popular (lower item_idx) first


def slot_fill(S: dict, ref: TieredConviction, tiers: bool, per_tier, rest: str, exclude: np.ndarray,
              k: int = 10) -> np.ndarray:
    """TieredConviction.recommend without the series slot, but each tier may use its own scorer.
    S: scorer name -> score vector (already read books zeroed)."""
    picks = []
    if tiers:
        for t, (q, name) in enumerate(zip(ref.quotas, per_tier)):
            picks += _best(S[name], ref.tier == t, q)             # tier masks are disjoint
    if len(picks) < k:                                            # leftovers: best remaining from any tier
        s = S[rest].copy()
        s[picks] = 0.0
        picks += _best(s, np.ones(len(s), bool), k - len(picks))
    if len(picks) < k:                                            # then most-read unread books
        taken = set(picks) | set(exclude.tolist())
        for i in ref.by_reads:
            if len(picks) == k:
                break
            if int(i) not in taken:
                picks.append(int(i))
    if tiers:
        picks.sort(key=lambda i: (-ref.reads[i], i))
    return np.asarray(picks, dtype=np.int64)


def _boot_diff(a: dict, b: dict, n_boot: int, seed: int) -> dict:
    """Paired bootstrap over readers for hit@10, recall@10 and tail recall (a ratio of sums)."""
    rng = np.random.default_rng(seed)
    n = len(a["hit"])
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for m in ("hit", "recall"):
        d = (a[m] - b[m])[idx].mean(axis=1)
        out[m] = (float((a[m] - b[m]).mean()), *np.percentile(d, [2.5, 97.5]))
    ta = a["tail_hits"][idx].sum(1) / a["n_tail"][idx].sum(1)
    tb = b["tail_hits"][idx].sum(1) / b["n_tail"][idx].sum(1)
    point = a["tail_hits"].sum() / a["n_tail"].sum() - b["tail_hits"].sum() / b["n_tail"].sum()
    out["tail"] = (float(point), *np.percentile(ta - tb, [2.5, 97.5]))
    return out


def x8_ppmi_svd(lab: Lab, dim: int = 128, sens_dims=(64, 128, 256), seeds=None, variants=None,
                out: str = "x8_ppmi_svd") -> pd.DataFrame:
    seeds = list(seeds if seeds is not None else lab.cfg["seeds"])
    variants = variants or VARIANTS
    sel = lab.selected()
    variant = sel.get("variant", "pos")
    uw = pd.read_parquet(lab.P.processed / "user_work.parquet", columns=["user_id", "work_key", "is_read"])
    uw = uw[uw.is_read == 1]
    k, n_boot = lab.k, lab.cfg["eval"]["bootstrap"]
    summary, sens = [], []
    for seed in seeds:
        t0 = time.perf_counter()
        c = lab.ctx(seed, variant, sel["cap"])
        cat = c.catalog
        rules = lab.rules(seed, variant=variant, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
        es = lab.es("val", seed)
        reads = np.asarray(lab.ctx(seed, "read", False).baskets.X.sum(axis=0)).ravel()
        conv = RulesRec(rules, agg="max", max_ante=sel["max_ante"], measure="conviction").fit(c)
        ref = TieredConviction(conv, reads, tiers=True)
        ref_plain = TieredConviction(conv, reads, tiers=False)
        fit_dim = max(sens_dims) if sens_dims and seed == seeds[0] else dim
        emb = PPMISVD(dim=fit_dim, seed=seed).fit(c)
        U, S_ = emb.U, emb.S
        models = {d: PPMISVD(dim=d).set_factors(U, S_) for d in ({dim} | (set(sens_dims) if fit_dim > dim else set()))}
        print(f"seed {seed}: fit in {time.perf_counter() - t0:.0f}s {emb.info}", flush=True)
        reads_of = read_sets(uw, cat, es)
        tail = (cat.pop_tier == "tail").to_numpy()
        n_cat = len(cat)
        per = {}
        for d, ppmi in models.items():
            names = list(variants) if d == dim else [v for v in variants if "ppmi" in v]
            need = {n_ for v in names for n_ in ((variants[v][1] or ()) + (variants[v][2],))}
            scorers = {"conv": conv, "ppmi": ppmi,
                       "ppmi_max": PPMISVD(dim=d, agg="max").set_factors(U, S_)}
            scorers = {n_: m for n_, m in scorers.items() if n_ in need}
            rows = {v: {m: [] for m in ("hit", "recall", "tail_hits", "n_tail", "pop_pct", "in_rec")} for v in names}
            recs_all = {v: [] for v in names}
            for n, (obs, hid, read) in enumerate(zip(es.observed, es.hidden, reads_of)):
                S = {n_: m.scores(obs) for n_, m in scorers.items()}
                for s in S.values():
                    s[read] = 0.0
                for v in names:
                    tiers, per_tier, rest = variants[v]
                    recs = slot_fill(S, ref, tiers, per_tier, rest, read, k)
                    if d == dim and n < 300 and v in ("conviction", "tiered"):   # exact X7 reproduction check
                        ref_model = ref if tiers else ref_plain
                        assert np.array_equal(recs, ref_model.recommend(obs, read, -1, k)[0]), (v, n)
                    inl = np.isin(recs, hid)
                    r = rows[v]
                    r["hit"].append(float(inl.any()))
                    r["recall"].append(inl.sum() / min(k, len(hid)))
                    r["tail_hits"].append(int((inl & tail[recs]).sum()))
                    r["n_tail"].append(int(tail[hid].sum()))
                    r["pop_pct"].append(float((1 - recs / n_cat).mean()))
                    r["in_rec"].append(float(np.isin(recs, ref.recommendable).mean()))
                    recs_all[v].append(recs)
            rows = {v: {m: np.asarray(x) for m, x in r.items()} for v, r in rows.items()}
            for v, r in rows.items():
                row = {"seed": seed, "dim": d, "variant": v, "n_users": len(r["hit"]),
                       "hit@10": r["hit"].mean(), "recall@10": r["recall"].mean(),
                       "tail_recall": r["tail_hits"].sum() / r["n_tail"].sum(),
                       "rec_pop_percentile": r["pop_pct"].mean(),
                       "coverage": len(np.unique(np.concatenate(recs_all[v]))) / n_cat,
                       "share_rule_recommendable": r["in_rec"].mean()}
                if d == dim:
                    for base in ("conviction", "tiered"):
                        if v != base:
                            for m, (pt, lo, hi) in _boot_diff(r, rows[base], n_boot, seed).items():
                                row[f"d_{m}_vs_{base}"], row[f"d_{m}_vs_{base}_lo"], row[f"d_{m}_vs_{base}_hi"] = pt, lo, hi
                    summary.append(row)
                else:
                    sens.append(row)
            if d == dim:
                sens += [{k_: v_ for k_, v_ in r_.items() if not k_.startswith("d_")}
                         for r_ in summary if r_["seed"] == seed and "ppmi" in r_["variant"] and sens_dims and seed == seeds[0]]
        summary[-1]["fit_info"] = str(emb.info)
        print(f"seed {seed}: done in {time.perf_counter() - t0:.0f}s", flush=True)
    df = pd.DataFrame(summary)
    df.to_csv(lab.P.reports / f"{out}.csv", index=False)
    if sens:
        pd.DataFrame(sens).sort_values(["variant", "dim"]).to_csv(lab.P.reports / f"{out}_dim_sensitivity.csv", index=False)
    _figure(df, lab, variants, out)
    return df


def _figure(df: pd.DataFrame, lab: Lab, variants: dict, out: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for j, v in enumerate(variants):
        d = df[df.variant == v]
        ax.scatter(d.tail_recall, d["hit@10"], color=viz.SERIES[j], s=36, alpha=0.5)
        ax.scatter(d.tail_recall.mean(), d["hit@10"].mean(), color=viz.SERIES[j], s=90, marker="D",
                   edgecolor=viz.INK, linewidth=0.6, label=v)
    ax.set(xlabel="Tail recall (hidden books in the bottom 80 % of the catalog)", ylabel="Hit@10",
           title="Conviction vs PPMI-SVD embeddings" + (" (seeds 1-2)" if "max" in out else ""))
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))   # outside: points fill every corner
    viz.save(fig, lab.P.figures / f"{out}.png")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="sample")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--max-followup", action="store_true", help="X8b: max aggregation, seeds 1-2 only")
    a = ap.parse_args(argv)
    lab = Lab(load_config(a.profile))
    if a.max_followup:
        df = x8_ppmi_svd(lab, dim=a.dim, sens_dims=(), seeds=lab.cfg["seeds"][1:], variants=VARIANTS_MAX,
                         out="x8b_ppmi_max_confirm")
    else:
        df = x8_ppmi_svd(lab, dim=a.dim)
    cols = ["hit@10", "recall@10", "tail_recall", "rec_pop_percentile", "coverage", "share_rule_recommendable"]
    print(df.groupby("variant", sort=False)[cols].mean().round(4).to_string())


if __name__ == "__main__":
    main()
