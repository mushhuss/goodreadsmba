"""Figures for WEEK4.md §8: the dataset before vs after each change, and the metric scoreboard.

    python -m gmba.w34.summary_figs            # sample profile; writes docs/figures/sample/w34_*.png

Every number is computed from the processed data (seed-0 TRAIN users, like the Week 2 EDA) or read from
the committed result CSVs, and printed so the report text can be checked against it.
"""
from __future__ import annotations

import json
import sys

import duckdb
import numpy as np
import pandas as pd

from .. import viz
from ..config import META, load_config

plt = viz.plt
C = viz.SERIES


def _bar_labels(ax, bars, fmt="{:,.0f}", horizontal=False):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if horizontal:
            ax.text(v, b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=8, color=viz.INK2)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=viz.INK2)


def run(profile: str = "sample") -> dict:
    cfg = load_config(profile)
    P, F, RES = cfg["paths"].processed, cfg["paths"].figures, cfg["paths"].reports
    con = duckdb.connect()
    con.execute(f"CREATE VIEW roles AS SELECT user_id, role_s0 AS role FROM '{P / 'user_split.parquet'}'")
    con.execute(f"""CREATE VIEW tr AS SELECT uw.* FROM '{P / 'user_work.parquet'}' uw
                    JOIN roles USING (user_id) WHERE role = 'train'""")
    out: dict = {}

    # 1. Rows: raw file vs cleaned table --------------------------------------------------------
    insp = json.loads((RES / "inspection.json").read_text())["status_counts"]
    raw = {"shelved only (want to read)": insp["is_read=0_rating=0"], "read, unrated": insp["is_read=1_rating=0"],
           "read, 1–3★": sum(insp[f"is_read=1_rating={r}"] for r in (1, 2, 3)),
           "read, 4–5★ (liked)": sum(insp[f"is_read=1_rating={r}"] for r in (4, 5))}
    cl = con.sql(f"""SELECT sum(CASE WHEN rating = 0 THEN 1 ELSE 0 END) unrated,
                            sum(CASE WHEN rating BETWEEN 1 AND 3 THEN 1 ELSE 0 END) low,
                            sum(CASE WHEN rating >= 4 THEN 1 ELSE 0 END) liked
                     FROM '{P / 'user_work.parquet'}'""").fetchall()[0]
    clean = {"shelved only (want to read)": 0, "read, unrated": cl[0], "read, 1–3★": cl[1], "read, 4–5★ (liked)": cl[2]}
    out["rows"] = {"raw": raw, "clean": clean}
    fig, ax = plt.subplots(figsize=(8, 2.8))
    left = np.zeros(2)
    for i, k in enumerate(raw):
        v = np.array([raw[k], clean[k]]) / 1e6
        ax.barh(["raw file", "cleaned\n(one row per reader × work)"], v, left=left, color=C[[1, 3, 2, 0][i]], height=0.55, label=k)
        left += v
    for y, t in enumerate(left):
        ax.text(t + 0.05, y, f"{t:.2f} M", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(title="Rows before and after cleaning (C2–C5)", xlabel="rows (millions)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
    viz.save(fig, F / "w34_before_after_rows.png")

    # 2. Editions -> works, and the catalog threshold ------------------------------------------
    b2w = pd.read_parquet(META / "book2work.parquet", columns=["book_id_csv", "work_key"])
    con.register("b2w", b2w)
    edf = con.sql(f"""SELECT i.book_id, any_value(b.work_key) work_key, count(*) n
                      FROM '{cfg['paths'].interim / 'interactions.parquet'}' i JOIN roles USING (user_id)
                      LEFT JOIN b2w b ON b.book_id_csv = i.book_id
                      WHERE role = 'train' AND i.is_read = 1 AND i.rating >= 4 GROUP BY 1""").df()
    ed = edf.n.to_numpy()
    wk = con.sql("SELECT work_key, count(*) n FROM tr WHERE is_read = 1 AND rating >= 4 GROUP BY 1").df().n.to_numpy()
    m = cfg["catalog"]["min_pos_users"]
    out["editions"] = {"liked_editions": int(len(ed)), "liked_works": int(len(wk)),
                       "editions_ge_m": int((ed >= m).sum()), "works_ge_m": int((wk >= m).sum()),
                       "distinct_works_among_editions_ge_m": int(edf[edf.n >= m].work_key.nunique()),
                       "likes_kept_editions": float(ed[ed >= m].sum() / ed.sum()),
                       "likes_kept_works": float(wk[wk >= m].sum() / wk.sum())}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
    for x, lab, col in ((ed, "before: each edition separate", C[1]), (wk, "after: editions merged into works", C[0])):
        xs = np.sort(x)
        axs[0].loglog(xs, 1 - np.arange(len(xs)) / len(xs), color=col, label=lab)
    axs[0].axvline(m, color=viz.INK2, lw=1, ls="--")
    axs[0].text(m * 1.15, 0.5, f"catalog cut: ≥{m} readers", fontsize=8, color=viz.INK2)
    axs[0].set(title="Likes per book, before vs after merging editions", xlabel="readers who liked it (log)",
               ylabel="share of books ≥ x (log)")
    axs[0].legend(fontsize=8)
    e = out["editions"]
    b = axs[1].bar(["editions\n≥ cut", "works\n≥ cut (catalog)"], [e["editions_ge_m"], e["works_ge_m"]], color=[C[1], C[0]], width=0.5)
    _bar_labels(axs[1], b)
    for bb, s in zip(b, (e["likes_kept_editions"], e["likes_kept_works"])):
        axs[1].text(bb.get_x() + bb.get_width() / 2, bb.get_height() / 2, f"{s:.0%} of\nlikes kept", ha="center",
                    color="white", fontsize=9, fontweight="bold")
    axs[1].text(0, e["editions_ge_m"] * 1.06, f"= only {e['distinct_works_among_editions_ge_m']:,} distinct books",
                ha="center", fontsize=8, color=viz.INK2)
    axs[1].set_ylim(0, e["works_ge_m"] * 1.18)
    axs[1].set(title="Books that clear the catalog threshold", ylabel="items")
    plt.tight_layout()
    viz.save(fig, F / "w34_before_after_editions.png")

    # 3. Basket cap (mining only) --------------------------------------------------------------
    bs = con.sql("SELECT count(*) n FROM tr WHERE is_read = 1 AND rating >= 4 GROUP BY user_id").df().n.to_numpy()
    cap = int(np.quantile(bs, cfg["baskets"]["cap_quantile"]))
    capped = np.minimum(bs, cap)
    pairs = lambda v: (v.astype(float) * (v - 1) / 2)
    top = bs >= np.quantile(bs, 0.99)
    out["baskets"] = {"cap": cap, "users_capped": int((bs > cap).sum()),
                      "pair_share_top1pct_before": float(pairs(bs)[top].sum() / pairs(bs).sum()),
                      "pair_share_top1pct_after": float(pairs(capped)[top].sum() / pairs(capped).sum())}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
    bins = np.unique(np.logspace(0, np.log10(bs.max() + 1), 40).astype(int)) - 0.5
    axs[0].hist(bs, bins=bins, color=C[1], alpha=0.55, label="before")
    axs[0].hist(capped, bins=bins, histtype="step", color=C[0], lw=2, label=f"after cap at P99 = {cap}")
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set(title="Liked books per reader (basket size)", xlabel="liked books (log)", ylabel="readers (log)")
    axs[0].legend(fontsize=8)
    bb = axs[1].bar(["before cap", "after cap"], [out["baskets"]["pair_share_top1pct_before"] * 100,
                                                  out["baskets"]["pair_share_top1pct_after"] * 100], color=[C[1], C[0]], width=0.5)
    _bar_labels(axs[1], bb, "{:.0f} %")
    axs[1].set(title="Share of all book pairs from the top 1 % of readers", ylabel="% of pairs")
    plt.tight_layout()
    viz.save(fig, F / "w34_before_after_baskets.png")

    # 4. Rating scale: raw stars vs after removing book + reader bias (Model A's first step) ---
    h = pd.read_parquet(P / "w34" / "s0" / "hist.parquet")
    users = pd.read_parquet(P / "w34" / "s0" / "users.parquet")
    h = h[h.user_id.isin(users.user_id[users.group == "fit"]) & (h.rating > 0)]
    uid, u = np.unique(h.user_id.to_numpy(), return_inverse=True)
    it = h.item_idx.to_numpy()
    r = h.rating.to_numpy(float)
    mu = r.mean()
    bu, bi = np.zeros(len(uid)), np.zeros(it.max() + 1)
    sel = json.loads((RES / "w3_selected.json").read_text())["params"]
    for _ in range(4):
        bi = np.bincount(it, r - mu - bu[u], len(bi)) / (sel["lam_item"] + np.bincount(it, minlength=len(bi)))
        bu = np.bincount(u, r - mu - bi[it], len(bu)) / (sel["lam_user"] + np.bincount(u, minlength=len(bu)))
    res = r - mu - bu[u] - bi[it]
    n_u = np.bincount(u)
    um_raw = np.bincount(u, r) / n_u
    um_res = np.bincount(u, res) / n_u
    ok = n_u >= 10
    out["bias"] = {"user_mean_sd_before": float(um_raw[ok].std()), "user_mean_sd_after": float(um_res[ok].std()),
                   "rating_sd_before": float(r.std()), "residual_sd_after": float(res.std())}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
    axs[0].hist(um_raw[ok] - mu, bins=50, color=C[1], alpha=0.55, label=f"before: mean stars − global mean (sd {out['bias']['user_mean_sd_before']:.2f})")
    axs[0].hist(um_res[ok], bins=50, histtype="step", color=C[0], lw=2, label=f"after removing reader + book bias (sd {out['bias']['user_mean_sd_after']:.2f})")
    axs[0].set(title="Each reader's average rating (≥10 ratings)", xlabel="stars relative to the global mean", ylabel="readers")
    axs[0].set_xlim(-1.5, 1.2)
    axs[0].legend(fontsize=7, loc="upper left")
    vals, cnt = np.unique(r, return_counts=True)
    axs[1].bar(vals, cnt / cnt.sum(), color=C[1], alpha=0.55, width=0.8, label="before: raw stars")
    hres, edges = np.histogram(res + mu, bins=np.arange(0.5, 5.6, 0.1))
    axs[1].step(edges[:-1], hres / hres.sum() * 10, where="post", color=C[0], lw=2, label="after: residual + global mean")
    axs[1].set(title="What Model A learns from: stars vs residuals", xlabel="stars", ylabel="share of ratings (per star)")
    axs[1].legend(fontsize=7)
    plt.tight_layout()
    viz.save(fig, F / "w34_before_after_ratings.png")

    # 5. Negative genre votes (C9) ----------------------------------------------------------------
    from .features import GENRES
    wm = pd.read_parquet(META / "works_meta.parquet", columns=["work_key", *GENRES])
    cat = pd.read_parquet(P / "catalog_s0.parquet", columns=["work_key"])
    neg = (wm[GENRES] < 0).sum()
    out["genre_neg"] = {"works_with_negative": int((wm[GENRES] < 0).any(axis=1).sum()),
                        "share": float((wm[GENRES] < 0).any(axis=1).mean()),
                        "catalog_works_with_negative": int((wm[wm.work_key.isin(cat.work_key)][GENRES] < 0).any(axis=1).sum())}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    neg = neg.sort_values()
    bb = ax.barh([g.split(",")[0] for g in neg.index], neg.values, color=C[1], height=0.6, label="before: negative vote counts")
    _bar_labels(ax, bb, horizontal=True)
    ax.set(title="Negative genre votes in the raw file (C9): all clipped to 0 after", xlabel="works with a negative count")
    viz.save(fig, F / "w34_before_after_genres.png")

    # 6. Model B input: liked-only vs full history ----------------------------------------------
    hv = pd.read_parquet(P / "w34" / "s0" / "hist.parquet")
    hv = hv[hv.user_id.isin(users.user_id[users.group == "val_report"])]
    per = hv.groupby("user_id").agg(full=("item_idx", "size"), liked=("rating", lambda x: int((x >= 4).sum())))
    out["inputs"] = {"median_liked": float(per.liked.median()), "median_full": float(per.full.median())}
    fig, ax = plt.subplots(figsize=(7, 3.3))
    bins = np.logspace(0, np.log10(per.full.max() + 1), 40)
    ax.hist(per.liked.clip(lower=1), bins=bins, color=C[1], alpha=0.55, label=f"liked only (median {per.liked.median():.0f})")
    ax.hist(per.full, bins=bins, histtype="step", color=C[0], lw=2, label=f"full history (median {per.full.median():.0f})")
    ax.set_xscale("log")
    ax.set(title="Model B input per reader: liked-only vs full history", xlabel="catalog books in history (log)", ylabel="readers")
    ax.legend(fontsize=8)
    viz.save(fig, F / "w34_before_after_inputs.png")

    # 7. Scoreboard ------------------------------------------------------------------------------
    a = pd.read_csv(RES / "w3_models.csv").set_index("model")
    b = pd.read_csv(RES / "w4_models.csv")
    b = b[b.group == "val_report"].set_index(["model", "input"])
    a_steps = [("A0_global_mean", "global mean"), ("A1_book_mean", "book's average"), ("A2_baseline", "+ reader & book bias"),
               ("A3_item_knn", "item-kNN"), ("A6_average", "average of 3"), ("A9_gbm", "GBM, 48 features")]
    b_steps = [("R1_popularity", "popularity"), ("V1_rules", "V1 rules (Wk 2)"), ("AR_best_rules", "tuned rules"),
               ("B3_ease", "EASE"), ("B7_fusion", "rank fusion"), ("B8_ltr_+modelA_features", "LTR + Model A")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    va = [a.loc[k, "rmse"] for k, _ in a_steps]
    bb = axs[0].bar([n for _, n in a_steps], va, color=[C[1]] * 2 + [C[0]] * 4, width=0.6)
    _bar_labels(axs[0], bb, "{:.3f}")
    axs[0].set_ylim(0.7, 1.0)
    axs[0].set(title="Model A: rating error (RMSE, lower is better)", ylabel="RMSE (stars)")
    axs[0].tick_params(axis="x", rotation=25)
    x = np.arange(len(b_steps)); w = 0.4
    for j, inp in enumerate(("liked", "full")):
        v = [b.loc[(k, inp), "recall@10"] if (k, inp) in b.index else np.nan for k, _ in b_steps]
        bb = axs[1].bar(x + (j - 0.5) * w, v, w, color=C[j], label=f"input: {inp}")
        _bar_labels(axs[1], [q for q, vv in zip(bb, v) if not np.isnan(vv)], "{:.2f}")
    axs[1].set_xticks(x, [n for _, n in b_steps], rotation=25)
    axs[1].set(title="Model B: recall@10 (higher is better)", ylabel="recall@10")
    axs[1].legend(fontsize=8)
    plt.tight_layout()
    viz.save(fig, F / "w34_scoreboard.png")

    tiers = [("R1_popularity", "popularity"), ("AR_best_rules", "tuned rules"), ("B3_ease", "EASE"),
             ("B5_ials", "iALS"), ("B2_rp3beta", "RP3β"), ("B8_ltr_+modelA_features", "LTR + Model A")]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    x = np.arange(len(tiers)); w = 0.27
    for j, (t, lab) in enumerate((("recall_head", "popular (top 1 %)"), ("recall_torso", "mid (next 19 %)"),
                                  ("recall_tail", "niche (bottom 80 %)"))):
        ax.bar(x + (j - 1) * w, [b.loc[(k, "full"), t] for k, _ in tiers], w, color=C[j], label=lab)
    ax.set_xticks(x, [n for _, n in tiers])
    ax.set(title="Recall@10 by how popular the hidden book is (full input)", ylabel="recall@10")
    ax.legend(fontsize=8, loc="upper left")
    viz.save(fig, F / "w34_tier_recall.png")
    out["tiers"] = {n: {t: round(float(b.loc[(k, "full"), t]), 4) for t in ("recall_head", "recall_torso", "recall_tail")}
                    for k, n in tiers}
    (RES / "w34_summary_figs.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1] if len(sys.argv) > 1 else "sample"), indent=1, default=float))
