"""Week 2 EDA. Runs on TRAIN users of seed 0 only (val and test stay unseen).

Each block produces numbers (eda.json) and a figure, and exists to test a
hypothesis that drives a preprocessing or modelling decision (see PROJECT_LOG).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import viz
from .config import META, connect
from .split import roles

plt = viz.plt


def _gini(x: np.ndarray) -> float:
    x = np.sort(x.astype(np.float64))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def run(cfg: dict, seed: int = 0) -> dict:
    con = connect(cfg)
    P, F = cfg["paths"].processed, cfg["paths"].figures
    con.register("roles", roles(cfg, seed))
    con.execute(f"""CREATE TEMP VIEW tr AS SELECT uw.* FROM '{P / "user_work.parquet"}' uw
                    JOIN roles r USING (user_id) WHERE r.role = 'train'""")
    con.execute(f"CREATE TEMP VIEW wm AS SELECT * FROM '{META / 'works_meta.parquet'}'")
    r = cfg["positive"]["min_rating"]
    out: dict = {}

    # 1. Rating distribution of read books --------------------------------------------
    rd = con.execute("SELECT rating, count(*) n FROM tr WHERE is_read = 1 GROUP BY 1 ORDER BY 1").df()
    out["rating_share"] = dict(zip(rd.rating.astype(str), (rd.n / rd.n.sum()).round(4)))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(rd.rating.astype(str).replace({"0": "unrated"}), rd.n / 1e6, color=viz.SERIES[0], width=0.6)
    ax.set(title="Ratings of read books (train users)", xlabel="rating", ylabel="interactions (millions)")
    viz.save(fig, F / "eda_rating_distribution.png")

    # 2. Basket sizes (B-pos) ---------------------------------------------------------------
    bs = con.execute(f"""SELECT user_id, count(*) n FROM tr WHERE is_read = 1 AND rating >= {r}
                         GROUP BY 1""").df().n.to_numpy()
    q = np.quantile(bs, [0.5, 0.9, 0.99, 0.999])
    pairs = bs.astype(np.float64) * (bs - 1) / 2
    top1 = bs >= np.quantile(bs, 0.99)
    out["basket_size"] = {"users_with_positive": int(len(bs)), "mean": float(bs.mean()),
                          "p50": q[0], "p90": q[1], "p99": q[2], "p999": q[3], "max": int(bs.max()),
                          "share_of_pairs_from_top1pct_users": float(pairs[top1].sum() / pairs.sum()),
                          "share_of_items_from_top1pct_users": float(bs[top1].sum() / bs.sum())}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    xs = np.sort(bs)
    ax.loglog(xs, 1 - np.arange(len(xs)) / len(xs), color=viz.SERIES[0])
    ax.axvline(q[2], color=viz.INK2, lw=1, ls="--")
    ax.text(q[2] * 1.1, 0.3, f"P99 = {q[2]:.0f}", color=viz.INK2, fontsize=9)
    ax.set(title="Basket size is heavy-tailed", xlabel="positively rated books per user (log)",
           ylabel="share of users with ≥ x (log)")
    viz.save(fig, F / "eda_basket_size_ccdf.png")

    # 3. Item popularity long tail ------------------------------------------------------
    pop = con.execute(f"""SELECT work_key, count(*) n FROM tr WHERE is_read = 1 AND rating >= {r}
                          GROUP BY 1""").df().n.to_numpy()
    ps = np.sort(pop)[::-1]
    cum = np.cumsum(ps) / ps.sum()
    out["popularity"] = {"works_with_positive": int(len(ps)), "gini": _gini(ps),
                         "share_top1pct_works": float(cum[max(0, len(ps) // 100 - 1)]),
                         "share_top10pct_works": float(cum[max(0, len(ps) // 10 - 1)]),
                         "works_with_1_positive": float((ps == 1).mean())}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(np.arange(1, len(ps) + 1) / len(ps) * 100, cum * 100, color=viz.SERIES[0])
    ax.plot([0, 100], [0, 100], color=viz.GRID, lw=1)
    ax.set(title=f"Positive ratings concentrate on few works (Gini {out['popularity']['gini']:.2f})",
           xlabel="% of works (most popular first)", ylabel="% of positive ratings")
    viz.save(fig, F / "eda_popularity_lorenz.png")

    # 4. Catalog threshold sensitivity --------------------------------------------------
    grid = [2, 5, 10, 20, 50, 100, 200, 500]
    sens = [{"m": m, "catalog_size": int((ps >= m).sum()), "positive_share": float(ps[ps >= m].sum() / ps.sum())}
            for m in grid]
    out["catalog_sensitivity"] = sens
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.semilogx([s["m"] for s in sens], [s["positive_share"] * 100 for s in sens], marker="o", color=viz.SERIES[0])
    for s in sens:
        ax.annotate(f"{s['catalog_size']:,}", (s["m"], s["positive_share"] * 100), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=7, color=viz.INK2)
    ax.axvline(cfg["catalog"]["min_pos_users"], color=viz.INK2, lw=1, ls="--")
    ax.set(title="Catalog threshold m: coverage vs catalog size (labels)",
           xlabel="min positive train users per work (log)", ylabel="% of positive ratings kept")
    viz.save(fig, F / "eda_catalog_threshold.png")

    # 5. Editions per work ----------------------------------------------------------------
    ed = con.execute("""SELECT w.n_editions, count(*) n FROM tr JOIN wm w USING (work_key)
                        WHERE tr.is_read = 1 GROUP BY 1""").df()
    out["editions"] = {"read_interactions_on_multi_edition_works": float(ed[ed.n_editions > 1].n.sum() / ed.n.sum()),
                       "median_editions_weighted": float(np.repeat(ed.n_editions, (ed.n // 100).clip(lower=1)).median())}

    # 6. Metadata coverage, genres, series (on works with a train positive) ---------------
    meta = con.execute(f"""SELECT w.primary_genre, w.in_series, w.language_code, count(*) n
        FROM tr JOIN wm w USING (work_key) WHERE tr.is_read = 1 AND tr.rating >= {r} GROUP BY ALL""").df()
    tot = meta.n.sum()
    g = meta.groupby("primary_genre").n.sum().sort_values()
    out["genre_share_of_positives"] = (g / tot).round(4).to_dict()
    out["series_share_of_positives"] = float(meta[meta.in_series].n.sum() / tot)
    out["language_share_of_positives"] = (meta.groupby(meta.language_code.fillna("missing")).n.sum()
                                          .sort_values(ascending=False).head(6) / tot).round(4).to_dict()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(g.index, g / tot * 100, color=viz.SERIES[0], height=0.6)
    ax.set(title="Positive ratings by primary genre", xlabel="% of positive ratings")
    viz.save(fig, F / "eda_genre_share.png")

    # 7. Genres per user: do readers cross genres? ----------------------------------------
    gpu = con.execute(f"""SELECT user_id, count(DISTINCT w.primary_genre) g, count(*) n
        FROM tr JOIN wm w USING (work_key) WHERE tr.is_read = 1 AND tr.rating >= {r}
          AND w.primary_genre NOT IN ('unknown') GROUP BY 1 HAVING count(*) >= 10""").df()
    out["genres_per_user_10plus"] = {"median": float(gpu.g.median()), "share_ge_3": float((gpu.g >= 3).mean())}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    vc = gpu.g.value_counts().sort_index()
    ax.bar(vc.index.astype(str), vc / vc.sum() * 100, color=viz.SERIES[0], width=0.6)
    ax.set(title="Distinct genres per reader (users with ≥10 positives)", xlabel="distinct primary genres",
           ylabel="% of users")
    viz.save(fig, F / "eda_genres_per_user.png")

    # 8. User mean rating: rating-scale bias ----------------------------------------------
    um = con.execute("SELECT user_id, avg(rating) m, count(*) n FROM tr WHERE rating > 0 GROUP BY 1 HAVING n >= 10").df()
    out["user_mean_rating_10plus"] = {"median": float(um.m.median()), "share_mean_ge_4_5": float((um.m >= 4.5).mean()),
                                      "share_mean_le_3_5": float((um.m <= 3.5).mean())}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(um.m, bins=40, color=viz.SERIES[0])
    ax.set(title="Users rate on different scales (users with ≥10 ratings)", xlabel="user's mean rating",
           ylabel="users")
    viz.save(fig, F / "eda_user_mean_rating.png")

    # 9. Item support vs mining threshold: how many items can be frequent? ---------------
    n_b = len(bs)
    supports = cfg["mining"]["supports"]
    out["frequent_items_by_support"] = {str(s): int((pop >= np.ceil(s * n_b)).sum()) for s in supports}
    out["density_pos_baskets"] = float(bs.sum() / (n_b * len(ps)))

    (cfg["paths"].reports / "eda.json").write_text(json.dumps(out, indent=2, default=float))
    return out
