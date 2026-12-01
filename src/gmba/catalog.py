"""Stage 6: the eligible-work catalog, computed from TRAIN users only.

A work is recommendable if at least ``catalog.min_pos_users`` train users rated
it >= 4. Items get a dense ``item_idx`` ordered by train popularity, and a
popularity tier (head = top 1 % of catalog, torso = next 19 %, tail = rest).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import META, connect
from .split import roles


def build_catalog(cfg: dict, seed: int) -> dict:
    con = connect(cfg)
    p = cfg["paths"].processed
    con.register("roles", roles(cfg, seed))
    pop = con.execute(f"""
        SELECT uw.work_key, count(*) AS n_pos
        FROM '{p / "user_work.parquet"}' uw JOIN roles r USING (user_id)
        WHERE r.role = 'train' AND uw.is_read = 1 AND uw.rating >= {cfg['positive']['min_rating']}
        GROUP BY 1
    """).df()
    m = cfg["catalog"]["min_pos_users"]
    cat = pop[pop.n_pos >= m].sort_values(["n_pos", "work_key"], ascending=[False, True]).reset_index(drop=True)
    cat["item_idx"] = np.arange(len(cat), dtype=np.int32)
    n = len(cat)
    cat["pop_tier"] = np.select([cat.item_idx < max(1, n // 100), cat.item_idx < max(1, n // 5)],
                                ["head", "torso"], "tail")
    meta = pd.read_parquet(META / "works_meta.parquet",
                           columns=["work_key", "title", "author_id", "primary_genre", "series_keys", "language_code"])
    cat = cat.merge(meta, on="work_key", how="left")
    cat["primary_genre"] = cat["primary_genre"].fillna("unknown")
    cat.to_parquet(p / f"catalog_s{seed}.parquet", index=False)
    rep = {"catalog_size": n, "works_with_any_train_positive": len(pop),
           "train_positive_share_covered": float(cat.n_pos.sum() / pop.n_pos.sum()),
           "min_pos_users": m}
    (cfg["paths"].reports / f"catalog_s{seed}.json").write_text(json.dumps(rep, indent=2))
    return rep


def load_catalog(cfg: dict, seed: int) -> pd.DataFrame:
    return pd.read_parquet(cfg["paths"].processed / f"catalog_s{seed}.parquet")
