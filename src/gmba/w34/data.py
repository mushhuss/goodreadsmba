"""Weeks 3-4 data layer (one folder per seed: data/processed/<profile>/w34/s<seed>/).

hist.parquet        every read-or-rated catalog book of train/val users: (user_id, item_idx, rating, role)
                    rating 0 = read but unrated.
tbr.parquet         "want to read" catalog books of train/val users that they never read or rated.
                    (Week 1 dropped these rows from baskets; here they become an evaluation target.)
users.parquet       user_id -> group:
                      fit        train users the base models are fitted on
                      stack      3,000 train users kept OUT of every base-model fit; their hidden ratings
                                 are the training rows of the stacked models (GBM, LTR). Without this the
                                 stacked models would learn from base-model predictions on ratings those
                                 base models had already seen (leakage).
                      val_tune   half of the validation users: every hyper-parameter is chosen here
                      val_report the other half: every number in the Week 3/4 reports comes from here
rating_holdout.parquet  for stack + val users with >= 5 rated catalog books: a random 20 % of their RATED
                    books (any star value) is hidden. Model A must predict those stars.

The Week-2 liked-book hold-out (holdout_val_s<seed>) is reused unchanged for Model B, so top-N numbers
stay comparable with the baselines.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..catalog import load_catalog
from ..config import META, connect
from ..split import load_holdout, make_holdout, roles

N_STACK = 3000


def folder(cfg: dict, seed: int):
    p = cfg["paths"].processed / "w34" / f"s{seed}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def build(cfg: dict, seed: int = 0) -> dict:
    con = connect(cfg)
    P = cfg["paths"].processed
    out = folder(cfg, seed)
    cat = load_catalog(cfg, seed)
    con.register("cat", cat[["work_key", "item_idx"]])
    con.register("roles", roles(cfg, seed))
    hist = con.execute(f"""
        SELECT uw.user_id, c.item_idx, uw.rating::TINYINT AS rating, r.role
        FROM '{P / "user_work.parquet"}' uw JOIN cat c USING (work_key) JOIN roles r USING (user_id)
        WHERE r.role IN ('train', 'val')""").df()
    tbr = con.execute(f"""
        WITH shelved AS (
            SELECT DISTINCT i.user_id, bw.work_key
            FROM '{cfg["paths"].interim / "interactions.parquet"}' i
            JOIN '{META / "book2work.parquet"}' bw ON i.book_id = bw.book_id_csv
            WHERE i.is_read = 0 AND i.rating = 0)
        SELECT s.user_id, c.item_idx, r.role
        FROM shelved s JOIN cat c USING (work_key) JOIN roles r USING (user_id)
        ANTI JOIN '{P / "user_work.parquet"}' uw ON uw.user_id = s.user_id AND uw.work_key = s.work_key
        WHERE r.role IN ('train', 'val')""").df()
    hist.to_parquet(out / "hist.parquet", index=False)
    tbr.to_parquet(out / "tbr.parquet", index=False)

    rated = hist[hist.rating > 0]
    n_rated = rated.groupby("user_id").size()
    rng = np.random.default_rng(8000 + seed)
    train_ok = np.sort(n_rated[n_rated.index.isin(hist.user_id[hist.role == "train"]) & (n_rated >= 5)].index)
    stack = rng.choice(train_ok, size=min(N_STACK, len(train_ok)), replace=False)
    users = pd.DataFrame({"user_id": np.sort(hist.user_id.unique())})
    role = users.user_id.map(hist.drop_duplicates("user_id").set_index("user_id").role)
    users["group"] = np.where(role == "train", "fit", "val")
    users.loc[users.user_id.isin(stack), "group"] = "stack"
    val_ids = users.user_id[users.group == "val"].to_numpy()
    tune = np.random.default_rng(9000 + seed).random(len(val_ids)) < 0.5
    users.loc[users.user_id.isin(val_ids[tune]), "group"] = "val_tune"
    users.loc[users.group == "val", "group"] = "val_report"
    users.to_parquet(out / "users.parquet", index=False)

    tgt = rated[rated.user_id.isin(users.user_id[users.group != "fit"])]
    h = make_holdout(tgt[["user_id", "item_idx"]], cfg["holdout"]["min_pos"], cfg["holdout"]["frac_hidden"], 3100 + seed)
    h = h.merge(tgt[["user_id", "item_idx", "rating"]], on=["user_id", "item_idx"])
    h.to_parquet(out / "rating_holdout.parquet", index=False)

    rep = {"seed": seed, "hist_rows": len(hist), "tbr_rows": len(tbr),
           "tbr_users": int(tbr.user_id.nunique()),
           "groups": users.group.value_counts().to_dict(),
           "rating_holdout_users": int(h.user_id.nunique()), "rating_holdout_hidden": int(h.hidden.sum()),
           "hidden_rating_dist": h[h.hidden].rating.value_counts(normalize=True).sort_index().round(4).to_dict()}
    (cfg["paths"].reports / f"w34_data_s{seed}.json").write_text(json.dumps(rep, indent=2, default=int))
    return rep


@dataclass
class Prep:
    """Everything Weeks 3-4 need for one seed, loaded lazily."""
    cfg: dict
    seed: int = 0

    @cached_property
    def dir(self):
        return folder(self.cfg, self.seed)

    @cached_property
    def cat(self) -> pd.DataFrame:
        return load_catalog(self.cfg, self.seed)

    @property
    def n_items(self) -> int:
        return len(self.cat)

    @cached_property
    def hist(self) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "hist.parquet")

    @cached_property
    def tbr(self) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "tbr.parquet")

    @cached_property
    def users(self) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "users.parquet")

    @cached_property
    def rh(self) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "rating_holdout.parquet")

    def group(self, name: str) -> np.ndarray:
        return np.sort(self.users.user_id[self.users.group == name].to_numpy())

    @cached_property
    def fit_hist(self) -> pd.DataFrame:
        return self.hist[self.hist.user_id.isin(self.group("fit"))]

    def matrix(self, which: str = "read", users: np.ndarray | None = None) -> tuple[sp.csr_matrix, np.ndarray]:
        """users x items from fit users. which: read (binary) | pos (binary, >=4) | rating (stars, rated only)."""
        h = self.fit_hist if users is None else self.hist[self.hist.user_id.isin(users)]
        if which == "pos":
            h = h[h.rating >= self.cfg["positive"]["min_rating"]]
        elif which == "rating":
            h = h[h.rating > 0]
        uids, row = np.unique(h.user_id.to_numpy(), return_inverse=True)
        val = h.rating.to_numpy(np.float32) if which == "rating" else np.ones(len(h), np.float32)
        X = sp.csr_matrix((val, (row, h.item_idx.to_numpy())), shape=(len(uids), self.n_items))
        return X, uids

    @cached_property
    def liked_holdout(self) -> pd.DataFrame:
        """Week-2 protocol hold-out (val users, liked books only)."""
        return load_holdout(self.cfg, "val", self.seed)

    def per_user(self, df: pd.DataFrame, users: np.ndarray, col: str | None = None) -> list[np.ndarray]:
        g = {u: (d.item_idx.to_numpy(np.int32) if col is None else d[col].to_numpy())
             for u, d in df[df.user_id.isin(users)].groupby("user_id")}
        empty = np.empty(0, np.int32 if col is None else np.float32)
        return [g.get(u, empty) for u in users]
