"""Stage 5: user-level partition and per-user observed/hidden hold-outs.

* Test users (20 %) are drawn once with a fixed seed and never re-drawn.
* The remaining 80 % is split train/val (75/25) under several seeds, so that
  baseline variance across splits can be reported without touching test.
* Hold-outs hide a random 20 % (min 1) of each eval user's in-catalog
  positives. They are generated once and stored, so every model is evaluated
  on identical observed/hidden sets.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import connect


def partition_users(cfg: dict) -> dict:
    con = connect(cfg)
    uw = cfg["paths"].processed / "user_work.parquet"
    users = con.execute(f"SELECT DISTINCT user_id FROM '{uw}' ORDER BY 1").fetchnumpy()["user_id"]
    is_test = np.random.default_rng(cfg["seed_test"]).random(len(users)) < cfg["frac_test"]
    df = pd.DataFrame({"user_id": users.astype(np.int32)})
    for s in cfg["seeds"]:
        draw = np.random.default_rng(1000 + s).random(len(users))
        role = np.where(draw < cfg["frac_val"], "val", "train")
        df[f"role_s{s}"] = np.where(is_test, "test", role)
    df.to_parquet(cfg["paths"].processed / "user_split.parquet", index=False)
    rep = {"users": len(df), "test_users": int(is_test.sum())}
    for s in cfg["seeds"]:
        rep[f"s{s}"] = df[f"role_s{s}"].value_counts().to_dict()
    (cfg["paths"].reports / "split.json").write_text(json.dumps(rep, indent=2))
    return rep


def roles(cfg: dict, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(cfg["paths"].processed / "user_split.parquet", columns=["user_id", f"role_s{seed}"])
    return df.rename(columns={f"role_s{seed}": "role"})


def make_holdout(pos: pd.DataFrame, min_pos: int, frac: float, seed: int) -> pd.DataFrame:
    """pos: (user_id, item_idx) positives of the target users, in-catalog only.

    Returns rows for eligible users with a boolean ``hidden`` column.
    """
    pos = pos.sort_values(["user_id", "item_idx"], kind="stable").reset_index(drop=True)
    u = pos["user_id"].to_numpy()
    key = np.random.default_rng(seed).random(len(pos))
    order = np.lexsort((key, u))
    u_sorted = u[order]
    _, starts, counts = np.unique(u_sorted, return_index=True, return_counts=True)
    rank = np.arange(len(u_sorted)) - np.repeat(starts, counts)
    n_hide = np.maximum(1, np.rint(frac * counts)).astype(int)
    out = pos.iloc[order].reset_index(drop=True)
    out["hidden"] = rank < np.repeat(n_hide, counts)
    keep = np.repeat(counts >= min_pos, counts)
    return out[keep].reset_index(drop=True)


def build_holdouts(cfg: dict, seed: int) -> dict:
    """Val (and train-sample) hold-outs for one seed; the sealed test hold-out for seed 0."""
    from .catalog import load_catalog
    con = connect(cfg)
    p = cfg["paths"].processed
    cat = load_catalog(cfg, seed)
    con.register("cat", cat[["work_key", "item_idx"]])
    con.register("roles", roles(cfg, seed))
    pos = con.execute(f"""
        SELECT uw.user_id, c.item_idx, r.role FROM '{p / "user_work.parquet"}' uw
        JOIN cat c USING (work_key) JOIN roles r USING (user_id)
        WHERE uw.is_read = 1 AND uw.rating >= {cfg['positive']['min_rating']}
    """).df()
    hcfg = cfg["holdout"]
    rep = {}
    targets = {"val": pos[pos.role == "val"]}
    train_users = pos.loc[pos.role == "train", "user_id"].unique()
    rng = np.random.default_rng(2000 + seed)
    pick = rng.choice(train_users, size=min(hcfg["train_sample_users"], len(train_users)), replace=False)
    targets["trainsample"] = pos[pos.user_id.isin(pick)]
    if seed == cfg["seeds"][0]:
        targets["test"] = pos[pos.role == "test"]
    for name, df in targets.items():
        h = make_holdout(df[["user_id", "item_idx"]], hcfg["min_pos"], hcfg["frac_hidden"], 3000 + seed)
        folder = p / "sealed" if name == "test" else p
        h.to_parquet(folder / f"holdout_{name}_s{seed}.parquet", index=False)
        n_users_all = df.user_id.nunique()
        rep[name] = {"eligible_users": int(h.user_id.nunique()), "candidate_users": int(n_users_all),
                     "hidden_items": int(h.hidden.sum()), "observed_items": int((~h.hidden).sum())}
    # Share of eval users' positives that fall outside the train catalog (unrecoverable by any model).
    allpos = con.execute(f"""
        SELECT r.role, count(*) AS n, count(c.item_idx) AS in_cat
        FROM '{p / "user_work.parquet"}' uw JOIN roles r USING (user_id)
        LEFT JOIN cat c USING (work_key)
        WHERE uw.is_read = 1 AND uw.rating >= {cfg['positive']['min_rating']} AND r.role = 'val'
        GROUP BY 1""").fetchone()
    rep["val_positive_share_in_catalog"] = allpos[2] / allpos[1]
    (cfg["paths"].reports / f"holdouts_s{seed}.json").write_text(json.dumps(rep, indent=2))
    return rep


def load_holdout(cfg: dict, name: str, seed: int, final: bool = False) -> pd.DataFrame:
    if name == "test":
        if not final:
            raise PermissionError("The test hold-out is sealed; only `gmba final` may read it.")
        return pd.read_parquet(cfg["paths"].sealed / f"holdout_test_s{seed}.parquet")
    return pd.read_parquet(cfg["paths"].processed / f"holdout_{name}_s{seed}.parquet")
