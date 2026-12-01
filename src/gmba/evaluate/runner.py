"""Evaluate any Recommender on a fixed observed/hidden hold-out."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..recommend.base import Recommender
from ..recommend.rerank import series_matrix
from .metrics import catalog_coverage, user_metrics


@dataclass
class EvalSet:
    user_ids: np.ndarray
    observed: list[np.ndarray]
    hidden: list[np.ndarray]

    @classmethod
    def from_holdout(cls, h: pd.DataFrame, max_users: int | None = None, seed: int = 5000) -> "EvalSet":
        users = np.sort(h.user_id.unique())
        if max_users and len(users) > max_users:
            users = np.sort(np.random.default_rng(seed).choice(users, size=max_users, replace=False))
        h = h[h.user_id.isin(users)].sort_values("user_id", kind="stable")
        obs = {u: g.item_idx.to_numpy(np.int32) for u, g in h[~h.hidden].groupby("user_id")}
        hid = {u: g.item_idx.to_numpy(np.int32) for u, g in h[h.hidden].groupby("user_id")}
        empty = np.empty(0, dtype=np.int32)
        return cls(users, [obs.get(u, empty) for u in users], [hid[u] for u in users])

    def __len__(self) -> int:
        return len(self.user_ids)


def _backfill(recs: np.ndarray, n_model: int, observed: np.ndarray, k: int) -> np.ndarray:
    if n_model >= k:
        return recs
    taken = set(observed.tolist()) | set(recs[:n_model].tolist())
    out = recs.copy()
    j, cand = n_model, 0
    while j < k:                              # item_idx order == popularity order
        if cand not in taken:
            out[j] = cand
            j += 1
        cand += 1
    return out


class _Acc:
    """Accumulates per-user metrics for one list variant (pure or backfilled)."""

    def __init__(self, n_users: int, k: int):
        self.rows, self.recs = [], np.full((n_users, k), -1, dtype=np.int32)
        self.tier_hidden = {t: 0 for t in ("head", "torso", "tail")}
        self.tier_hits = dict(self.tier_hidden)


def evaluate(rec: Recommender, es: EvalSet, catalog: pd.DataFrame, k: int = 10,
             backfill: bool | None = None) -> dict:
    """Returns {"pure": (summary, per_user), "backfill": (summary, per_user)}.

    pure      only items the model scored (> 0); empty slots count as misses
    backfill  empty slots filled with the most popular unread books
    ``backfill`` restricts the output to one variant when given.
    """
    n_items = len(catalog)
    Z = series_matrix(catalog)
    genre = pd.factorize(catalog.primary_genre)[0]
    tier = catalog.pop_tier.to_numpy()
    variants = {"pure": False, "backfill": True}
    if backfill is not None:
        variants = {("backfill" if backfill else "pure"): backfill}
    acc = {v: _Acc(len(es), k) for v in variants}
    t0 = time.perf_counter()
    for n, (obs, hid) in enumerate(zip(es.observed, es.hidden)):
        recs0, n_model = rec.recommend(obs, k)
        ser = np.asarray(Z[obs].sum(axis=0)).ravel() if len(obs) else None
        for v, fill in variants.items():
            a = acc[v]
            recs = _backfill(recs0, n_model, obs, k) if fill else recs0
            a.recs[n] = recs
            m = user_metrics(recs, hid, k)
            valid = recs[recs >= 0]
            if ser is not None and len(valid):
                series_obv = float(((Z[valid] @ ser) > 0).mean())
                cross = float((~np.isin(genre[valid], genre[obs])).mean())
            else:
                series_obv = cross = np.nan
            for t in a.tier_hidden:
                in_t = hid[tier[hid] == t]
                a.tier_hidden[t] += len(in_t)
                a.tier_hits[t] += int(np.isin(in_t, valid).sum())
            m.update(user_id=es.user_ids[n], obs_size=len(obs), n_hidden=len(hid), n_model=n_model,
                     pop_pct=float((1 - valid / n_items).mean()) if len(valid) else np.nan,
                     series_obvious=series_obv, cross_genre=cross,
                     n_genres=len(np.unique(genre[valid])) if len(valid) else 0)
            a.rows.append(m)
    secs = time.perf_counter() - t0
    out = {}
    for v, a in acc.items():
        per_user = pd.DataFrame(a.rows)
        summary = {
            "model": rec.name, "lists": v, "k": k, "n_users": len(es),
            **{f"{c}@{k}": float(per_user[c].mean()) for c in ("precision", "recall", "recall_raw", "hit", "ndcg")},
            "availability_any": float((per_user.n_model >= 1).mean()),
            "availability_full": float((per_user.n_model >= k).mean()),
            "coverage": catalog_coverage(a.recs, n_items),
            "rec_pop_percentile": float(per_user.pop_pct.mean()),
            "series_obvious": float(per_user.series_obvious.mean()),
            "cross_genre_share": float(per_user.cross_genre.mean()),
            "genres_per_list": float(per_user.n_genres.mean()),
            **{f"recall_{t}": a.tier_hits[t] / a.tier_hidden[t] if a.tier_hidden[t] else np.nan
               for t in a.tier_hidden},
            "eval_seconds": secs,
        }
        out[v] = (summary, per_user)
    return out
