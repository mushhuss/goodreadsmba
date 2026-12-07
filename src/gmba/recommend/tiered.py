"""Tiered ensemble on smoothed-conviction rules: a series slot plus popularity quotas.

Slot plan for a top-10 list:
  slot 1      the next book in the reader's main series, if there is one
  popular     slots 2-4 (slots 1-4 when there is no series pick)
  mid         slots 5-7
  niche       slots 8-10
Within each tier the books with the highest smoothed-conviction score win (max over fired rules).
After the series slot the list is sorted from most to least read, so popularity falls off smoothly.

Popularity tiers are tertiles of train read counts over the RECOMMENDABLE books, i.e. the consequents
of rules with conviction > 0. Cutting on the whole catalog would put almost every rule consequent in
the top tier, because rules exist almost only among popular books.

If a tier has fewer firing candidates than its quota, the free slots go to the best remaining
conviction picks from any tier, and only then to the most-read unread books (popularity backfill).

Next in series: the series the reader has read the most books of (ties: the one read furthest), and in
it the lowest-numbered recommendable book after the furthest one read. A series is skipped when the
reader rated that furthest book 1 or 2 stars; the next series in the order is tried instead.
Goodreads has no 0-star rating: rating 0 means "read, not rated", so it does not skip a series.
Series and positions come from titles ending in "(Series, #N)" with a whole N, so novellas (#2.5) and
box sets (#1-3) are never picked. A series is identified by its name and the author.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules_rec import RulesRec

SERIES_RE = r"\(([^()]*?),?\s*#(\d+)\)\s*$"
DISLIKED = (1, 2)
TIERS = ("popular", "mid", "niche")


def parse_series(works: pd.DataFrame) -> pd.DataFrame:
    """work_key -> (sid, pos) for works whose title ends in '(Series, #N)'. works: work_key, title, author_id."""
    m = works.title.str.extract(SERIES_RE)
    ok = m[1].notna().to_numpy()
    name = m.loc[ok, 0].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    author = works.loc[ok, "author_id"].fillna(-1).astype(np.int64).astype(str)
    return pd.DataFrame({"work_key": works.loc[ok, "work_key"].to_numpy(),
                         "sid": (name + "|" + author).to_numpy(),
                         "pos": m.loc[ok, 1].astype(int).to_numpy()})


class SeriesNext:
    """Finds the next book in the reader's main series among the recommendable (catalog) books."""

    def __init__(self, catalog: pd.DataFrame, series_of_work: pd.DataFrame):
        cs = catalog[["work_key", "item_idx"]].merge(series_of_work, on="work_key")
        cs = cs.sort_values(["sid", "pos", "item_idx"], kind="stable")
        self.books = {sid: (g.pos.to_numpy(), g.item_idx.to_numpy()) for sid, g in cs.groupby("sid", sort=False)}
        self.item_sid = dict(zip(cs.item_idx, cs.sid))
        self.item_pos = dict(zip(cs.item_idx, cs.pos))

    def pick(self, history: list[tuple[str, int, int]], read_items: set) -> int:
        """history: (sid, pos, rating) for every series book the reader has read. Returns item_idx or -1."""
        per = {}                                   # sid -> [n read, furthest pos, rating of furthest]
        for sid, pos, rating in history:
            n, far, rat = per.get(sid, (0, -1, 0))
            per[sid] = (n + 1, pos, rating) if pos > far else (n + 1, far, rat)
        for sid, (_, far, rat) in sorted(per.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0])):
            if rat in DISLIKED or sid not in self.books:
                continue
            pos, items = self.books[sid]
            for p, i in zip(pos, items):
                if p > far and int(i) not in read_items:
                    return int(i)
        return -1


def reader_histories(user_work: pd.DataFrame, works_meta: pd.DataFrame, catalog: pd.DataFrame,
                     es) -> tuple[SeriesNext, list[tuple[np.ndarray, list]]]:
    """Per evaluation reader, from the FULL read history minus that reader's hidden books:
    (item_idx of every catalog book read, [(sid, pos, rating) for every series book read]).

    user_work: user_id, work_key, is_read, rating; works_meta: work_key, title, author_id; es: an EvalSet.
    """
    hist = user_work[(user_work.is_read == 1) & user_work.user_id.isin(es.user_ids)]
    sw = parse_series(works_meta[works_meta.work_key.isin(set(hist.work_key) | set(catalog.work_key))])
    nxt = SeriesNext(catalog, sw)
    hist = (hist.merge(catalog[["work_key", "item_idx"]], on="work_key", how="left")
                .merge(sw, on="work_key", how="left"))
    by_user = dict(tuple(hist.groupby("user_id")))
    out = []
    for u, obs, hid in zip(es.user_ids, es.observed, es.hidden):
        g = by_user[u]
        g = g[~g.item_idx.isin(hid)]                            # never look at the hidden books
        read = np.union1d(g.item_idx.dropna().to_numpy(np.int64), obs)
        sr = g.dropna(subset=["sid"])
        out.append((read, list(zip(sr.sid, sr.pos.astype(int), sr.rating))))
    return nxt, out


class TieredConviction:
    """k-slot lists from a fitted smoothed-conviction RulesRec.

    tiers=False gives plain conviction top-k (score order), so the series slot and the
    tier quotas can be switched on separately and their effects measured apart.
    """

    def __init__(self, base: RulesRec, reads: np.ndarray, quotas: tuple[int, ...] = (4, 3, 3),
                 tiers: bool = True, name: str | None = None):
        # tiers=False is plain top-k by the base model's own score, so any rule measure can serve as a baseline
        assert not tiers or base.measure == "conviction", "the tiers are filled by smoothed-conviction scores"
        self.base, self.reads, self.quotas, self.tiers = base, np.asarray(reads, np.float64), quotas, tiers
        self.by_reads = np.argsort(-self.reads, kind="stable")
        self.recommendable = self._recommendable()
        hi, lo = np.quantile(self.reads[self.recommendable], [2 / 3, 1 / 3])
        self.cuts = (float(hi), float(lo))
        self.tier = np.where(self.reads >= hi, 0, np.where(self.reads >= lo, 1, 2))
        self.name = name or ("tiered" if tiers else base.measure)

    def _recommendable(self) -> np.ndarray:
        b = self.base
        r1 = b.R1.tocoo()
        parts = [r1.col[r1.data > 0]]
        if len(b.cons2):
            parts.append(b.cons2[b.val2 > 0])
        return np.unique(np.concatenate(parts)).astype(np.int64)

    def _best(self, s: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
        cand = np.flatnonzero(mask & (s > 0))
        return cand[np.lexsort((cand, -s[cand]))][:n].tolist()   # ties: more popular (lower item_idx) first

    def recommend(self, observed: np.ndarray, exclude: np.ndarray, series_item: int = -1,
                  k: int = 10) -> tuple[np.ndarray, dict]:
        """observed: rule input; exclude: everything the reader has read. Returns (k item_idx, info)."""
        s = self.base.scores(observed)
        s[exclude] = 0.0
        head = [series_item] if series_item >= 0 else []
        if head:
            s[series_item] = 0.0
        n = k - len(head)
        picks, tier_short = [], 0
        if self.tiers:
            quotas = list(self.quotas)
            if head:
                quotas[0] -= 1                       # the series pick takes one popular slot
            for t, q in enumerate(quotas):
                got = self._best(s, self.tier == t, q)
                tier_short += q - len(got)
                picks += got
        if len(picks) < n:                           # best remaining conviction picks from any tier
            s[picks] = 0.0
            picks += self._best(s, np.ones(len(s), bool), n - len(picks))
        n_backfill = n - len(picks)
        if n_backfill > 0:                           # then the most-read books the reader hasn't read
            taken = set(picks) | set(np.asarray(exclude).tolist()) | set(head)
            for i in self.by_reads:
                if len(picks) == n:
                    break
                if int(i) not in taken:
                    picks.append(int(i))
        if self.tiers:
            picks.sort(key=lambda i: (-self.reads[i], i))
        return np.asarray(head + picks, dtype=np.int64), {"tier_short": tier_short, "backfill": n_backfill}
