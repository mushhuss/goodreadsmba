"""Model A: "how much would this reader like THIS book?"

Input  a reader's history: the books they read, with their star ratings (0 = read, unrated).
Output for any catalog book they name: predicted stars (1-5) and P(they rate it >= 4).

Every component is fitted on FIT users only. An evaluation user is never in the fit: their user-side
parameters (bias, latent factors) are "folded in" from their observed ratings alone, exactly as a new
user arriving with a Goodreads export would be. That is the deployment scenario we evaluate.

Components (each is also a stand-alone model in the comparison):
  A0  global mean
  A1  book mean, Bayesian-shrunk (the single best feature)
  A2  baseline predictor  mu + b_user + b_book (regularised alternating least squares)
  A3  item-kNN on baseline residuals: neighbours = the reader's own rated books most similar to the
      target (adjusted cosine over fit users, shrunk by co-rating count)
  A4  matrix factorisation of the residuals (ALS, weighted-lambda), user factors folded in
  A5  content kNN: like A3 but similarity = cosine of the books' shelf-tag embeddings
Stacked models learn on all of the above plus engineered features (see FEATURES).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from ..mining.pairs import topk_neighbors
from .data import Prep
from .features import GCOLS, Books

BOOK_FEATS = ["log_fit_n_rated", "fit_mean_shr", "fit_std", "fit_like_share", "log_pop",
              "gr_avg", "log_gr_count", "gr_share5", "gr_share12", "log_pages", "pub_year", "in_series", *GCOLS]
INTEG_FEATS = ["gr_avg", "log_gr_count", "gr_share5", "gr_share12", "log_pages", "pub_year"]
USER_FEATS = ["u_n_rated", "u_n_read", "u_mean", "u_std", "u_like_share", "u_bias"]
CF_FEATS = ["base_pred", "knn_pred", "knn_wsum", "knn_n", "knn_maxsim", "mf_pred"]
CONTENT_FEATS = ["cnt_pred", "cnt_maxsim", "cnt_aff_liked", "cnt_aff_disliked", "genre_cos"]
PERSONAL_FEATS = ["auth_n", "auth_resid", "ser_n", "ser_resid", "pgenre_n", "pgenre_resid"]
BASKET_FEATS = ["co_max", "co_sum", "co_max_read"]
FEATURES = BOOK_FEATS + USER_FEATS + CF_FEATS + CONTENT_FEATS + PERSONAL_FEATS + BASKET_FEATS
FEATURE_GROUPS = {"book": BOOK_FEATS, "user": USER_FEATS, "cf": CF_FEATS, "content": CONTENT_FEATS,
                  "personal": PERSONAL_FEATS, "basket": BASKET_FEATS}


# ---------------------------------------------------------------------------------------------
def als_factors(E: sp.csr_matrix, f: int, lam: float, iters: int = 8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """ALS with weighted-lambda regularisation on the observed entries of E (users x items)."""
    rng = np.random.default_rng(seed)
    n_u, n_i = E.shape
    P = rng.normal(0, 0.1, (n_u, f))
    Q = rng.normal(0, 0.1, (n_i, f))
    Et = E.T.tocsr()
    I = np.eye(f)

    def sweep(M, A, B):
        for r in range(M.shape[0]):
            a, b = M.indptr[r], M.indptr[r + 1]
            if a == b:
                A[r] = 0
                continue
            Bo = B[M.indices[a:b]]
            A[r] = np.linalg.solve(Bo.T @ Bo + lam * (b - a) * I, Bo.T @ M.data[a:b])

    for _ in range(iters):
        sweep(E, P, Q)
        sweep(Et, Q, P)
    return P, Q


@dataclass
class Params:
    lam_item: float = 10.0
    lam_user: float = 5.0
    knn_k: int = 30
    knn_shrink: float = 50.0
    mf_f: int = 32
    mf_lam: float = 0.05
    cnt_k: int = 20
    extra: dict = field(default_factory=dict)


class Stage1:
    """All base components, fitted on fit users."""

    def __init__(self, prep: Prep, books: Books, p: Params, verbose: bool = True, light: bool = False):
        """light=True fits only the biases and residual matrix (for fast tuning grids)."""
        self.prep, self.books, self.p = prep, books, p
        t0 = time.perf_counter()
        R, _ = prep.matrix("rating")
        R = R.tocsr()
        self.mu = float(R.data.mean())
        n_u, n_i = R.shape
        bu, bi = np.zeros(n_u), np.zeros(n_i)
        rows = np.repeat(np.arange(n_u), np.diff(R.indptr))
        cols = R.indices
        for _ in range(4):
            res = R.data - self.mu - bu[rows]
            bi = np.bincount(cols, res, n_i) / (p.lam_item + np.bincount(cols, minlength=n_i))
            res = R.data - self.mu - bi[cols]
            bu = np.bincount(rows, res, n_u) / (p.lam_user + np.bincount(rows, minlength=n_u))
        self.bi = bi
        e = R.data - self.mu - bu[rows] - bi[cols]
        E = sp.csr_matrix((e, R.indices, R.indptr), shape=R.shape)
        self.E = E.tocsc()
        self.Bn = sp.csc_matrix((np.ones_like(e), self.E.indices, self.E.indptr), shape=E.shape)
        self.enorm = np.sqrt(np.asarray(self.E.multiply(self.E).sum(axis=0)).ravel()) + 1e-9
        self.E_csr = E
        self.Ecnt = books.embedding(p.extra.get("cnt_kind", "shelves"))
        if light:
            self.P, self.Q = np.zeros((n_u, 1)), np.zeros((n_i, 1))
            self.S = sp.csr_matrix((n_i, n_i))
            return
        self.P, self.Q = als_factors(E, p.mf_f, p.mf_lam)
        Xr, _ = prep.matrix("read")
        self.S = topk_neighbors(Xr, k=200)                 # conf(j -> t), the Week-2 co-occurrence model
        self.secs = time.perf_counter() - t0
        if verbose:
            print(f"  stage1 fitted in {self.secs:.0f}s (mu={self.mu:.3f}, f={p.mf_f}, lam={p.mf_lam})", flush=True)

    # -- per-user fold-in ---------------------------------------------------------------------
    def fold_in(self, items: np.ndarray, ratings: np.ndarray) -> dict:
        rated = ratings > 0
        it, r = items[rated], ratings[rated].astype(float)
        b_u = float((r - self.mu - self.bi[it]).sum() / (self.p.lam_user + len(it))) if len(it) else 0.0
        e = r - self.mu - b_u - self.bi[it]
        if len(it):
            Qo = self.Q[it]
            p_u = np.linalg.solve(Qo.T @ Qo + self.p.mf_lam * len(it) * np.eye(self.Q.shape[1]), Qo.T @ e)
        else:
            p_u = np.zeros(self.Q.shape[1])
        return {"items": it, "r": r, "e": e, "b_u": b_u, "p_u": p_u, "read": items}

    def knn_raw(self, u: dict, targets: np.ndarray):
        it = u["items"]
        if not len(it):
            return None
        num = (self.E[:, targets].T.tocsr() @ self.E[:, it]).toarray()
        cnt = (self.Bn[:, targets].T.tocsr() @ self.Bn[:, it]).toarray()
        cos = num / np.outer(self.enorm[targets], self.enorm[it])
        return cos, cnt

    @staticmethod
    def knn_from_raw(raw, e: np.ndarray, base: np.ndarray, k: int, shrink: float):
        n = len(base)
        if raw is None:
            return base.copy(), np.zeros(n), np.zeros(n), np.zeros(n)
        cos, cnt = raw
        sim = cos * cnt / (cnt + shrink)
        sim = np.where(sim > 0, sim, 0.0)
        if sim.shape[1] > k:
            thr = -np.partition(-sim, k - 1, axis=1)[:, k - 1:k]
            sim = np.where(sim >= thr, sim, 0.0)
        w = sim.sum(axis=1)
        pred = base + np.divide(sim @ e, w, out=np.zeros(n), where=w > 0)
        return pred, w, (sim > 0).sum(axis=1), sim.max(axis=1)

    def features(self, u: dict, targets: np.ndarray, raw=None) -> dict:
        p, bt = self.p, self.books
        it, r, e = u["items"], u["r"], u["e"]
        n = len(targets)
        base = self.mu + u["b_u"] + self.bi[targets]
        f = {"base_pred": base}
        raw = raw if raw is not None else self.knn_raw(u, targets)
        f["knn_pred"], f["knn_wsum"], f["knn_n"], f["knn_maxsim"] = self.knn_from_raw(raw, e, base, p.knn_k, p.knn_shrink)
        f["mf_pred"] = base + self.Q[targets] @ u["p_u"]
        # content kNN over the reader's rated books
        if len(it):
            cs = self.Ecnt[targets] @ self.Ecnt[it].T
            cs = np.where(cs > 0, cs, 0.0)
            if cs.shape[1] > p.cnt_k:
                thr = -np.partition(-cs, p.cnt_k - 1, axis=1)[:, p.cnt_k - 1:p.cnt_k]
                cs = np.where(cs >= thr, cs, 0.0)
            w = cs.sum(axis=1)
            f["cnt_pred"] = base + np.divide(cs @ e, w, out=np.zeros(n), where=w > 0)
            f["cnt_maxsim"] = cs.max(axis=1)
        else:
            f["cnt_pred"], f["cnt_maxsim"] = base.copy(), np.zeros(n)
        liked, disliked = it[r >= 4], it[r <= 2]
        f["cnt_aff_liked"] = self.Ecnt[targets] @ _unit(self.Ecnt[liked].mean(axis=0)) if len(liked) else np.zeros(n)
        f["cnt_aff_disliked"] = self.Ecnt[targets] @ _unit(self.Ecnt[disliked].mean(axis=0)) if len(disliked) else np.zeros(n)
        G = bt.genre_shares
        gp = G[liked].mean(axis=0) if len(liked) else np.zeros(G.shape[1])
        f["genre_cos"] = (G[targets] @ gp) / (np.linalg.norm(G[targets], axis=1) * np.linalg.norm(gp) + 1e-9)
        # same author / same series / same primary genre: the reader's own residual on those books
        auth = bt.author
        f["auth_n"], f["auth_resid"] = _group_resid(auth[targets], auth[it], e, valid=auth[targets] >= 0)
        Z = bt.series
        if len(it):
            M = (Z[targets] @ Z[it].T).toarray() > 0
            cntm = M.sum(axis=1)
            f["ser_n"] = cntm
            f["ser_resid"] = np.divide(M @ e, cntm, out=np.full(n, np.nan), where=cntm > 0)
        else:
            f["ser_n"], f["ser_resid"] = np.zeros(n), np.full(n, np.nan)
        pg = self.prep.cat.primary_genre.to_numpy()
        f["pgenre_n"], f["pgenre_resid"] = _group_resid(pg[targets], pg[it], e)
        # market-basket signal (Week 1-2 co-occurrence): conf(observed book -> target)
        Sl = self.S[liked][:, targets] if len(liked) else None
        f["co_max"] = np.asarray(Sl.max(axis=0).toarray()).ravel() if Sl is not None and Sl.nnz else np.zeros(n)
        f["co_sum"] = np.asarray(Sl.sum(axis=0)).ravel() if Sl is not None else np.zeros(n)
        Sr = self.S[u["read"]][:, targets] if len(u["read"]) else None
        f["co_max_read"] = np.asarray(Sr.max(axis=0).toarray()).ravel() if Sr is not None and Sr.nnz else np.zeros(n)
        # user + book descriptors
        f.update(u_n_rated=np.full(n, len(it)), u_n_read=np.full(n, len(u["read"])),
                 u_mean=np.full(n, r.mean() if len(r) else np.nan), u_std=np.full(n, r.std() if len(r) > 1 else np.nan),
                 u_like_share=np.full(n, (r >= 4).mean() if len(r) else np.nan), u_bias=np.full(n, u["b_u"]))
        tb = bt.table
        for c in BOOK_FEATS:
            f[c] = np.log1p(tb.fit_n_rated.to_numpy()[targets]) if c == "log_fit_n_rated" else tb[c].to_numpy()[targets]
        return f


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _group_resid(tkeys, okeys, e, valid=None):
    n = len(tkeys)
    if not len(okeys):
        return np.zeros(n), np.full(n, np.nan)
    s = pd.DataFrame({"k": okeys, "e": e}).groupby("k").e.agg(["size", "mean"])
    cnt = pd.Series(tkeys).map(s["size"]).fillna(0).to_numpy()
    res = pd.Series(tkeys).map(s["mean"]).to_numpy(dtype=float)
    if valid is not None:
        cnt = np.where(valid, cnt, 0)
        res = np.where(valid, res, np.nan)
    return cnt, res


# ---------------------------------------------------------------------------------------------
@dataclass
class Task:
    """One group's rating-prediction task: per user, observed history and hidden (target) ratings."""
    users: np.ndarray
    obs_items: list
    obs_ratings: list
    tgt_items: list
    tgt_ratings: list


def make_task(prep: Prep, group: str) -> Task:
    rh = prep.rh
    users = np.intersect1d(prep.group(group), rh.user_id.unique())
    hid = rh[rh.hidden & rh.user_id.isin(users)]
    hkey = set(zip(hid.user_id, hid.item_idx))
    h = prep.hist[prep.hist.user_id.isin(users)]
    keep = np.array([k not in hkey for k in zip(h.user_id, h.item_idx)], dtype=bool)
    obs = h[keep]
    return Task(users, prep.per_user(obs, users), prep.per_user(obs, users, "rating"),
                prep.per_user(hid, users), prep.per_user(hid, users, "rating"))


def build_frame(s1: Stage1, task: Task, extra_targets: list | None = None) -> pd.DataFrame:
    """Feature rows for every (user, target) in the task (or for extra_targets instead)."""
    parts = []
    for n, u in enumerate(task.users):
        tg = task.tgt_items[n] if extra_targets is None else extra_targets[n]
        if not len(tg):
            continue
        fu = s1.fold_in(task.obs_items[n], task.obs_ratings[n].astype(float))
        f = s1.features(fu, tg)
        f["user_id"] = np.full(len(tg), u)
        f["item_idx"] = tg
        if extra_targets is None:
            f["rating"] = task.tgt_ratings[n]
        parts.append(pd.DataFrame(f))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------
def concordance(df: pd.DataFrame, col: str) -> np.ndarray:
    """Per user: P(model orders two of the user's hidden books like the user did), ties = 0.5."""
    out = []
    for _, d in df.groupby("user_id"):
        y, s = d.rating.to_numpy(), d[col].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        dy = np.sign(y[:, None] - y[None, :])
        ds = np.sign(s[:, None] - s[None, :])
        m = dy > 0
        out.append(((ds[m] > 0) + 0.5 * (ds[m] == 0)).mean())
    return np.array(out)


def rating_metrics(df: pd.DataFrame, col: str, prob: str | None = None) -> dict:
    y = df.rating.to_numpy(float)
    p = np.clip(df[col].to_numpy(float), 1, 5)
    liked = y >= 4
    out = {"rmse": float(np.sqrt(np.mean((p - y) ** 2))), "mae": float(np.mean(np.abs(p - y))),
           "auc_like": float(roc_auc_score(liked, p)) if prob is None else float(roc_auc_score(liked, df[prob])),
           "concordance": float(concordance(df.assign(_s=p), "_s").mean())}
    # decision quality of the user-facing call "you'll like it" (pred >= 3.5 stars, or P(like) >= 0.5)
    call = (df[prob].to_numpy() >= 0.5) if prob else (p >= 3.5)
    out["call_accuracy"] = float((call == liked).mean())
    out["call_precision"] = float(liked[call].mean()) if call.any() else np.nan
    out["call_dislike_recall"] = float((~call)[~liked].mean())
    if prob:
        q = df[prob].to_numpy()
        out["brier"] = float(np.mean((q - liked) ** 2))
    return out


def per_user_se(df: pd.DataFrame, col: str) -> pd.Series:
    p = np.clip(df[col].to_numpy(float), 1, 5)
    return pd.Series((p - df.rating.to_numpy()) ** 2).groupby(df.user_id.to_numpy()).mean()


def auc_pos_neg(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
