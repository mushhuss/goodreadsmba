"""Saved Weeks 3-4 models and a scorer for a reader's Goodreads export.

    python -m gmba --profile sample w34save                  # fit + save (about 10 min on the sample)
    python -m gmba --profile sample predict export.csv       # top-10 + scores for the to-read shelf

Everything is fitted exactly as in the evaluated runs (seed 0): base models and candidate generators on FIT
readers, Model A's stacked learners and the LTR re-ranker on STACK readers, hyper-parameters from the
committed w3_selected.json / w4_selected.json / w4_ltr.csv. So the saved models score val_report readers
with the same numbers as docs/WEEK3.md and docs/WEEK4.md (checked by `verify`).

artifacts/<profile>/model_w34/
  catalog.parquet     item_idx -> work_key, title, author, primary genre (the recommendable books)
  book2work.parquet   Goodreads book_id -> work_key, catalog works only (reads a Goodreads export)
  model_a.joblib      Stage1 base models (bias, item-kNN, MF, content kNN, book table) + GBM stars + GBM P(like)
  model_b.joblib      generators (EASE, RP3beta, iALS, rules), item-kNN, popularity, LTR re-ranker
  ease_B.npy          EASE item-item weights (float16; ~0.8 GB on the sample)
  config.json         hyper-parameters, training sizes, profile, seed
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..config import META
from . import rating as R
from . import topn as T
from .data import Prep
from .features import Books

NAME = "model_w34"
B_MODELS = ["ltr", "ease", "itemknn", "rp3", "ials", "rules", "popularity"]


def _log(msg):
    print(f"[w34save {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _slim_stage1(s1: R.Stage1, prep: Prep, books: Books) -> R.Stage1:
    """Drop the training data references; keep only what fold_in() and features() read."""
    s1.prep = SimpleNamespace(cat=prep.cat[["item_idx", "primary_genre"]].copy())
    s1.books = SimpleNamespace(genre_shares=books.genre_shares, author=books.author, series=books.series,
                               table=books.table.copy())
    for a in ("P", "E_csr"):          # training users' factors / residuals: not needed to score a new reader
        if hasattr(s1, a):
            delattr(s1, a)
    return s1


def save(cfg: dict, seed: int = 0) -> Path:
    from .exp_w4 import (LTR_VARIANTS, fit_generators, fit_model_a, ltr_candidates, ltr_classifier,
                         stack_users)
    t0 = time.perf_counter()
    rp = cfg["paths"].reports
    w3 = json.loads((rp / "w3_selected.json").read_text())
    w4 = json.loads((rp / "w4_selected.json").read_text())
    sel = json.loads((rp / "selected.json").read_text())
    ltr_hp = pd.read_csv(rp / "w4_ltr.csv").set_index("variant").loc["B8_ltr_+modelA_features+predictions"]

    prep = Prep(cfg, seed)
    books = Books(prep)
    _ = books.table
    p3 = R.Params(**{k: v for k, v in w3["params"].items() if k != "extra"}, extra=w3["params"]["extra"])
    s1 = R.Stage1(prep, books, p3)
    fp = prep.dir / "w3_frame_stack.parquet"
    fr = pd.read_parquet(fp) if fp.exists() else R.build_frame(s1, R.make_task(prep, "stack"))
    a_models = fit_model_a(fr, w3["gbm"])
    _log("Model A fitted")

    gens = fit_generators(cfg, prep, w4["B3_ease"], w4["B2_rp3beta"], w4["B5_ials"], sel, seed)
    Xread, _ = prep.matrix("read")
    Xpos, _ = prep.matrix("pos")
    k = w4["B1_itemknn"]
    Xk = Xread if k["train"] == "read" else Xpos
    itemknn = T.ItemKNN(T.item_cosine_multi(Xk, (k["shrink"],), (k["k"],))[(k["shrink"], k["k"])], "itemknn")
    popm = T.Popularity().fit(Xpos)
    pop_fit = np.asarray(Xpos.sum(axis=0)).ravel().astype(float)
    _log("Model B generators fitted")

    tr, _ = ltr_candidates(stack_users(prep), gens, popm, pop_fit, s1, a_models, "cross")
    feats = LTR_VARIANTS["B8_ltr_+modelA_features+predictions"]
    clf = ltr_classifier(float(ltr_hp.lr), int(ltr_hp.leaves)).fit(tr[feats], tr.label)
    _log(f"LTR re-ranker fitted on {tr.user_id.nunique()} stack readers ({len(tr):,} candidates)")

    out = cfg["paths"].artifacts / NAME
    out.mkdir(parents=True, exist_ok=True)
    cat = prep.cat[["item_idx", "work_key", "title", "author_id", "primary_genre", "pop_tier"]]
    cat.to_parquet(out / "catalog.parquet", index=False)
    b2w = pd.read_parquet(META / "book2work.parquet", columns=["book_id", "work_key"])
    b2w[b2w.work_key.isin(cat.work_key)].to_parquet(out / "book2work.parquet", index=False)
    np.save(out / "ease_B.npy", gens["ease"].B.astype(np.float16))
    gens["ease"].B = None
    joblib.dump({"s1": _slim_stage1(s1, prep, books), "gbm": a_models["all"][0], "clf": a_models["all"][1]},
                out / "model_a.joblib")
    joblib.dump({"gens": gens, "itemknn": itemknn, "popularity": popm, "pop_fit": pop_fit,
                 "ltr": clf, "ltr_features": feats}, out / "model_b.joblib")
    (out / "config.json").write_text(json.dumps({
        "profile": cfg["profile"], "seed": seed, "saved": time.strftime("%F %T"),
        "n_items": int(prep.n_items), "fit_readers": int(len(prep.group("fit"))),
        "stack_readers": int(len(prep.group("stack"))), "model_a": {"params": w3["params"], "gbm": w3["gbm"]},
        "model_b": {**{kk: w4[kk] for kk in ("B1_itemknn", "B2_rp3beta", "B3_ease", "B5_ials")},
                    "rules": sel, "ltr": {"lr": float(ltr_hp.lr), "leaves": int(ltr_hp.leaves), "n_features": len(feats)}},
    }, indent=2))
    _log(f"saved to {out} in {time.perf_counter() - t0:.0f}s")
    return out


# ---------------------------------------------------------------------------------------------
class Models:
    """Load a saved bundle. Readers are given as (item_idx array, star array; 0 = read but unrated)."""

    def __init__(self, path):
        path = Path(path)
        if not (path / "model_a.joblib").exists():
            raise SystemExit(f"No saved models in {path}. Run: python -m gmba --profile <profile> w34save")
        self.config = json.loads((path / "config.json").read_text())
        self.cat = pd.read_parquet(path / "catalog.parquet")
        self.n_items = len(self.cat)
        self.titles = self.cat.title.fillna("?").to_numpy()
        w2i = dict(zip(self.cat.work_key, self.cat.item_idx))
        b2w = pd.read_parquet(path / "book2work.parquet")
        self.book2item = {int(b): int(w2i[w]) for b, w in zip(b2w.book_id, b2w.work_key)}
        a = joblib.load(path / "model_a.joblib")
        self.s1, self.gbm, self.clf = a["s1"], a["gbm"], a["clf"]
        b = joblib.load(path / "model_b.joblib")
        self.gens, self.ltr, self.ltr_features = b["gens"], b["ltr"], b["ltr_features"]
        self.gens["ease"].B = np.load(path / "ease_B.npy").astype(np.float32)
        self.popm, self.pop_fit = b["popularity"], b["pop_fit"]
        self.b_models = {"ease": self.gens["ease"], "itemknn": b["itemknn"], "rp3": self.gens["rp3"],
                         "ials": self.gens["ials"], "rules": self.gens["rules"], "popularity": self.popm}

    # -- input -------------------------------------------------------------------------------------
    def from_export(self, csv) -> dict:
        """Goodreads 'Export Library' CSV -> read history (catalog books) and to-read shelf."""
        df = pd.read_csv(csv)
        shelf = df["Exclusive Shelf"].fillna("read") if "Exclusive Shelf" in df else pd.Series("read", index=df.index)
        df["item"] = df["Book Id"].astype(int).map(self.book2item)
        rd = df[(shelf == "read") & df.item.notna()].drop_duplicates("item")
        tbr = df[(shelf == "to-read") & df.item.notna()]
        return {"items": rd.item.to_numpy(np.int64), "ratings": rd["My Rating"].fillna(0).to_numpy(float),
                "tbr": np.setdiff1d(tbr.item.to_numpy(np.int64), rd.item.to_numpy(np.int64)),
                "rows": len(df), "read_rows": int((shelf == "read").sum())}

    def find(self, text: str, n: int = 5) -> pd.DataFrame:
        """Catalog books whose title contains `text` (case-insensitive), most popular first."""
        m = self.cat[self.cat.title.fillna("").str.contains(text, case=False, regex=False)]
        return m.sort_values("item_idx").head(n)[["item_idx", "title", "primary_genre"]]

    def _reader(self, items, ratings):
        items = np.asarray(items, np.int64)
        ratings = np.asarray(ratings, float)
        o = np.argsort(items)
        items, ratings = items[o], ratings[o]
        X = sp.csr_matrix((np.ones(len(items), np.float32), (np.zeros(len(items), int), items)), shape=(1, self.n_items))
        Rm = sp.csr_matrix((ratings.astype(np.float32), (np.zeros(len(items), int), items)), shape=(1, self.n_items))
        Rm.eliminate_zeros()
        return SimpleNamespace(users=np.array([0]), X=X, R=Rm, obs=[items], hidden=[np.empty(0, np.int64)],
                               tbr=[np.empty(0, np.int64)], _ser=None)

    # -- Model A -----------------------------------------------------------------------------------
    def score(self, items, ratings, targets) -> pd.DataFrame:
        """Model A: predicted stars, P(like) and the most similar book the reader rated, for each target book."""
        targets = np.asarray(targets, np.int64)
        u = self.s1.fold_in(np.asarray(items, np.int64), np.asarray(ratings, float))
        f = pd.DataFrame(self.s1.features(u, targets))
        stars = np.clip(self.gbm.predict(f[R.FEATURES]), 1, 5)
        pl = self.clf.predict_proba(f[R.FEATURES])[:, 1]
        raw = self.s1.knn_raw(u, targets)
        why = []
        for j in range(len(targets)):
            if raw is None:
                why.append("-")
                continue
            sim = raw[0][j] * raw[1][j] / (raw[1][j] + self.s1.p.knn_shrink)
            jj = int(np.argmax(sim))
            why.append(f"{self.titles[u['items'][jj]]} ({int(u['r'][jj])}★)" if sim[jj] > 0 else "-")
        return pd.DataFrame({"item_idx": targets, "title": self.titles[targets], "pred_stars": stars.round(2),
                             "p_like": pl.round(3), "most_similar_rated": why}).sort_values("p_like", ascending=False)

    # -- Model B -----------------------------------------------------------------------------------
    def recommend(self, items, ratings, k: int = 10, model: str = "ltr") -> pd.DataFrame:
        """Model B: top-k unread catalog books. model: ltr (best) | ease | itemknn | rp3 | ials | rules | popularity."""
        from .exp_w4 import ltr_candidates, top_lists
        eu = self._reader(items, ratings)
        if model == "ltr":
            df, _ = ltr_candidates(eu, self.gens, self.popm, self.pop_fit, self.s1,
                                   {"all": (self.gbm, self.clf)}, "all")
            df["score"] = self.ltr.predict_proba(df[self.ltr_features])[:, 1]
            top = df.sort_values("score", ascending=False, kind="stable").head(k)
            rec, score = top.item_idx.to_numpy(), top.score.to_numpy()
        else:
            rec = top_lists(self.b_models[model], eu, self.pop_fit)[0, :k]
            score = np.full(len(rec), np.nan)
        return pd.DataFrame({"rank": np.arange(1, len(rec) + 1), "item_idx": rec, "title": self.titles[rec],
                             "genre": self.cat.primary_genre.to_numpy()[rec], "score": score})


def load(cfg: dict) -> Models:
    return Models(cfg["paths"].artifacts / NAME)


def predict_from_export(cfg: dict, csv: str, k: int = 10, model: str = "ltr", books: list | None = None) -> list[str]:
    m = load(cfg)
    h = m.from_export(csv)
    lines = [f"{h['rows']} rows in export; {len(h['items'])} read books are in the model catalog "
             f"({int((h['ratings'] > 0).sum())} rated); {len(h['tbr'])} to-read books in the catalog.", ""]
    if not len(h["items"]):
        return lines + ["None of the read books are in the catalog, so there is nothing to personalise from."]
    lines += [f"Model B ({model}): top {k} recommendations", ""]
    for _, r in m.recommend(h["items"], h["ratings"], k, model).iterrows():
        lines.append(f"{r['rank']:2d}. {r.title}  [{r.genre}]")
    targets = list(h["tbr"])
    for b in books or []:
        f = m.find(b, 1)
        if len(f):
            targets.append(int(f.item_idx.iat[0]))
        else:
            lines += ["", f"(no catalog book matches “{b}”)"]
    if targets:
        lines += ["", "Model A: how much you'd like your to-read / chosen books", ""]
        sc = m.score(h["items"], h["ratings"], np.unique(targets))
        for _, r in sc.head(25).iterrows():
            lines.append(f"  {r.p_like:4.0%}  {r.pred_stars:.1f}★  {r.title[:60]}   (most similar you rated: {r.most_similar_rated[:50]})")
    return lines


def verify(cfg: dict, seed: int = 0) -> dict:
    """Score the val_report readers with the LOADED bundle and compare with the committed results."""
    from .exp_w4 import Bench, _rerank, ltr_candidates, metrics, top_lists
    m = load(cfg)
    prep = Prep(cfg, seed)
    rep = pd.read_parquet(prep.dir / "w3_frame_val_report.parquet")
    stars = np.clip(m.gbm.predict(rep[R.FEATURES]), 1, 5)
    out = {"model_a_rmse_val_report": float(np.sqrt(np.mean((rep.rating - stars) ** 2)))}
    bench = Bench(cfg, seed)
    eu = bench.users("val_report", "full")
    df, _ = ltr_candidates(eu, m.gens, m.popm, m.pop_fit, m.s1, {"all": (m.gbm, m.clf)}, "all")
    li = _rerank(m.ltr, df, m.ltr_features, eu)
    out["ltr_recall@10_val_report_full"] = metrics(li, eu, bench.cat, bench.Z)[0]["recall@10"]
    li = top_lists(m.gens["ease"], eu, bench.pop)
    out["ease_fitonly_recall@10_val_report_full"] = metrics(li, eu, bench.cat, bench.Z)[0]["recall@10"]
    return out
