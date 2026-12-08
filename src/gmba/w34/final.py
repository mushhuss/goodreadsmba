"""The ONE evaluation of the Weeks 3-4 finalists on the sealed test readers.

    python -m gmba --profile sample w34final_check   # dry run on val_report readers (no lock, no test data)
    python -m gmba --profile sample w34final         # the real thing: test readers, runs once, then locks

Test readers were never part of the Weeks 3-4 data (hist / tbr / rating hold-out cover train + val only), so
their inputs are built here with exactly the same queries and hold-out rules as data.build() uses for
validation readers. Models are the SAVED bundle (`w34save`): fitted on fit + stack training readers only,
every setting chosen on val_tune. Nothing is refitted or re-tuned here.

The dry run builds validation readers' inputs through the SAME code path and must reproduce the committed
val_report numbers; that checks the code without looking at a single test reader.

Writes (reports dir): final_w34_model_a.csv, final_w34_model_b.csv, FINAL_TEST_W34_LOCK.json
"""
from __future__ import annotations

import json
import subprocess
import time
from functools import cached_property

import numpy as np
import pandas as pd

from ..config import META, ROOT, connect
from ..evaluate.stats import bootstrap_mean
from ..recommend.rerank import series_matrix
from ..split import load_holdout, make_holdout, roles
from . import rating as R
from .data import Prep

FUSION = ["AR_best_rules", "B1_itemknn", "B2_rp3beta", "B3_ease", "B5_ials"]
BUNDLE_NAME = {"AR_best_rules": "rules", "B1_itemknn": "itemknn", "B2_rp3beta": "rp3", "B3_ease": "ease",
               "B5_ials": "ials", "R1_popularity": "popularity"}


def _log(msg):
    print(f"[w34final {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def role_data(cfg: dict, seed: int, role: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """hist + tbr rows for one role, with the same SQL as data.build()."""
    con = connect(cfg)
    P = cfg["paths"].processed
    cat = Prep(cfg, seed).cat
    con.register("cat", cat[["work_key", "item_idx"]])
    con.register("roles", roles(cfg, seed))
    hist = con.execute(f"""
        SELECT uw.user_id, c.item_idx, uw.rating::TINYINT AS rating, r.role
        FROM '{P / "user_work.parquet"}' uw JOIN cat c USING (work_key) JOIN roles r USING (user_id)
        WHERE r.role = '{role}'""").df()
    tbr = con.execute(f"""
        WITH shelved AS (
            SELECT DISTINCT i.user_id, bw.work_key
            FROM '{cfg["paths"].interim / "interactions.parquet"}' i
            JOIN '{META / "book2work.parquet"}' bw ON i.book_id = bw.book_id_csv
            WHERE i.is_read = 0 AND i.rating = 0)
        SELECT s.user_id, c.item_idx, r.role
        FROM shelved s JOIN cat c USING (work_key) JOIN roles r USING (user_id)
        ANTI JOIN '{P / "user_work.parquet"}' uw ON uw.user_id = s.user_id AND uw.work_key = s.work_key
        WHERE r.role = '{role}'""").df()
    return hist, tbr


class EvalPrep(Prep):
    """A Prep whose `group` reader set is built from scratch (hist, tbr, liked + rating hold-outs)."""

    def __init__(self, cfg, seed, group, role, liked_holdout, users, rating_holdout=None):
        super().__init__(cfg, seed)
        self._group, self._role, self._lh, self._users, self._rh = group, role, liked_holdout, users, rating_holdout

    @cached_property
    def _data(self):
        hist, tbr = role_data(self.cfg, self.seed, self._role)
        return hist[hist.user_id.isin(self._users)], tbr[tbr.user_id.isin(self._users)]

    @cached_property
    def hist(self):
        return self._data[0]

    @cached_property
    def tbr(self):
        return self._data[1]

    @cached_property
    def users(self):
        return pd.DataFrame({"user_id": np.sort(np.asarray(self._users)), "group": self._group})

    @cached_property
    def liked_holdout(self):
        return self._lh

    @cached_property
    def rh(self):
        if self._rh is not None:
            return self._rh
        # same rule as data.build(): >= min_pos rated catalog books, hide a random 20 % of the RATED ones
        rated = self.hist[self.hist.rating > 0]
        h = make_holdout(rated[["user_id", "item_idx"]], self.cfg["holdout"]["min_pos"],
                         self.cfg["holdout"]["frac_hidden"], 3100 + self.seed)
        return h.merge(rated[["user_id", "item_idx", "rating"]], on=["user_id", "item_idx"])


def evaluate(cfg: dict, prep: EvalPrep, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .bundle import load
    from .exp_w4 import EvalUsers, _rerank, fuse, ltr_candidates, metrics, top_lists
    m = load(cfg)
    boot = cfg["eval"]["bootstrap"]
    g = prep._group

    # ---- Model A: predict the stars of each reader's hidden rated books --------------------------
    task = R.make_task(prep, g)
    _log(f"Model A: {len(task.users):,} readers, {sum(len(t) for t in task.tgt_items):,} hidden ratings")
    fr = R.build_frame(m.s1, task)
    fr["gbm_stars"] = np.clip(m.gbm.predict(fr[R.FEATURES]), 1, 5)
    fr["p_like"] = m.clf.predict_proba(fr[R.FEATURES])[:, 1]
    fr["global_mean"] = m.s1.mu
    a_rows = []
    for name, col, prob in [("A0 global mean", "global_mean", None), ("A2 bias baseline", "base_pred", None),
                            ("A3 item-kNN", "knn_pred", None), ("A4 matrix factorisation", "mf_pred", None),
                            ("A5 content kNN", "cnt_pred", None), ("A9 stacked GBM (final, stars)", "gbm_stars", None),
                            ("A10 GBM classifier P(like)", "gbm_stars", "p_like")]:
        if name == "A0 global mean":
            y = fr.rating.to_numpy(float)
            r = {"rmse": float(np.sqrt(np.mean((y - m.s1.mu) ** 2))), "mae": float(np.mean(np.abs(y - m.s1.mu)))}
        else:
            r = R.rating_metrics(fr, col, prob)
        a_rows.append({"model": name, **r, "readers": int(fr.user_id.nunique()), "hidden_ratings": len(fr)})
        _log(f"  {name:32s} RMSE={a_rows[-1]['rmse']:.4f}")
    a = pd.DataFrame(a_rows)

    # ---- Model B: top-10 from the reader's full history, hidden liked books are the target -------
    eu = EvalUsers(prep, g, "full")
    base = Prep(cfg, seed)
    fitstack = np.concatenate([base.group("fit"), base.group("stack")])
    Xpos, _ = base.matrix("pos", users=fitstack)
    pop = np.asarray(Xpos.sum(axis=0)).ravel().astype(float)
    cat = base.cat
    Z = series_matrix(cat)
    _log(f"Model B: {len(eu.users):,} readers, {sum(len(h) for h in eu.hidden):,} hidden liked books")
    lists = {}
    for name, key in BUNDLE_NAME.items():
        lists[name] = top_lists(m.b_models[key], eu, pop)
    w = json.loads((cfg["paths"].reports / "w4_selected.json").read_text())["fusion_weights"]
    lists["B7_fusion"] = fuse({k: lists[k] for k in FUSION}, w, base.n_items)
    df, _ = ltr_candidates(eu, m.gens, m.popm, m.pop_fit, m.s1, {"all": (m.gbm, m.clf)}, "all")
    lists["B8_ltr_+modelA (final)"] = _rerank(m.ltr, df, m.ltr_features, eu)
    b_rows = []
    for name, li in lists.items():
        s, pu = metrics(li, eu, cat, Z)
        lo, hi = bootstrap_mean(pu.recall.to_numpy(), boot)
        b_rows.append({"model": name, **s, "recall_ci_lo": lo, "recall_ci_hi": hi})
        _log(f"  {name:32s} R@10={s['recall@10']:.4f}  [{lo:.3f}, {hi:.3f}]")
    return a, pd.DataFrame(b_rows)


def check(cfg: dict, seed: int = 0) -> dict:
    """Dry run on val_report readers through the same code path. Touches no test data."""
    base = Prep(cfg, seed)
    users = base.group("val_report")
    # 1) our role_data() must give exactly the rows data.build() stored for these readers
    p = EvalPrep(cfg, seed, "val_report", "val", base.liked_holdout, users, rating_holdout=base.rh)
    key = ["user_id", "item_idx"]
    for name, ours, theirs in [("hist", p.hist, base.hist[base.hist.user_id.isin(users)]),
                               ("tbr", p.tbr, base.tbr[base.tbr.user_id.isin(users)])]:
        a, b = ours.sort_values(key)[key].to_numpy(), theirs.sort_values(key)[key].to_numpy()
        assert a.shape == b.shape and (a == b).all(), f"{name} differs from the stored Weeks 3-4 data"
        _log(f"{name}: identical to stored data ({len(a):,} rows)")
    # 2) with the stored hold-outs the numbers must equal the committed val_report results
    a, b = evaluate(cfg, p, seed)
    out = {"model_a_rmse (expect ~0.763)": float(a.set_index("model").loc["A9 stacked GBM (final, stars)", "rmse"]),
           "ltr_recall@10 (expect ~0.444)": float(b.set_index("model").loc["B8_ltr_+modelA (final)", "recall@10"]),
           "ease_recall@10 (expect ~0.391)": float(b.set_index("model").loc["B3_ease", "recall@10"])}
    # 3) a freshly drawn rating hold-out (the path test readers take) should land close to it
    p2 = EvalPrep(cfg, seed, "val_report", "val", base.liked_holdout, users)
    p2._data = p._data
    task = R.make_task(p2, "val_report")
    from .bundle import load
    m = load(cfg)
    fr = R.build_frame(m.s1, task)
    out["model_a_rmse_fresh_holdout (expect close)"] = float(
        np.sqrt(np.mean((fr.rating - np.clip(m.gbm.predict(fr[R.FEATURES]), 1, 5)) ** 2)))
    a.to_csv(cfg["paths"].reports / "final_w34_check_model_a.csv", index=False)
    b.to_csv(cfg["paths"].reports / "final_w34_check_model_b.csv", index=False)
    return out


def final(cfg: dict, seed: int = 0, force: bool = False) -> dict:
    rp = cfg["paths"].reports
    lock = rp / "FINAL_TEST_W34_LOCK.json"
    if lock.exists() and not force:
        raise SystemExit(f"Weeks 3-4 final test already run ({lock}). Use --force only with a logged reason.")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    lock.write_text(json.dumps({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "git_sha": sha,
                                "models": "saved bundle artifacts/<profile>/model_w34"}, indent=2))
    test_users = roles(cfg, seed).query("role == 'test'").user_id.to_numpy()
    lh = load_holdout(cfg, "test", seed, final=True)
    p = EvalPrep(cfg, seed, "test", "test", lh, test_users)
    a, b = evaluate(cfg, p, seed)
    a.to_csv(rp / "final_w34_model_a.csv", index=False)
    b.to_csv(rp / "final_w34_model_b.csv", index=False)
    meta = json.loads(lock.read_text())
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    lock.write_text(json.dumps(meta, indent=2))
    return {"model_a": a[["model", "rmse", "mae", "auc_like"]].round(4).to_dict("records"),
            "model_b": b[["model", "recall@10", "ndcg@10", "hit@10", "tbr_hit10", "coverage"]].round(4).to_dict("records")}
