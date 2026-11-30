"""Week 3 experiments: Model A, "how much would this reader like this book?"

Protocol (declared before running):
  * fit      base components on FIT users only.
  * train    stacked models on the hidden ratings of the 3,000 STACK users (never in any base fit).
  * select   every hyper-parameter on VAL_TUNE (half of the validation users), by RMSE.
  * report   every number on VAL_REPORT (the other half), which no choice has looked at.
  * robust   re-run the selected configuration on seeds 1 and 2 (different train/val users).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import viz
from ..evaluate.stats import paired_bootstrap
from . import rating as R
from .data import Prep
from .features import Books

plt = viz.plt


def _log(msg):
    print(f"[w3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.clip(p, 1, 5) - y) ** 2)))


# ---------------------------------------------------------------------------------------------
# 1. Tune the base components (val_tune)
# ---------------------------------------------------------------------------------------------
def tune_components(prep: Prep, books: Books, task: R.Task) -> tuple[R.Params, pd.DataFrame]:
    rows = []
    y = np.concatenate(task.tgt_ratings).astype(float)
    best = R.Params()
    # (a) bias regularisation
    for li in (2, 5, 10, 25, 50):
        for lu in (1, 5, 10):
            s1 = R.Stage1(prep, books, R.Params(lam_item=li, lam_user=lu), verbose=False, light=True)
            p = np.concatenate([s1.mu + s1.fold_in(o, r.astype(float))["b_u"] + s1.bi[t]
                                for o, r, t in zip(task.obs_items, task.obs_ratings, task.tgt_items)])
            rows.append({"component": "A2_bias", "lam_item": li, "lam_user": lu, "rmse": _rmse(y, p)})
    b = min((r for r in rows if r["component"] == "A2_bias"), key=lambda r: r["rmse"])
    best.lam_item, best.lam_user = b["lam_item"], b["lam_user"]
    _log(f"bias: {b}")
    s1 = R.Stage1(prep, books, best, verbose=False, light=True)
    fus = [s1.fold_in(o, r.astype(float)) for o, r in zip(task.obs_items, task.obs_ratings)]
    bases = [s1.mu + fu["b_u"] + s1.bi[t] for fu, t in zip(fus, task.tgt_items)]
    # (b) item-kNN: neighbourhood size k and similarity shrinkage
    ks, shrinks = (5, 10, 20, 40, 80, 160), (0, 10, 50, 200)
    preds = {(k, s): [] for k in ks for s in shrinks}
    for fu, t, base in zip(fus, task.tgt_items, bases):
        raw = s1.knn_raw(fu, t)
        for k in ks:
            for s in shrinks:
                preds[(k, s)].append(s1.knn_from_raw(raw, fu["e"], base, k, s)[0])
    for (k, s), p in preds.items():
        rows.append({"component": "A3_knn", "k": k, "shrink": s, "rmse": _rmse(y, np.concatenate(p))})
    b = min((r for r in rows if r["component"] == "A3_knn"), key=lambda r: r["rmse"])
    best.knn_k, best.knn_shrink = b["k"], b["shrink"]
    _log(f"knn: {b}")
    # (c) matrix factorisation: rank f and weighted-lambda
    for f in (8, 32, 64):
        for lam in (0.03, 0.1, 0.3):
            P, Q = R.als_factors(s1.E_csr, f, lam)
            p = []
            for fu, t, base in zip(fus, task.tgt_items, bases):
                it, e = fu["items"], fu["e"]
                if len(it):
                    Qo = Q[it]
                    pu = np.linalg.solve(Qo.T @ Qo + lam * len(it) * np.eye(f), Qo.T @ e)
                    p.append(base + Q[t] @ pu)
                else:
                    p.append(base)
            rows.append({"component": "A4_mf", "f": f, "lam": lam, "rmse": _rmse(y, np.concatenate(p))})
            _log(f"mf f={f} lam={lam}: {rows[-1]['rmse']:.4f}")
    b = min((r for r in rows if r["component"] == "A4_mf"), key=lambda r: r["rmse"])
    best.mf_f, best.mf_lam = b["f"], b["lam"]
    # (d) content kNN: which text (shelf tags vs description) and k
    for kind in ("shelves", "description"):
        s1.Ecnt = books.embedding(kind)
        for k in (5, 10, 20, 50, 100):
            p = np.concatenate([_cnt_only(s1, fu, t, base, k) for fu, t, base in zip(fus, task.tgt_items, bases)])
            rows.append({"component": "A5_content", "text": kind, "k": k, "rmse": _rmse(y, p)})
    b = min((r for r in rows if r["component"] == "A5_content"), key=lambda r: r["rmse"])
    best.cnt_k = b["k"]
    best.extra = {"cnt_kind": b["text"]}
    _log(f"content: {b}")
    return best, pd.DataFrame(rows)


def _cnt_only(s1, fu, t, base, k):
    it, e = fu["items"], fu["e"]
    if not len(it):
        return base
    cs = s1.Ecnt[t] @ s1.Ecnt[it].T
    cs = np.where(cs > 0, cs, 0.0)
    if cs.shape[1] > k:
        thr = -np.partition(-cs, k - 1, axis=1)[:, k - 1:k]
        cs = np.where(cs >= thr, cs, 0.0)
    w = cs.sum(axis=1)
    return base + np.divide(cs @ e, w, out=np.zeros(len(t)), where=w > 0)


# ---------------------------------------------------------------------------------------------
# 2. Stacked models
# ---------------------------------------------------------------------------------------------
def gbr(lr=0.1, leaves=31, l2=0.0, **kw):
    return HistGradientBoostingRegressor(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2,
                                         min_samples_leaf=40, max_iter=2000, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=50, random_state=0, **kw)


def gbc(lr=0.1, leaves=31, l2=0.0):
    return HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2,
                                          min_samples_leaf=40, max_iter=2000, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=50, random_state=0)


def linear(alpha):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=alpha))


def forest(leaf):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         RandomForestRegressor(n_estimators=200, min_samples_leaf=leaf, max_features=0.33,
                                               n_jobs=-1, random_state=0))


def fit_stack(train: pd.DataFrame, tune: pd.DataFrame, feats=R.FEATURES) -> tuple[dict, pd.DataFrame]:
    """Tune each stacked learner on val_tune; return fitted best models + the grid."""
    Xtr, ytr, Xtu, ytu = train[feats], train.rating.to_numpy(float), tune[feats], tune.rating.to_numpy(float)
    grid, best = [], {}

    def consider(name, model, hp, target="raw"):
        t0 = time.perf_counter()
        yy = ytr - train.base_pred.to_numpy() if target == "resid" else ytr
        model.fit(Xtr, yy)
        p = model.predict(Xtu) + (tune.base_pred.to_numpy() if target == "resid" else 0)
        rec = {"model": name, **hp, "target": target, "rmse_tune": _rmse(ytu, p), "fit_s": time.perf_counter() - t0,
               "n_iter": getattr(model, "n_iter_", None)}
        grid.append(rec)
        if name not in best or rec["rmse_tune"] < best[name][1]["rmse_tune"]:
            best[name] = (model, rec)

    for a in (0.1, 1, 10, 100):
        consider("A7_ridge", linear(a), {"alpha": a})
    for leaf in (5, 20, 50):
        consider("A8_forest", forest(leaf), {"min_samples_leaf": leaf})
    for lr in (0.03, 0.1):
        for leaves in (15, 31, 63):
            for l2 in (0.0, 1.0):
                consider("A9_gbm", gbr(lr, leaves, l2), {"lr": lr, "leaves": leaves, "l2": l2})
    hp = {k: best["A9_gbm"][1][k] for k in ("lr", "leaves", "l2")}
    consider("A9r_gbm_resid", gbr(**hp), hp, target="resid")
    return best, pd.DataFrame(grid)


# ---------------------------------------------------------------------------------------------
def run(cfg: dict, seed: int = 0) -> dict:
    t0 = time.perf_counter()
    rp = cfg["paths"].reports
    fg = cfg["paths"].figures
    prep = Prep(cfg, seed)
    books = Books(prep)
    _ = books.table
    tasks = {g: R.make_task(prep, g) for g in ("stack", "val_tune", "val_report")}
    _log({g: (len(t.users), int(sum(len(x) for x in t.tgt_items))) for g, t in tasks.items()})

    params, tune_df = tune_components(prep, books, tasks["val_tune"])
    tune_df.to_csv(rp / "w3_tuning_components.csv", index=False)
    s1 = R.Stage1(prep, books, params)
    frames = {}
    for g, t in tasks.items():
        frames[g] = R.build_frame(s1, t)
        frames[g].to_parquet(prep.dir / f"w3_frame_{g}.parquet", index=False)
        _log(f"frame {g}: {frames[g].shape}")
    tr, tu, rep = frames["stack"], frames["val_tune"], frames["val_report"]

    best, grid = fit_stack(tr, tu)
    grid.to_csv(rp / "w3_tuning_stack.csv", index=False)
    hp = {k: best["A9_gbm"][1][k] for k in ("lr", "leaves", "l2")}
    _log(f"gbm hp {hp}")
    clf = gbc(**hp).fit(tr[R.FEATURES], tr.rating >= 4)

    # predictions on val_report (and on the stack rows = "training error")
    def add_preds(df):
        df = df.copy()
        df["A0_global_mean"] = s1.mu
        df["A1_book_mean"] = df.fit_mean_shr
        df["A1b_goodreads_avg"] = df.gr_avg.fillna(s1.mu)
        df["A2_baseline"] = df.base_pred
        df["A3_item_knn"] = df.knn_pred
        df["A4_mf"] = df.mf_pred
        df["A5_content_knn"] = df.cnt_pred
        df["A6_average"] = df[["knn_pred", "mf_pred", "cnt_pred"]].mean(axis=1)
        for name in ("A7_ridge", "A8_forest", "A9_gbm"):
            df[name] = best[name][0].predict(df[R.FEATURES])
        df["A9r_gbm_resid"] = df.base_pred + best["A9r_gbm_resid"][0].predict(df[R.FEATURES])
        df["P_like"] = clf.predict_proba(df[R.FEATURES])[:, 1]
        return df

    rep, trp = add_preds(rep), add_preds(tr)
    models = ["A0_global_mean", "A1_book_mean", "A1b_goodreads_avg", "A2_baseline", "A3_item_knn", "A4_mf",
              "A5_content_knn", "A6_average", "A7_ridge", "A8_forest", "A9_gbm", "A9r_gbm_resid"]
    rows = []
    for m in models:
        r = {"model": m, **R.rating_metrics(rep, m), "rmse_train": _rmse(trp.rating.to_numpy(), trp[m].to_numpy())}
        if m == "A0_global_mean":
            r.update(auc_like=0.5, concordance=0.5)
        rows.append(r)
    rows.append({"model": "A10_gbm_classifier_P(like)", **R.rating_metrics(rep, "A9_gbm", prob="P_like"),
                 "rmse": np.nan, "mae": np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(rp / "w3_models.csv", index=False)
    _log("\n" + res.round(4).to_string())

    # paired bootstrap (per-user mean squared error) vs the book-mean baseline and vs the best single model
    boots = []
    for ref in ("A1_book_mean", "A2_baseline", "A3_item_knn"):
        for m in ("A3_item_knn", "A6_average", "A7_ridge", "A9_gbm"):
            if m == ref:
                continue
            a, b = R.per_user_se(rep, m), R.per_user_se(rep, ref)
            boots.append({"model": m, "vs": ref, **paired_bootstrap(a.to_numpy(), b.to_numpy(), 1000)})
    pd.DataFrame(boots).to_csv(rp / "w3_bootstrap.csv", index=False)

    # ablation: drop one feature group at a time (and metadata-only / no-integration models)
    abl = []
    variants = {f"- {g}": [c for c in R.FEATURES if c not in cols] for g, cols in R.FEATURE_GROUPS.items()}
    variants["- integrated (Goodreads-wide stats, pages, year)"] = [c for c in R.FEATURES if c not in R.INTEG_FEATS]
    variants["book + user features only (no collaborative signal)"] = R.BOOK_FEATS + R.USER_FEATS
    variants["collaborative only (A2-A4 outputs)"] = ["base_pred", "knn_pred", "knn_wsum", "knn_n", "knn_maxsim", "mf_pred"]
    for name, cols in variants.items():
        m = gbr(**hp).fit(tr[cols], tr.rating)
        abl.append({"variant": name, "n_features": len(cols), "rmse": _rmse(rep.rating.to_numpy(), m.predict(rep[cols]))})
    abl = pd.DataFrame(abl)
    abl["delta_vs_full"] = abl.rmse - res.set_index("model").loc["A9_gbm", "rmse"]
    abl.to_csv(rp / "w3_ablation.csv", index=False)

    # permutation importance (grouped by feature) on a val_report subsample
    sub = rep.sample(min(20000, len(rep)), random_state=0)
    base_rmse = _rmse(sub.rating.to_numpy(), best["A9_gbm"][0].predict(sub[R.FEATURES]))
    imp = []
    rng = np.random.default_rng(0)
    for c in R.FEATURES:
        Xp = sub[R.FEATURES].copy()
        Xp[c] = rng.permutation(Xp[c].to_numpy())
        imp.append({"feature": c, "rmse_increase": _rmse(sub.rating.to_numpy(), best["A9_gbm"][0].predict(Xp)) - base_rmse,
                    "group": next(g for g, cols in R.FEATURE_GROUPS.items() if c in cols)})
    pd.DataFrame(imp).sort_values("rmse_increase", ascending=False).to_csv(rp / "w3_importance.csv", index=False)

    # slices: by how much history the reader gave us, and by the book's popularity tier
    tier = prep.cat.pop_tier.to_numpy()
    rep["hist_bucket"] = pd.cut(rep.u_n_rated, [0, 9, 49, 199, 10**6], labels=["<10", "10-49", "50-199", "200+"])
    rep["tier"] = tier[rep.item_idx]
    sl = []
    for col in ("hist_bucket", "tier"):
        for g, d in rep.groupby(col, observed=True):
            for m in ("A1_book_mean", "A2_baseline", "A3_item_knn", "A4_mf", "A5_content_knn", "A9_gbm"):
                sl.append({"slice": col, "value": str(g), "rows": len(d), "users": d.user_id.nunique(),
                           "model": m, "rmse": _rmse(d.rating.to_numpy(), d[m].to_numpy())})
    pd.DataFrame(sl).to_csv(rp / "w3_slices.csv", index=False)

    # calibration of P(like)
    bins = pd.cut(rep.P_like, np.linspace(0, 1, 11), include_lowest=True)
    cal = rep.groupby(bins, observed=True).agg(pred=("P_like", "mean"), actual=("rating", lambda r: (r >= 4).mean()),
                                               n=("rating", "size")).reset_index(drop=True)
    cal.to_csv(rp / "w3_calibration.csv", index=False)

    tbr = tbr_test(prep, s1, tasks["val_report"], best, clf, rep)
    demo = demo_user(prep, s1, tasks["val_report"], best, clf)
    (rp / "w3_demo.md").write_text(demo)

    sel = {"seed": seed, "params": {**params.__dict__}, "gbm": hp,
           "ridge_alpha": best["A7_ridge"][1]["alpha"], "forest_leaf": best["A8_forest"][1]["min_samples_leaf"]}
    (rp / "w3_selected.json").write_text(json.dumps(sel, indent=2, default=str))
    figures(cfg, res, tune_df, abl, pd.DataFrame(sl), cal, tbr, pd.read_csv(rp / "w3_importance.csv"))
    _log(f"done in {time.perf_counter() - t0:.0f}s")
    return {"models": res.set_index("model")[["rmse", "auc_like", "concordance"]].round(4).to_dict("index")}


# ---------------------------------------------------------------------------------------------
# 3. The professor's test: predicted ratings for books on the reader's "want to read" shelf
# ---------------------------------------------------------------------------------------------
def tbr_test(prep: Prep, s1: R.Stage1, task: R.Task, best: dict, clf, rep: pd.DataFrame, per_user: int = 10) -> pd.DataFrame:
    """For each val_report reader, up to 10 want-to-read books vs 10 popularity-matched and 10 random unseen books.

    A model that understands the reader should score the books they CHOSE to shelve above books of the same
    popularity they ignored. Comparing against popularity-matched books removes the "TBR books are just
    popular" explanation.
    """
    rng = np.random.default_rng(11)
    pop = prep.cat.n_pos.to_numpy()
    nbin = 20
    qs = np.quantile(np.log1p(pop), np.linspace(0, 1, nbin + 1)[1:-1])
    bin_of = np.searchsorted(qs, np.log1p(pop))
    by_bin = [np.flatnonzero(bin_of == b) for b in range(nbin)]
    tbr = prep.tbr
    tb = {u: d.item_idx.to_numpy() for u, d in tbr[tbr.user_id.isin(task.users)].groupby("user_id")}
    hist_all = {u: d.item_idx.to_numpy() for u, d in prep.hist[prep.hist.user_id.isin(task.users)].groupby("user_id")}
    targets, kinds, keep = [], [], []
    for n, u in enumerate(task.users):
        t = tb.get(u)
        if t is None or not len(t):
            targets.append(np.empty(0, np.int64)); kinds.append(np.empty(0, object))
            continue
        t = rng.choice(t, size=min(per_user, len(t)), replace=False)
        seen = set(hist_all.get(u, [])) | set(tb[u])
        matched = []
        for i in t:
            for _ in range(50):
                j = int(rng.choice(by_bin[bin_of[i]]))
                if j not in seen:
                    matched.append(j); seen.add(j); break
        rand = []
        while len(rand) < len(t):
            j = int(rng.integers(len(pop)))
            if j not in seen:
                rand.append(j); seen.add(j)
        targets.append(np.concatenate([t, matched, rand]).astype(np.int64))
        kinds.append(np.array(["want_to_read"] * len(t) + ["matched_unseen"] * len(matched) + ["random_unseen"] * len(rand)))
        keep.append(u)
    df = R.build_frame(s1, task, extra_targets=targets)
    df["kind"] = np.concatenate([k for k in kinds if len(k)])
    preds = {"A1_book_mean": df.fit_mean_shr, "A2_baseline": df.base_pred, "A3_item_knn": df.knn_pred,
             "A4_mf": df.mf_pred, "A5_content_knn": df.cnt_pred,
             "A9_gbm": best["A9_gbm"][0].predict(df[R.FEATURES]),
             "A10_P_like": clf.predict_proba(df[R.FEATURES])[:, 1],
             "co_occurrence (Week-2 basket signal)": df.co_max_read,
             "popularity": df.log_pop}
    out = []
    for m, p in preds.items():
        df["_p"] = np.asarray(p)
        aucs = {"matched_unseen": [], "random_unseen": []}
        for _, d in df.groupby("user_id"):
            pos = d._p[d.kind == "want_to_read"].to_numpy()
            for neg in aucs:
                aucs[neg].append(R.auc_pos_neg(pos, d._p[d.kind == neg].to_numpy()))
        row = {"model": m, "auc_vs_matched": float(np.nanmean(aucs["matched_unseen"])),
               "auc_vs_random": float(np.nanmean(aucs["random_unseen"]))}
        for k in ("want_to_read", "matched_unseen", "random_unseen"):
            row[f"mean_{k}"] = float(df._p[df.kind == k].mean())
        out.append(row)
    res = pd.DataFrame(out)
    # what the model says the reader will think of their want-to-read books vs books they actually read
    gb = best["A9_gbm"][0].predict(df[R.FEATURES])
    pl = clf.predict_proba(df[R.FEATURES])[:, 1]
    summ = {"users": len(keep), "tbr_books_scored": int((df.kind == "want_to_read").sum()),
            "pred_stars_tbr": float(gb[df.kind == "want_to_read"].mean()),
            "pred_stars_matched": float(gb[df.kind == "matched_unseen"].mean()),
            "pred_stars_random": float(gb[df.kind == "random_unseen"].mean()),
            "pred_stars_hidden_read": float(rep.A9_gbm.mean()), "actual_stars_hidden_read": float(rep.rating.mean()),
            "p_like_tbr": float(pl[df.kind == "want_to_read"].mean()),
            "p_like_matched": float(pl[df.kind == "matched_unseen"].mean()),
            "p_like_hidden_read": float(rep.P_like.mean()), "actual_like_hidden_read": float((rep.rating >= 4).mean())}
    res.to_csv(prep.cfg["paths"].reports / "w3_tbr.csv", index=False)
    (prep.cfg["paths"].reports / "w3_tbr_summary.json").write_text(json.dumps(summ, indent=2))
    _log("\n" + res.round(4).to_string() + "\n" + json.dumps(summ, indent=1))
    return res


def demo_user(prep: Prep, s1: R.Stage1, task: R.Task, best: dict, clf) -> str:
    """The product scenario: a reader shows us their history, picks books from their TBR shelf, we score them."""
    titles = prep.cat.title.fillna("?").str.slice(0, 60).to_numpy()
    tbr = prep.tbr
    cand = [(n, u) for n, u in enumerate(task.users)
            if 30 <= len(task.obs_items[n]) <= 80 and (tbr.user_id == u).sum() >= 8]
    n, u = cand[len(cand) // 2]
    t = np.sort(tbr.item_idx[tbr.user_id == u].to_numpy())[:12]
    fu = s1.fold_in(task.obs_items[n], task.obs_ratings[n].astype(float))
    f = pd.DataFrame(s1.features(fu, t))
    stars = np.clip(best["A9_gbm"][0].predict(f[R.FEATURES]), 1, 5)
    pl = clf.predict_proba(f[R.FEATURES])[:, 1]
    raw = s1.knn_raw(fu, t)
    lines = [f"Reader {u} (validation, report half): {len(fu['items'])} rated books in their history.", "",
             "Their highest-rated books (sample):", ""]
    o = np.argsort(-fu["r"], kind="stable")[:6]
    lines += [f"- {titles[fu['items'][j]]} ({int(fu['r'][j])}★)" for j in o]
    lines += ["", "| Want-to-read book | predicted ★ | P(like) | most similar book they rated |", "|---|---|---|---|"]
    for j in np.argsort(-pl):
        sim_j = int(np.argmax(raw[0][j] * raw[1][j] / (raw[1][j] + s1.p.knn_shrink))) if raw is not None else -1
        why = f"{titles[fu['items'][sim_j]]} ({int(fu['r'][sim_j])}★)" if sim_j >= 0 else "-"
        lines.append(f"| {titles[t[j]]} | {stars[j]:.2f} | {pl[j]:.0%} | {why} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
def robustness(cfg: dict, seeds=(1, 2)) -> pd.DataFrame:
    sel = json.loads((cfg["paths"].reports / "w3_selected.json").read_text())
    p = R.Params(**{k: v for k, v in sel["params"].items() if k != "extra"}, extra=sel["params"]["extra"])
    rows = []
    for seed in seeds:
        prep = Prep(cfg, seed)
        books = Books(prep)
        s1 = R.Stage1(prep, books, p)
        tr = R.build_frame(s1, R.make_task(prep, "stack"))
        rep = R.build_frame(s1, R.make_task(prep, "val_report"))
        g = gbr(**sel["gbm"]).fit(tr[R.FEATURES], tr.rating)
        c = gbc(**sel["gbm"]).fit(tr[R.FEATURES], tr.rating >= 4)
        rep["A9_gbm"] = g.predict(rep[R.FEATURES])
        rep["P_like"] = c.predict_proba(rep[R.FEATURES])[:, 1]
        for m, col in (("A1_book_mean", "fit_mean_shr"), ("A2_baseline", "base_pred"), ("A3_item_knn", "knn_pred"),
                       ("A4_mf", "mf_pred"), ("A5_content_knn", "cnt_pred"), ("A9_gbm", "A9_gbm")):
            rows.append({"seed": seed, "model": m, **R.rating_metrics(rep, col)})
        rows.append({"seed": seed, "model": "A10_gbm_classifier_P(like)", **R.rating_metrics(rep, "A9_gbm", prob="P_like")})
        _log(f"seed {seed} done")
    df = pd.DataFrame(rows)
    df.to_csv(cfg["paths"].reports / "w3_robustness.csv", index=False)
    return df


# ---------------------------------------------------------------------------------------------
def figures(cfg, res, tune_df, abl, sl, cal, tbr, imp):
    fg = cfg["paths"].figures
    d = res[res.rmse.notna()].sort_values("rmse", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    lab = [m.replace("_", " ", 1).replace("_", " ") for m in d.model]
    axes[0].barh(lab, d.rmse, color=viz.SERIES[0], height=0.6)
    axes[0].set(title="Error: RMSE in stars (lower is better)", xlabel="RMSE", xlim=(0.6, max(1.05, d.rmse.max() + 0.02)))
    axes[1].barh(lab, d.auc_like, color=viz.SERIES[1], height=0.6)
    axes[1].set(title="Separating liked from not: AUC", xlabel="AUC (rating ≥ 4)", xlim=(0.45, 0.9))
    axes[1].set_yticklabels([])
    viz.save(fig, fg / "w3_models.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    k = tune_df[tune_df.component == "A3_knn"]
    for j, (s, dd) in enumerate(k.groupby("shrink")):
        axes[0].semilogx(dd.k, dd.rmse, marker="o", label=f"shrink {int(s)}", color=viz.SERIES[j])
    axes[0].set(title="Item-kNN: neighbours k", xlabel="k (log)", ylabel="RMSE (val-tune)")
    axes[0].legend()
    m = tune_df[tune_df.component == "A4_mf"]
    for j, (lam, dd) in enumerate(m.groupby("lam")):
        axes[1].plot(dd.f, dd.rmse, marker="o", label=f"λ {lam}", color=viz.SERIES[j])
    axes[1].set(title="Matrix factorisation: rank", xlabel="latent factors f")
    axes[1].legend()
    c = tune_df[tune_df.component == "A5_content"]
    for j, (t, dd) in enumerate(c.groupby("text")):
        axes[2].semilogx(dd.k, dd.rmse, marker="o", label=t, color=viz.SERIES[j])
    axes[2].set(title="Content kNN: which text, k", xlabel="k (log)")
    axes[2].legend()
    viz.save(fig, fg / "w3_tuning.png")

    a = abl.sort_values("delta_vs_full")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(a.variant, a.delta_vs_full, color=[viz.SERIES[7] if v > 0 else viz.SERIES[2] for v in a.delta_vs_full], height=0.6)
    ax.axvline(0, color=viz.INK2, lw=1)
    ax.set(title="Ablation: RMSE change vs the full GBM (positive = the dropped part helped)", xlabel="Δ RMSE")
    viz.save(fig, fg / "w3_ablation.png")

    h = sl[sl.slice == "hist_bucket"]
    order = ["<10", "10-49", "50-199", "200+"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for j, (mname, dd) in enumerate(h.groupby("model", sort=False)):
        dd = dd.set_index("value").reindex(order)
        ax.plot(order, dd.rmse, marker="o", label=mname, color=viz.SERIES[j])
    ax.set(title="RMSE by how many rated books the reader gave us", xlabel="rated books in history", ylabel="RMSE")
    ax.legend(fontsize=8)
    viz.save(fig, fg / "w3_slices.png")

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=viz.GRID, lw=1)
    ax.plot(cal.pred, cal.actual, marker="o", color=viz.SERIES[0])
    ax.set(title="Calibration of P(like)", xlabel="predicted P(rating ≥ 4)", ylabel="observed share rated ≥ 4",
           xlim=(0, 1), ylim=(0, 1))
    viz.save(fig, fg / "w3_calibration.png")

    t = tbr.sort_values("auc_vs_matched")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(t))
    ax.barh(y - 0.18, t.auc_vs_matched, 0.34, label="vs popularity-matched unseen books", color=viz.SERIES[0])
    ax.barh(y + 0.18, t.auc_vs_random, 0.34, label="vs random unseen books", color=viz.SERIES[1])
    ax.axvline(0.5, color=viz.INK2, lw=1)
    ax.set_yticks(y, t.model)
    ax.set(title="Does the model score want-to-read books higher? (AUC)", xlabel="AUC (0.5 = no better than chance)",
           xlim=(0.4, 0.85))
    ax.legend(fontsize=8, loc="lower right")
    viz.save(fig, fg / "w3_tbr.png")

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    gcol = {g: viz.SERIES[j] for j, g in enumerate(R.FEATURE_GROUPS)}
    ax.barh(top.feature, top.rmse_increase, color=[gcol[g] for g in top.group], height=0.6)
    ax.set(title="GBM permutation importance (top 15)", xlabel="RMSE increase when shuffled")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=gcol[g], label=g) for g in gcol if g in set(top.group)], fontsize=8)
    viz.save(fig, fg / "w3_importance.png")
