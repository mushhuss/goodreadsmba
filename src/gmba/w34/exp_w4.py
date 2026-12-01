"""Week 4 experiments: Model B, "what should this reader read next?"

Protocol (declared before running), same discipline as Week 3:
  * target     the Week-2 hold-out: 20 % of each validation reader's LIKED books hidden (unchanged, so every
               number is comparable with the Week-2 baselines and the Week 3-4 rule tuning).
  * second     the reader's "want to read" shelf (never used as input anywhere): does the list contain books the
    target   reader already intends to read?
  * inputs     "liked"  = observed liked books only (the Week-2 protocol)
               "full"   = everything the reader has read except the hidden books, with star ratings
                          (what a Goodreads export actually contains)
  * select     on VAL_TUNE by Recall@10; report on VAL_REPORT; finalists re-run on seeds 1 and 2.
  * base models are fitted on all train users (fit + stack), like the Week-2 baselines. The learning-to-rank
    re-ranker fits its candidate generators on FIT users only and learns on STACK users, so it never sees
    base-model scores for books those base models were trained on.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .. import viz
from ..evaluate.metrics import user_metrics
from ..evaluate.stats import paired_bootstrap
from ..experiments import Lab
from ..mining.fim_backend import run_mining
from ..mining.rules import generate_rules
from ..recommend.baselines import RandomRec
from ..recommend.cooccur import CooccurRec
from ..recommend.rerank import series_matrix
from ..recommend.rules_rec import RulesRec
from ..transactions import cap_baskets
from . import rating as R
from . import topn as T
from .data import Prep
from .features import Books

plt = viz.plt
L = 200          # length of every stored top list
K = 10


def _log(msg):
    print(f"[w4 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Legacy(T.TopN):
    """Wrap a Week 1-2 per-user Recommender (scores(observed) -> vector) for batch scoring."""

    def __init__(self, rec, name):
        self.rec, self.name, self.n_items = rec, name, rec.n_items

    def score(self, Xb, Rb=None):
        Xb = Xb.tocsr()
        return np.vstack([self.rec.scores(Xb.indices[Xb.indptr[r]:Xb.indptr[r + 1]]) for r in range(Xb.shape[0])])


# ---------------------------------------------------------------------------------------------
class EvalUsers:
    """Inputs, exclusions and targets for one user group under one input setting."""

    def __init__(self, prep: Prep, group: str, setting: str):
        self.prep, self.group, self.setting = prep, group, setting
        lh = prep.liked_holdout
        users = np.intersect1d(prep.group(group), lh.user_id.unique())
        lh = lh[lh.user_id.isin(users)]
        self.users = users
        self.hidden = prep.per_user(lh[lh.hidden], users)
        hist = prep.hist[prep.hist.user_id.isin(users)]
        if setting == "liked":
            obs = lh[~lh.hidden].merge(hist[["user_id", "item_idx", "rating"]], on=["user_id", "item_idx"])
        else:
            hk = set(zip(lh.user_id[lh.hidden], lh.item_idx[lh.hidden]))
            obs = hist[[k not in hk for k in zip(hist.user_id, hist.item_idx)]]
        row = np.searchsorted(users, obs.user_id.to_numpy())
        n = prep.n_items
        self.X = sp.csr_matrix((np.ones(len(obs), np.float32), (row, obs.item_idx.to_numpy())), shape=(len(users), n))
        self.R = sp.csr_matrix((obs.rating.to_numpy(np.float32), (row, obs.item_idx.to_numpy())), shape=(len(users), n))
        self.R.eliminate_zeros()
        tbr = prep.tbr[prep.tbr.user_id.isin(users)]
        self.tbr = prep.per_user(tbr, users)
        self.obs = [self.X.indices[self.X.indptr[r]:self.X.indptr[r + 1]] for r in range(len(users))]
        self._ser = None


def top_lists(model: T.TopN, eu: EvalUsers, pop: np.ndarray, batch: int = 512) -> np.ndarray:
    tie = 1e-9 * pop / pop.max()
    out = np.empty((len(eu.users), L), dtype=np.int32)
    for a in range(0, len(eu.users), batch):
        b = min(a + batch, len(eu.users))
        S = np.array(model.score(eu.X[a:b], eu.R[a:b]), dtype=np.float64)
        S += tie
        Xb = eu.X[a:b].tocoo()
        S[Xb.row, Xb.col] = -np.inf
        idx = np.argpartition(-S, L, axis=1)[:, :L]
        o = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1, kind="stable")
        out[a:b] = np.take_along_axis(idx, o, axis=1)
    return out


def metrics(lists: np.ndarray, eu: EvalUsers, cat: pd.DataFrame, Z: sp.csr_matrix) -> tuple[dict, pd.DataFrame]:
    n_items = len(cat)
    tier = cat.pop_tier.to_numpy()
    rows = []
    th = {t: [0, 0] for t in ("head", "torso", "tail")}
    if getattr(eu, "_ser", None) is None:               # per-user series profile, cached across calls
        eu._ser = [np.asarray(Z[o].sum(axis=0)).ravel() for o in eu.obs]
    ser = eu._ser
    for r, u in enumerate(eu.users):
        rec, hid = lists[r, :K], eu.hidden[r]
        m = user_metrics(rec, hid, K)
        tb = eu.tbr[r]
        m["tbr_hit"] = float(np.isin(tb, rec).any()) if len(tb) else np.nan
        m["tbr_recall50"] = float(np.isin(lists[r, :50], tb).sum() / min(50, len(tb))) if len(tb) else np.nan
        m["series_obvious"] = float(((Z[rec] @ ser[r]) > 0).mean()) if len(eu.obs[r]) else np.nan
        m["pop_pct"] = float((1 - rec / n_items).mean())
        m["user_id"] = u
        for t in th:
            ht = hid[tier[hid] == t]
            th[t][0] += len(ht)
            th[t][1] += int(np.isin(ht, rec).sum())
        rows.append(m)
    pu = pd.DataFrame(rows)
    s = {f"{c}@{K}": float(pu[c].mean()) for c in ("recall", "ndcg", "precision", "hit")}
    s.update(tbr_hit10=float(pu.tbr_hit.mean()), tbr_recall50=float(pu.tbr_recall50.mean()),
             coverage=float(len(np.unique(lists[:, :K])) / n_items), pop_pct=float(pu.pop_pct.mean()),
             series_obvious=float(pu.series_obvious.mean()),
             **{f"recall_{t}": th[t][1] / th[t][0] if th[t][0] else np.nan for t in th},
             n_users=len(pu), tbr_users=int(pu.tbr_hit.notna().sum()))
    return s, pu


def fuse(lists: dict, weights: dict, n_items: int, c: float = 60.0) -> np.ndarray:
    n = next(iter(lists.values())).shape[0]
    acc = sp.csr_matrix((n, n_items))
    for m, w in weights.items():
        if not w:
            continue
        li = lists[m]
        vals = np.tile(w / (c + 1 + np.arange(li.shape[1])), n)
        acc = acc + sp.csr_matrix((vals, (np.repeat(np.arange(n), li.shape[1]), li.ravel())), shape=(n, n_items))
    acc = acc.tocsr()
    out = np.empty((n, L), dtype=np.int32)
    for r in range(n):
        a, b = acc.indptr[r], acc.indptr[r + 1]
        o = np.argsort(-acc.data[a:b], kind="stable")[:L]
        top = acc.indices[a:b][o]
        if len(top) < L:                                 # pad with the first list's remaining items
            rest = [i for i in next(iter(lists.values()))[r] if i not in set(top)]
            top = np.concatenate([top, rest])[:L]
        out[r, :len(top)] = top
    return out


# ---------------------------------------------------------------------------------------------
class Bench:
    def __init__(self, cfg, seed=0):
        self.cfg, self.seed = cfg, seed
        self.prep = Prep(cfg, seed)
        self.cat = self.prep.cat
        self.Z = series_matrix(self.cat)
        tr = np.concatenate([self.prep.group("fit"), self.prep.group("stack")])
        self.Xread, _ = self.prep.matrix("read", users=tr)
        self.Xpos, _ = self.prep.matrix("pos", users=tr)
        self.pop = np.asarray(self.Xpos.sum(axis=0)).ravel().astype(float)
        self.eu = {}
        self.rows = []

    def users(self, group, setting):
        if (group, setting) not in self.eu:
            self.eu[(group, setting)] = EvalUsers(self.prep, group, setting)
        return self.eu[(group, setting)]

    def run(self, model, group="val_tune", setting="liked", **tags):
        t0 = time.perf_counter()
        eu = self.users(group, setting)
        li = top_lists(model, eu, self.pop)
        s, pu = metrics(li, eu, self.cat, self.Z)
        rec = {"model": model.name, "group": group, "input": setting, **tags, **s, "score_s": time.perf_counter() - t0}
        self.rows.append(rec)
        _log(f"{model.name:38s} {group:10s} {setting:5s} R@10={s['recall@10']:.4f} TBR@10={s['tbr_hit10']:.3f}")
        return li, pu, rec

    def run_lists(self, name, li, group, setting, **tags):
        eu = self.users(group, setting)
        s, pu = metrics(li, eu, self.cat, self.Z)
        rec = {"model": name, "group": group, "input": setting, **tags, **s}
        self.rows.append(rec)
        _log(f"{name:38s} {group:10s} {setting:5s} R@10={s['recall@10']:.4f} TBR@10={s['tbr_hit10']:.3f}")
        return li, pu, rec


# ---------------------------------------------------------------------------------------------
def tune(bench: Bench) -> dict:
    """Grid-search each family on val_tune (liked input). Returns {family: (best model, its tags)}."""
    best = {}

    def keep(fam, model, rec):
        if fam not in best or rec["recall@10"] > best[fam][1]["recall@10"]:
            best[fam] = (model, rec)

    X = bench.Xread
    # Item-kNN (cosine): basket definition x shrinkage x neighbourhood size
    for train, Xt in (("read", X), ("pos", bench.Xpos)):
        sims = T.item_cosine_multi(Xt, shrinks=(0, 10, 50), ks=(1, 2, 3, 5, 10, 50, 200))
        for (s, k), S in sims.items():
            m = T.ItemKNN(S, f"ItemKNN_{train}_s{s}_k{k}")
            keep("B1_itemknn", m, bench.run(m, family="itemknn", shrink=s, k=k, train=train)[2])
        del sims
    # RP3beta: alpha x beta (popularity penalty), then the other basket definition at the best setting
    for (a_, b_), W in T.rp3_multi(X, alphas=(0.5, 1.0), betas=(0.4, 0.6, 0.8, 1.0), k=200).items():
        m = T.ItemKNN(W, f"RP3beta_read_a{a_}_b{b_}")
        keep("B2_rp3beta", m, bench.run(m, family="rp3beta", alpha=a_, beta=b_, train="read")[2])
    br = best["B2_rp3beta"][1]
    W = T.rp3_multi(bench.Xpos, (br["alpha"],), (br["beta"],))[(br["alpha"], br["beta"])]
    m = T.ItemKNN(W, f"RP3beta_pos_a{br['alpha']}_b{br['beta']}")
    keep("B2_rp3beta", m, bench.run(m, family="rp3beta", alpha=br["alpha"], beta=br["beta"], train="pos")[2])
    # EASE: number of books modelled x L2 strength, then the other basket definition at the best setting
    for n_top in (10000, 20000):
        G = T.EASE.gram(X, n_top)
        for lam in (10, 30, 100, 300):
            m = T.EASE(lam, n_top, name=f"EASE_read_l{lam}_n{n_top}").fit_from_gram(G, X.shape[1])
            rec = bench.run(m, family="ease", lam=lam, n_top=n_top, train="read")[2]
            if "B3_ease" in best and rec["recall@10"] <= best["B3_ease"][1]["recall@10"]:
                del m
            else:
                keep("B3_ease", m, rec)
        del G
    be = best["B3_ease"][1]
    m = T.EASE(be["lam"], be["n_top"], name=f"EASE_pos_l{be['lam']}_n{be['n_top']}").fit(bench.Xpos)
    keep("B3_ease", m, bench.run(m, family="ease", lam=be["lam"], n_top=be["n_top"], train="pos")[2])
    # PureSVD: rank
    V = T.PureSVD.components(X, 512)
    for k in (32, 64, 128, 256, 512):
        m = T.PureSVD(V[:k], f"PureSVD_k{k}")
        keep("B4_puresvd", m, bench.run(m, family="puresvd", k=k, train="read")[2])
    # iALS: factors x confidence x regularisation
    for f in (64, 128):
        for alpha in (5, 20):
            for lam in (1, 10):
                m = T.IALS(f, alpha, lam).fit(X)
                keep("B5_ials", m, bench.run(m, family="ials", f=f, alpha=alpha, lam=lam, train="read",
                                             fit_s=m.fit_s)[2])
    # Content only: which text
    books = Books(bench.prep)
    for kind in ("shelves", "description"):
        m = T.ItemKNN(T.content_sim(books.embedding(kind), k=200), f"Content_{kind}")
        keep("B6_content", m, bench.run(m, family="content", text=kind)[2])
    return best


# ---------------------------------------------------------------------------------------------
def ar_rules_on(X: sp.csr_matrix, sel: dict, workdir, cfg) -> pd.DataFrame:
    """Mine the selected rule configuration on an arbitrary basket matrix (used for FIT-only rules)."""
    Xc = X
    if sel["cap"]:
        cap_n = int(np.quantile(np.diff(X.indptr), cfg["baskets"]["cap_quantile"]))
        Xc = cap_baskets(X.tocsr(), cap_n, 0)
    zmax = int(sel["max_ante"]) + 1
    rec = run_mining(Xc, "fpgrowth", sel["support"], zmax, workdir, cfg["mining"]["timeout_s"])
    assert rec["status"] == "ok", rec
    return generate_rules(pd.read_parquet(rec["itemsets_path"]), Xc.shape[0], Xc.shape[1], cfg["mining"]["min_conf"])


class _Ctx:
    def __init__(self, X, cat):
        self.baskets = type("B", (), {"n": X.shape[0], "X": X})()
        self.catalog = cat
        self.n_items = X.shape[1]
        self.popularity = cat.n_pos.to_numpy(np.float64)


def run(cfg: dict, seed: int = 0) -> dict:
    t0 = time.perf_counter()
    rp, fg = cfg["paths"].reports, cfg["paths"].figures
    bench = Bench(cfg, seed)
    lab = Lab(cfg)
    sel = lab.selected()
    cat = bench.cat
    c_pos, c_sel = lab.ctx(seed), lab.ctx(seed, sel.get("variant", "pos"), sel["cap"])

    # --- baselines (Week 2) and the tuned rules (Weeks 3-4 X2-X5), same harness ----------------
    rules_v1 = lab.rules(seed, s=cfg["mining"]["default_support"], zmax=2)
    from ..experiments import _ar
    baselines = [Legacy(RandomRec().fit(c_pos), "R0_random"), T.Popularity().fit(bench.Xpos),
                 Legacy(RulesRec(rules_v1, max_ante=1).fit(c_pos), "V1_rules"),
                 Legacy(CooccurRec(cfg["cooccur"]["topk_neighbors"]).fit(c_pos), "R2_cooccur"),
                 Legacy(_ar(lab, sel, c_sel, seed=seed), "AR_best_rules")]
    baselines[1].name = "R1_popularity"

    best = tune(bench)
    pd.DataFrame(bench.rows).to_csv(rp / "w4_tuning.csv", index=False)
    finalists = {**{m.name: m for m in baselines}, **{fam: mb[0] for fam, mb in best.items()}}
    for fam, (m, r) in best.items():
        m.name = fam
    # Model A (Week 3) used directly as a ranker
    w3 = json.loads((rp / "w3_selected.json").read_text())
    p3 = R.Params(**{k: v for k, v in w3["params"].items() if k != "extra"}, extra=w3["params"]["extra"])
    books = Books(bench.prep)
    s1_all = R.Stage1(bench.prep, books, p3)       # fit users only (same Stage1 as Week 3)
    finalists["A1_book_bias_as_ranker"] = T.RatingMF(s1_all, use_factors=False)
    finalists["A4_mf_as_ranker"] = T.RatingMF(s1_all, use_factors=True)

    # --- every finalist on val_tune + val_report, both input settings ---------------------------
    lists, peruser = {}, {}
    for setting in ("liked", "full"):
        for g in ("val_tune", "val_report"):
            for name, m in finalists.items():
                li, pu, _ = bench.run(m, g, setting, stage="final")
                lists[(name, g, setting)], peruser[(name, g, setting)] = li, pu

    # --- rank fusion of the collaborative families, weights chosen on val_tune ---------------------
    fam = ["AR_best_rules", "B1_itemknn", "B2_rp3beta", "B3_ease", "B5_ials"]
    grid = []
    for w in np.array(np.meshgrid(*[[0, 0.5, 1]] * len(fam))).T.reshape(-1, len(fam)):
        if (w > 0).sum() < 2:
            continue
        wd = dict(zip(fam, w))
        li = fuse({m: lists[(m, "val_tune", "liked")] for m in fam}, wd, bench.prep.n_items)
        s, _ = metrics(li, bench.users("val_tune", "liked"), cat, bench.Z)
        grid.append({**wd, "recall@10": s["recall@10"]})
    grid = pd.DataFrame(grid).sort_values("recall@10", ascending=False)
    grid.to_csv(rp / "w4_fusion_grid.csv", index=False)
    wbest = grid.iloc[0][fam].to_dict()
    _log(f"fusion weights {wbest}")
    for setting in ("liked", "full"):
        for g in ("val_tune", "val_report"):
            li = fuse({m: lists[(m, g, setting)] for m in fam}, wbest, bench.prep.n_items)
            li, pu, _ = bench.run_lists("B7_fusion", li, g, setting, stage="final", weights=json.dumps(wbest))
            lists[("B7_fusion", g, setting)], peruser[("B7_fusion", g, setting)] = li, pu

    # --- learning-to-rank re-ranker that uses Model A -------------------------------------------
    ltr_rows, ltr_lists = ltr(cfg, bench, best, sel, s1_all, w3, books)
    for name, (g, li) in ltr_lists.items():
        li, pu, _ = bench.run_lists(name, li, g, "full", stage="final")
        lists[(name, g, "full")], peruser[(name, g, "full")] = li, pu
    pd.DataFrame(ltr_rows).to_csv(rp / "w4_ltr.csv", index=False)

    res = pd.DataFrame(bench.rows)
    res.to_csv(rp / "w4_all_runs.csv", index=False)
    final = res[(res.get("stage") == "final") & (res.group == "val_report")].drop_duplicates(["model", "input"], keep="last")
    final.to_csv(rp / "w4_models.csv", index=False)

    # paired bootstrap vs the Week 3-4 tuned rules and vs popularity (same users, same input)
    boots = []
    for setting in ("liked", "full"):
        for ref in ("AR_best_rules", "R1_popularity"):
            for name in final[final.input == setting].model:
                if name == ref or (ref, "val_report", setting) not in peruser:
                    continue
                a, b = peruser[(name, "val_report", setting)], peruser[(ref, "val_report", setting)]
                for metric in ("recall", "tbr_hit"):
                    ok = a[metric].notna() & b[metric].notna()
                    boots.append({"model": name, "vs": ref, "input": setting, "metric": metric,
                                  **paired_bootstrap(a[metric][ok].to_numpy(), b[metric][ok].to_numpy(), 1000)})
    pd.DataFrame(boots).to_csv(rp / "w4_bootstrap.csv", index=False)

    # slices: history size
    sl = []
    for (name, g, setting), pu in peruser.items():
        if g != "val_report" or setting != "liked":
            continue
        b = pd.cut(pu.user_id.map(dict(zip(bench.users(g, setting).users,
                                          [len(o) for o in bench.users(g, setting).obs]))),
                   [0, 9, 49, 199, 10**6], labels=["4-9", "10-49", "50-199", "200+"])
        for v, d in pu.groupby(b, observed=True):
            sl.append({"model": name, "obs_bucket": str(v), "users": len(d), "recall@10": d.recall.mean(),
                       "tbr_hit10": d.tbr_hit.mean()})
    pd.DataFrame(sl).to_csv(rp / "w4_slices.csv", index=False)

    # train-vs-validation gap for the tuned families (train users = Week-2 "trainsample" hold-out)
    gap = train_gap(cfg, bench, finalists, seed)
    gap.to_csv(rp / "w4_train_gap.csv", index=False)

    selected = {fam_: {k: v for k, v in r.items() if k in ("shrink", "k", "alpha", "beta", "lam", "n_top", "f", "train", "text")}
                for fam_, (_, r) in best.items()}
    selected["fusion_weights"] = wbest
    (rp / "w4_selected.json").write_text(json.dumps(selected, indent=2, default=float))
    figures(cfg, final, pd.read_csv(rp / "w4_tuning.csv"), pd.DataFrame(sl), gap)
    _log(f"done in {time.perf_counter() - t0:.0f}s")
    return {"final": final[["model", "input", "recall@10", "ndcg@10", "tbr_hit10", "coverage"]].round(4).to_dict("records")}


def train_gap(cfg, bench, finalists, seed):
    h = Lab(cfg).es("trainsample", seed)
    tr = np.concatenate([bench.prep.group("fit"), bench.prep.group("stack")])
    trs = set(tr.tolist())
    users = np.array([u for u in h.user_ids if u in trs])
    keep = np.isin(h.user_ids, users)
    eu = EvalUsers.__new__(EvalUsers)
    eu.users = h.user_ids[keep]
    eu.hidden = [x for x, k in zip(h.hidden, keep) if k]
    eu.obs = [x for x, k in zip(h.observed, keep) if k]
    rows = np.repeat(np.arange(len(eu.obs)), [len(o) for o in eu.obs])
    cols = np.concatenate(eu.obs)
    eu.X = sp.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(len(eu.obs), bench.prep.n_items))
    hist = bench.prep.hist.set_index(["user_id", "item_idx"]).rating
    eu.R = sp.csr_matrix((np.array([hist.get((u, i), 4) for u, o in zip(eu.users, eu.obs) for i in o], np.float32),
                          (rows, cols)), shape=eu.X.shape)
    eu.tbr = [np.empty(0, np.int32)] * len(eu.users)
    eu._ser = None
    out = []
    val = {r["model"]: r["recall@10"] for r in bench.rows if r.get("stage") == "final"
           and r["group"] == "val_report" and r["input"] == "liked"}
    for name, m in finalists.items():
        if name.startswith("A") and "ranker" in name:
            continue
        li = top_lists(m, eu, bench.pop)
        s, _ = metrics(li, eu, bench.cat, bench.Z)
        out.append({"model": name, "recall@10_train": s["recall@10"], "recall@10_val": val.get(name, np.nan)})
    df = pd.DataFrame(out)
    df["gap"] = df["recall@10_train"] - df["recall@10_val"]
    return df


# ---------------------------------------------------------------------------------------------
def fit_generators(cfg, prep: Prep, p_ease: dict, p_rp3: dict, p_ials: dict, sel: dict, seed: int = 0) -> dict:
    """The LTR candidate generators, fitted on FIT users only (also what the saved bundle ships)."""
    Xfit, _ = prep.matrix("read")
    Xpos = prep.matrix("pos")[0]
    gens = {}
    gens["ease"] = T.EASE(p_ease["lam"], p_ease["n_top"]).fit(Xfit if p_ease.get("train", "read") == "read" else Xpos)
    Xr = Xfit if p_rp3.get("train", "read") == "read" else Xpos
    gens["rp3"] = T.ItemKNN(T.rp3_multi(Xr, (p_rp3["alpha"],), (p_rp3["beta"],))[(p_rp3["alpha"], p_rp3["beta"])], "rp3")
    gens["ials"] = T.IALS(p_ials["f"], p_ials["alpha"], p_ials["lam"]).fit(Xfit)
    Xvar = Xfit if sel.get("variant", "pos") == "read" else Xpos
    rules = ar_rules_on(Xvar, sel, cfg["paths"].runs / "mining" / f"w4_fit_s{seed}", cfg)
    gens["rules"] = Legacy(RulesRec(rules, beta=sel["beta"], agg=sel["agg"], max_ante=sel["max_ante"]).fit(_Ctx(Xvar, prep.cat)), "rules")
    return gens


def fit_model_a(fr: pd.DataFrame, hp: dict) -> dict:
    """Model A stacked learners: 2 cross-fit folds over stack users (for LTR training) + one on all of them."""
    from .exp_w3 import gbc, gbr
    fold = (fr.user_id.to_numpy() % 2)
    a_models = {}
    for k in (0, 1):
        d = fr[fold != k]
        a_models[k] = (gbr(**hp).fit(d[R.FEATURES], d.rating), gbc(**hp).fit(d[R.FEATURES], d.rating >= 4))
    a_models["all"] = (gbr(**hp).fit(fr[R.FEATURES], fr.rating), gbc(**hp).fit(fr[R.FEATURES], fr.rating >= 4))
    return a_models


def stack_users(prep: Prep) -> EvalUsers:
    """Stack readers: input = their history minus the Week-3 hidden ratings; positives = hidden books rated >= 4."""
    rh = prep.rh[prep.rh.user_id.isin(prep.group("stack"))]
    users = np.sort(rh.user_id.unique())
    hid = rh[rh.hidden]
    hk = set(zip(hid.user_id, hid.item_idx))
    h = prep.hist[prep.hist.user_id.isin(users)]
    obs = h[[k not in hk for k in zip(h.user_id, h.item_idx)]]
    eu = EvalUsers.__new__(EvalUsers)
    eu.users = users
    row = np.searchsorted(users, obs.user_id.to_numpy())
    eu.X = sp.csr_matrix((np.ones(len(obs), np.float32), (row, obs.item_idx)), shape=(len(users), prep.n_items))
    eu.R = sp.csr_matrix((obs.rating.to_numpy(np.float32), (row, obs.item_idx)), shape=eu.X.shape)
    eu.R.eliminate_zeros()
    eu.hidden = prep.per_user(hid[hid.rating >= 4], users)
    eu.tbr = prep.per_user(prep.tbr[prep.tbr.user_id.isin(users)], users)
    eu.obs = [eu.X.indices[eu.X.indptr[r]:eu.X.indptr[r + 1]] for r in range(len(users))]
    eu._ser = None
    return eu


def ltr_candidates(eu, gens: dict, popm, pop_fit: np.ndarray, s1: R.Stage1, a_models: dict, a_key: str):
    """Candidate pool (top 50 of each generator + top 20 popular) with rank, Model A and Model A-output features.

    eu needs .users, .X (read, binary), .R (stars), .obs and .hidden (may be empty arrays)."""
    gl = {g: top_lists(m, eu, pop_fit)[:, :50] for g, m in gens.items()}
    popl = top_lists(popm, eu, pop_fit)[:, :20]
    frames = []
    for r, u in enumerate(eu.users):
        cand = np.unique(np.concatenate([gl[g][r] for g in gl] + [popl[r]]))
        f = {"user_id": np.full(len(cand), u), "item_idx": cand,
             "label": np.isin(cand, eu.hidden[r]).astype(int), "n_gens": np.zeros(len(cand))}
        for g in gl:
            pos = {i: j for j, i in enumerate(gl[g][r])}
            rk = np.array([pos.get(i, 50) for i in cand], dtype=float)
            f[f"rank_{g}"] = rk
            f["n_gens"] += rk < 50
        a, b = eu.R.indptr[r], eu.R.indptr[r + 1]
        ri = dict(zip(eu.R.indices[a:b], eu.R.data[a:b]))
        obs = eu.obs[r]
        fu = s1.fold_in(obs, np.array([ri.get(i, 0.0) for i in obs], dtype=float))
        f.update(s1.features(fu, cand))
        frames.append(pd.DataFrame(f))
    df = pd.concat(frames, ignore_index=True)
    # Model A outputs: cross-fitted for stack users, full model for everyone else
    df["a_stars"], df["a_plike"] = np.nan, np.nan
    keys = (df.user_id.to_numpy() % 2) if a_key == "cross" else np.full(len(df), -1)
    for k in ((0, 1) if a_key == "cross" else ("all",)):
        # model k was trained on stack users of the OTHER fold, so it only scores fold-k users
        m = (keys == k) if a_key == "cross" else np.ones(len(df), bool)
        g, c = a_models[k]
        df.loc[m, "a_stars"] = g.predict(df.loc[m, R.FEATURES])
        df.loc[m, "a_plike"] = c.predict_proba(df.loc[m, R.FEATURES])[:, 1]
    df["cand_recall_ok"] = 1
    return df, gl


LTR_GENS = ["ease", "rp3", "ials", "rules"]
LTR_VARIANTS = {"B8_ltr_generators_only": [f"rank_{g}" for g in LTR_GENS] + ["n_gens", "log_pop"]}
LTR_VARIANTS["B8_ltr_+modelA_features"] = LTR_VARIANTS["B8_ltr_generators_only"] + [c for c in R.FEATURES if c != "log_pop"]
LTR_VARIANTS["B8_ltr_+modelA_features+predictions"] = LTR_VARIANTS["B8_ltr_+modelA_features"] + ["a_stars", "a_plike"]


def ltr_classifier(lr: float, leaves: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=50,
                                          max_iter=500, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=30, random_state=0)


def ltr(cfg, bench: Bench, best: dict, sel: dict, s1: R.Stage1, w3: dict, books: Books):
    """Candidate generation (fit users) -> features incl. Model A -> GBM re-ranker trained on stack users."""
    prep = bench.prep
    gens = fit_generators(cfg, prep, best["B3_ease"][1], best["B2_rp3beta"][1], best["B5_ials"][1], sel, bench.seed)
    pop_fit = np.asarray(prep.matrix("pos")[0].sum(axis=0)).ravel().astype(float)
    popm = T.Popularity().fit(prep.matrix("pos")[0])
    _log("LTR generators fitted on fit users")
    a_models = fit_model_a(pd.read_parquet(prep.dir / "w3_frame_stack.parquet"), w3["gbm"])

    def candidates(eu, a_key):
        return ltr_candidates(eu, gens, popm, pop_fit, s1, a_models, a_key)

    stack_eu = stack_users(prep)
    tr, _ = candidates(stack_eu, "cross")
    _log(f"LTR training rows {len(tr)}, positives {tr.label.sum()}, users {tr.user_id.nunique()}")
    variants = LTR_VARIANTS
    rows, out_lists = [], {}
    evs = {g: candidates(bench.users(g, "full"), "all") for g in ("val_tune", "val_report")}
    for g, (df, gl) in evs.items():
        # candidate-pool ceiling and the generators alone, on the same (fit-only) footing
        eu = bench.users(g, "full")
        pool = df.groupby("user_id").label.sum().reindex(eu.users, fill_value=0).to_numpy()
        rows.append({"variant": "candidate_pool_ceiling", "group": g,
                     "recall_ceiling": float(np.mean(np.minimum(pool, K) / np.minimum([len(h) for h in eu.hidden], K))),
                     "pool_size": float(df.groupby("user_id").size().mean())})
        for gname in gl:
            li = np.full((len(eu.users), L), -1, np.int32)
            li[:, :50] = gl[gname]
            out_lists[f"LTR_input_{gname}_fitonly"] = (g, li)
    for vname, feats in variants.items():
        hp_rows = []
        for lr in (0.05, 0.1):
            for leaves in (15, 63):
                clf = ltr_classifier(lr, leaves).fit(tr[feats], tr.label)
                li = _rerank(clf, evs["val_tune"][0], feats, bench.users("val_tune", "full"))
                s, _ = metrics(li, bench.users("val_tune", "full"), bench.cat, bench.Z)
                hp_rows.append((s["recall@10"], lr, leaves, clf))
        r10, lr, leaves, clf = max(hp_rows, key=lambda x: x[0])
        rows.append({"variant": vname, "lr": lr, "leaves": leaves, "recall@10_tune": r10, "n_features": len(feats)})
        for g in ("val_tune", "val_report"):
            out_lists[vname] = (g, _rerank(clf, evs[g][0], feats, bench.users(g, "full")))
            if g == "val_tune":
                bench.run_lists(vname, out_lists[vname][1], g, "full", stage="final")
        if vname.endswith("predictions"):
            imp = _ltr_importance(clf, evs["val_report"][0], feats, bench)
            imp.to_csv(cfg["paths"].reports / "w4_ltr_importance.csv", index=False)
    return rows, {k: v for k, v in out_lists.items()}


def _rerank(clf, df, feats, eu):
    p = clf.predict_proba(df[feats])[:, 1]
    d = pd.DataFrame({"user_id": df.user_id.to_numpy(), "item_idx": df.item_idx.to_numpy(), "p": p})
    d = d.sort_values(["user_id", "p"], ascending=[True, False], kind="stable")
    out = np.full((len(eu.users), L), -1, np.int32)
    pos = {u: r for r, u in enumerate(eu.users)}
    for u, g in d.groupby("user_id", sort=False):
        it = g.item_idx.to_numpy()[:L]
        out[pos[u], :len(it)] = it
    return out


def _ltr_importance(clf, df, feats, bench):
    eu = bench.users("val_report", "full")
    base = metrics(_rerank(clf, df, feats, eu), eu, bench.cat, bench.Z)[0]["recall@10"]
    rng = np.random.default_rng(0)
    out = []
    for c in feats:
        d = df.copy()
        d[c] = rng.permutation(d[c].to_numpy())
        out.append({"feature": c, "recall_drop": base - metrics(_rerank(clf, d, feats, eu), eu, bench.cat, bench.Z)[0]["recall@10"]})
    return pd.DataFrame(out).sort_values("recall_drop", ascending=False)


# ---------------------------------------------------------------------------------------------
def robustness(cfg, seeds=(1, 2)) -> pd.DataFrame:
    selw4 = json.loads((cfg["paths"].reports / "w4_selected.json").read_text())
    lab = Lab(cfg)
    sel = lab.selected()
    from ..experiments import _ar
    rows = []
    for seed in seeds:
        bench = Bench(cfg, seed)
        c_sel = lab.ctx(seed, sel.get("variant", "pos"), sel["cap"])
        X = bench.Xread
        e, r, i = selw4["B3_ease"], selw4["B2_rp3beta"], selw4["B5_ials"]
        k = selw4["B1_itemknn"]
        models = {"R1_popularity": T.Popularity().fit(bench.Xpos),
                  "AR_best_rules": Legacy(_ar(lab, sel, c_sel, seed=seed), "AR_best_rules"),
                  "B1_itemknn": T.ItemKNN(T.item_cosine_multi(X if k["train"] == "read" else bench.Xpos, (k["shrink"],), (k["k"],))[(k["shrink"], k["k"])], "B1_itemknn"),
                  "B2_rp3beta": T.ItemKNN(T.rp3_multi(X if r["train"] == "read" else bench.Xpos, (r["alpha"],), (r["beta"],))[(r["alpha"], r["beta"])], "B2_rp3beta"),
                  "B3_ease": T.EASE(e["lam"], e["n_top"], "B3_ease").fit(X if e["train"] == "read" else bench.Xpos),
                  "B5_ials": T.IALS(i["f"], i["alpha"], i["lam"], name="B5_ials").fit(X)}
        lists = {}
        for name, m in models.items():
            m.name = name
            lists[name] = bench.run(m, "val_report", "liked", seed=seed)[0]
        fam = list(selw4["fusion_weights"])
        li = fuse({m: lists[m] for m in fam}, selw4["fusion_weights"], bench.prep.n_items)
        bench.run_lists("B7_fusion", li, "val_report", "liked", seed=seed)
        rows += bench.rows
        del models
    df = pd.DataFrame(rows)
    df.to_csv(cfg["paths"].reports / "w4_robustness.csv", index=False)
    return df


# ---------------------------------------------------------------------------------------------
def figures(cfg, final, tuning, sl, gap):
    fg = cfg["paths"].figures
    d = final[final.input == "full"].sort_values("recall@10")
    d = d[~d.model.str.startswith("LTR_input")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.6))
    axes[0].barh(d.model, d["recall@10"], color=viz.SERIES[0], height=0.6)
    axes[0].set(title="Hidden liked books found (Recall@10)", xlabel="Recall@10 (input: full reading history)")
    axes[1].barh(d.model, d.tbr_hit10 * 100, color=viz.SERIES[1], height=0.6)
    axes[1].set(title="Want-to-read book in the top 10", xlabel="% of readers")
    axes[1].set_yticklabels([])
    viz.save(fig, fg / "w4_models.png")

    f = final.pivot_table(index="model", columns="input", values="recall@10").dropna().sort_values("full")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(f))
    ax.barh(y - 0.18, f["liked"], 0.34, label="input: liked books only (Week-2 protocol)", color=viz.SERIES[0])
    ax.barh(y + 0.18, f["full"], 0.34, label="input: full reading history", color=viz.SERIES[2])
    ax.set_yticks(y, f.index)
    ax.set(title="What the reader gives us matters (Recall@10)", xlabel="Recall@10")
    ax.legend(fontsize=8)
    viz.save(fig, fg / "w4_input.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    t = tuning[tuning.get("family") == "ease"]
    t = t[t.train == "read"]
    for j, (n, dd) in enumerate(t.groupby("n_top")):
        axes[0].semilogx(dd.lam, dd["recall@10"], marker="o", label=f"top {int(n):,} books", color=viz.SERIES[j])
    axes[0].set(title="EASE: L2 strength λ", xlabel="λ (log)", ylabel="Recall@10 (val-tune)")
    axes[0].legend()
    t = tuning[tuning.get("family") == "rp3beta"]
    for j, (a_, dd) in enumerate(t.groupby("alpha")):
        axes[1].plot(dd.beta, dd["recall@10"], marker="o", label=f"α {a_}", color=viz.SERIES[j])
    axes[1].set(title="RP3β: popularity penalty β", xlabel="β")
    axes[1].legend()
    t = tuning[(tuning.get("family") == "itemknn") & (tuning.train == "read")]
    for j, (s, dd) in enumerate(t.groupby("shrink")):
        axes[2].semilogx(dd.k, dd["recall@10"], marker="o", label=f"shrink {int(s)}", color=viz.SERIES[j])
    axes[2].set(title="Item-kNN: neighbours k", xlabel="k (log)")
    axes[2].legend()
    viz.save(fig, fg / "w4_tuning.png")

    d = final[(final.input == "full") & ~final.model.str.startswith(("LTR_input", "R0"))]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(d.coverage * 100, d["recall@10"], color=viz.SERIES[0], s=30)
    ax.set_xscale("log")
    for j, (name, x, y) in enumerate(sorted(zip(d.model, d.coverage * 100, d["recall@10"]), key=lambda t: t[2])):
        ax.annotate(name.replace("B8_ltr_", "LTR "), (x, y), fontsize=7,
                    xytext=(5, -9 if j % 2 else 3), textcoords="offset points")
    ax.set(title="Accuracy vs catalogue coverage (full-history input)",
           xlabel="catalogue coverage of top-10 lists (%, log)", ylabel="Recall@10")
    viz.save(fig, fg / "w4_coverage.png")

    order = ["4-9", "10-49", "50-199", "200+"]
    show = ["R1_popularity", "AR_best_rules", "B2_rp3beta", "B3_ease", "B5_ials", "B7_fusion"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for j, m in enumerate(show):
        dd = sl[sl.model == m].set_index("obs_bucket").reindex(order)
        ax.plot(order, dd["recall@10"], marker="o", label=m, color=viz.SERIES[j])
    ax.set(title="Recall@10 by how many liked books the reader gave us", xlabel="observed liked books",
           ylabel="Recall@10")
    ax.legend(fontsize=8)
    viz.save(fig, fg / "w4_slices.png")


# ---------------------------------------------------------------------------------------------
def extend_grid(cfg, seed: int = 0) -> pd.DataFrame:
    """Second pass for the two families whose val-tune optimum sat on the edge of the first grid
    (PureSVD: largest k; iALS: largest f, smallest alpha). Same protocol: choose on val_tune, then
    report the chosen setting on val_report under both inputs."""
    bench = Bench(cfg, seed)
    X = bench.Xread
    first = pd.read_csv(cfg["paths"].reports / "w4_tuning.csv")
    first = first[first.group == "val_tune"]
    best = {}
    V = T.PureSVD.components(X, 1536)
    for k in (512, 768, 1024, 1536):
        m = T.PureSVD(V[:k], f"PureSVD_k{k}")
        rec = bench.run(m, family="puresvd", k=k, train="read", pass_="extended")[2]
        if "puresvd" not in best or rec["recall@10"] > best["puresvd"][1]["recall@10"]:
            best["puresvd"] = (m, rec)
    for f in (128, 256):
        for alpha in (1, 2, 5):
            m = T.IALS(f, alpha, 1).fit(X)
            rec = bench.run(m, family="ials", f=f, alpha=alpha, lam=1, train="read", pass_="extended", fit_s=m.fit_s)[2]
            if "ials" not in best or rec["recall@10"] > best["ials"][1]["recall@10"]:
                best["ials"] = (m, rec)
    # settings from the first (interrupted) pass whose grid we later moved: re-run so the numbers are on file
    for (a_, b_), W in T.rp3_multi(X, alphas=(0.5, 1.0), betas=(0.0, 0.2), k=200).items():
        bench.run(T.ItemKNN(W, f"RP3beta_read_a{a_}_b{b_}"), family="rp3beta", alpha=a_, beta=b_, train="read", pass_="first")
    G = T.EASE.gram(X, 10000)
    for lam in (1000, 3000):
        bench.run(T.EASE(lam, 10000, name=f"EASE_read_l{lam}_n10000").fit_from_gram(G, X.shape[1]),
                  family="ease", lam=lam, n_top=10000, train="read", pass_="first")
    del G
    for fam, (m, rec) in best.items():
        prev = first[first.family == fam]["recall@10"].max()
        _log(f"{fam}: first-pass best {prev:.4f} -> extended best {rec['recall@10']:.4f} ({m.name})")
        m.name = f"{'B4_puresvd' if fam == 'puresvd' else 'B5_ials'}_extended"
        for setting in ("liked", "full"):
            bench.run(m, "val_report", setting, stage="extended")
    df = pd.DataFrame(bench.rows)
    df.to_csv(cfg["paths"].reports / "w4_tuning_extended.csv", index=False)
    return df


def figures_from_csv(cfg):
    rp = cfg["paths"].reports
    figures(cfg, pd.read_csv(rp / "w4_models.csv"), pd.read_csv(rp / "w4_tuning.csv"),
            pd.read_csv(rp / "w4_slices.csv"), pd.read_csv(rp / "w4_train_gap.csv"))
