"""Run from the repo root: python scripts/discovery_test.py   (sample profile, ~1 min; after x5)

Test run: discovery hit = a hidden liked book that is NOT the next book in a series already on the shelf.

1. hidden liked books per reader
2. remove the easy ones: next book in a series the reader already has (strict: shelf has #N-1; loose: any earlier #)
3. what is left are the discovery targets
4. discovery hit = any target anywhere in the 10 slots
5. readers with no targets are left out of the rate
"""
import numpy as np
import pandas as pd

from gmba.config import META, load_config
from gmba.experiments import Lab, _zmax
from gmba.recommend.rules_rec import RulesRec
from gmba.recommend.tiered import TieredConviction, reader_histories

cfg = load_config("sample")
lab = Lab(cfg)
sel = lab.selected()
V, K = sel["variant"], lab.k
MODELS = [("confidence", "conf", 0.0, False, False), ("lift", "conf", 1.0, False, False),
          ("conviction", "conviction", 0.0, False, False), ("cosine", "cosine", 0.0, False, False),
          ("phi", "phi", 0.0, False, False), ("conviction + series", "conviction", 0.0, False, True),
          ("tiered", "conviction", 0.0, True, False), ("tiered + series", "conviction", 0.0, True, True)]
uw = pd.read_parquet(lab.P.processed / "user_work.parquet", columns=["user_id", "work_key", "is_read", "rating"])
wm = pd.read_parquet(META / "works_meta.parquet", columns=["work_key", "title", "author_id"])

rows, books = [], []
for seed in cfg["seeds"]:
    c = lab.ctx(seed, V, sel["cap"])
    cat = c.catalog
    rules = lab.rules(seed, variant=V, cap=sel["cap"], s=sel["support"], zmax=_zmax(sel))
    es = lab.es("val", seed)
    reads = np.asarray(lab.ctx(seed, "read", False).baskets.X.sum(axis=0)).ravel()
    fitted, models = {}, {}
    for name, measure, beta, tiers, series in MODELS:
        key = (measure, beta)
        if key not in fitted:
            fitted[key] = RulesRec(rules, beta=beta, agg="max", max_ante=sel["max_ante"], measure=measure).fit(c)
        models[name] = (TieredConviction(fitted[key], reads, tiers=tiers), series)
    nxt, readers = reader_histories(uw, wm, cat, es)
    for obs, hid, (read, shist) in zip(es.observed, es.hidden, readers):
        shelf = {}
        for sid, pos, _ in shist:
            shelf.setdefault(sid, set()).add(pos)
        strict, loose = [], []
        for h in hid.tolist():
            sid = nxt.item_sid.get(h)
            have = shelf.get(sid, set()) if sid else set()
            p = nxt.item_pos.get(h)
            strict.append(bool(have) and (p - 1) in have)
            loose.append(bool(have) and any(q < p for q in have))
        strict, loose = np.array(strict), np.array(loose)
        books.append({"seed": seed, "n_hidden": len(hid), "easy_strict": strict.sum(), "easy_loose": loose.sum()})
        t_strict, t_loose = hid[~strict], hid[~loose]
        spick = nxt.pick(shist, set(read.tolist()))
        for name, (m, series) in models.items():
            recs, _ = m.recommend(obs, read, spick if series else -1, K)
            hit = np.isin(recs, hid)
            rows.append({"seed": seed, "model": name, "hit": hit.any(),
                         "has_t": len(t_strict) > 0, "disc": np.isin(recs, t_strict).any(),
                         "disc_rec": np.isin(recs, t_strict).sum() / min(K, len(t_strict)) if len(t_strict) else np.nan,
                         "has_t_loose": len(t_loose) > 0, "disc_loose": np.isin(recs, t_loose).any(),
                         "easy_hit": np.isin(recs, hid[strict]).any()})
    print(f"seed {seed} done", flush=True)

pu = pd.DataFrame(rows)
b = pd.DataFrame(books)
order = [m[0] for m in MODELS]


def summ(d):
    t = d[d.has_t]
    tl = d[d.has_t_loose]
    return pd.Series({"hit@10 (old)": d.hit.mean(), "discovery hit": t.disc.mean(), "discovery recall": t.disc_rec.mean(),
                      "discovery hit (loose)": tl.disc_loose.mean(), "easy-book hit": d.easy_hit.mean()})


res = pu.groupby(["model", "seed"]).apply(summ).groupby("model").mean().reindex(order)
pd.set_option("display.width", 200)
print(f"\nhidden liked books that are 'easy' (next in a series on the shelf): strict {b.easy_strict.sum() / b.n_hidden.sum():.1%}, "
      f"loose {b.easy_loose.sum() / b.n_hidden.sum():.1%}")
d0 = pu[pu.model == "confidence"]
print(f"readers left out (only easy books hidden): strict {1 - d0.has_t.mean():.1%}, loose {1 - d0.has_t_loose.mean():.1%}")
print("\n== 3-seed averages")
print(res.round(4).to_string())
res.to_csv(lab.P.reports / "x7b_discovery_test.csv")

# paired bootstrap on the strict discovery hit, each model vs tiered + series, same readers (readers with targets)
from gmba.evaluate.stats import paired_bootstrap
print("\n== discovery hit minus tiered + series (95% paired bootstrap CI), per seed")
for name in order:
    if name == "tiered + series":
        continue
    out = []
    for seed in cfg["seeds"]:
        a = pu[(pu.seed == seed) & (pu.model == name) & pu.has_t].disc.to_numpy(float)
        r = pu[(pu.seed == seed) & (pu.model == "tiered + series") & pu.has_t].disc.to_numpy(float)
        bb = paired_bootstrap(a, r, 1000, seed)
        out.append(f"{bb['diff']:+.4f} [{bb['ci_lo']:+.4f},{bb['ci_hi']:+.4f}]")
    print(f"{name:20s} " + "   ".join(out))
